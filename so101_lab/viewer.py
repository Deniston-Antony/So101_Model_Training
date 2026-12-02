"""MuJoCo's native interactive viewer, mirroring the web test console.

Started by the web app ("Open MuJoCo viewer"). It receives JSON lines on stdin:
  {"type": "scene", "objects": [[name, x, y, z], ...], "q": [...12]}
  {"type": "command", "text": "...", "controller": "goal" | "chunk" | "expert"}
  {"type": "load", "path": "models/so101_tinyvla.safetensors"}
and executes them in its own simulation, shown in a desktop window you can orbit/zoom.

When no test command is running (for 20 s), the window follows training instead: it mirrors the
episode the training evaluator is running (runs/<newest>/live/sim.json, written ~10x per second).
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # offscreen policy cameras; the window itself uses GLFW

import mujoco
import mujoco.viewer
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    from .lang.grammar import Tokenizer
    from .lang.parser import parse
    from .model.runner import PolicyRunner, load_policy
    from .rollout import MAX_STEPS
    from .sim.env import HOME_Q, BimanualEnv, Layout, SceneObject
    from .sim.expert import Expert
    from .sim.scene import ARMS, MARKER_GROUP

    env = BimanualEnv(render_policy=True, render_display=False, seed=0)
    tok = Tokenizer()
    runner = None
    if args.model:
        model, _ = load_policy(args.model, "cpu")
        runner = PolicyRunner(model, "cpu", control="goal", kin=env.kin)
    env.reset(Layout(), np.concatenate([HOME_Q, HOME_Q]))

    cmds: queue.Queue = queue.Queue()

    def reader():
        for line in sys.stdin:
            try:
                cmds.put(json.loads(line))
            except Exception:
                pass
        cmds.put({"type": "quit"})
    threading.Thread(target=reader, daemon=True).start()

    with mujoco.viewer.launch_passive(env.model, env.data, show_left_ui=False, show_right_ui=False) as v:
        v.opt.geomgroup[MARKER_GROUP] = 1
        v.cam.lookat[:] = [0.2, 0.0, 0.05]
        v.cam.distance = 1.15
        v.cam.azimuth = 180.0
        v.cam.elevation = -38.0
        runs_dir = Path(__file__).resolve().parent.parent / "runs"
        follow = dict(last_test=0.0, files=[], t_glob=0.0, mtime=0.0, names=None, shown=None)
        font = mujoco.mjtFontScale.mjFONTSCALE_150
        top = mujoco.mjtGridPos.mjGRID_TOPLEFT

        def show_text(title, body):
            if follow["shown"] == (title, body):
                return
            follow["shown"] = (title, body)
            try:
                v.set_texts([(font, top, title, body)])
            except Exception:
                pass

        def follow_training():
            """Mirror the episode the training evaluator is running (if any is live)."""
            now = time.time()
            if now - follow["t_glob"] > 2.0:
                follow["files"] = list(runs_dir.glob("*/live/sim.json"))
                follow["t_glob"] = now
            best, mt = None, 0.0
            for f in follow["files"]:
                try:
                    m = f.stat().st_mtime
                except OSError:
                    continue
                if m > mt:
                    best, mt = f, m
            if best is None or now - mt > 5.0:
                show_text("Following training",
                          "waiting for the next test episode\n(between checks the model learns from recorded data)")
                return
            if mt == follow["mtime"]:
                return
            try:
                st = json.loads(best.read_text())
            except Exception:
                return
            follow["mtime"] = mt
            names = [o[0] for o in st["objects"]]
            with v.lock():
                if names != follow["names"]:
                    objs = [SceneObject(o[0], o[1], o[2], np.zeros(3), 0.0) for o in st["objects"]]
                    env.reset(Layout(objs), np.concatenate([HOME_Q, HOME_Q]))
                    follow["names"] = names
                qpos = np.array(st["qpos"])
                if qpos.shape == env.data.qpos.shape:
                    env.data.qpos[:] = qpos
                    env.data.qvel[:] = 0
                mp = np.array(st.get("mocap_pos") or [])
                if mp.shape == env.data.mocap_pos.shape:
                    env.data.mocap_pos[:] = mp
                mujoco.mj_forward(env.model, env.data)
            hist = " ".join("ok" if h.get("success") else "x" for h in st.get("history", []))
            it = st.get("iteration")
            show_text(f"Training: {best.parent.parent.name}",
                      f"\"{st.get('text', '')}\"\n{st.get('suite', '')} episode {st.get('episode', '')}, "
                      f"step {st.get('step', '')}" + (f", iteration {it:,}" if it else "")
                      + (f"\nlast results: {hist}" if hist else ""))

        while v.is_running():
            try:
                cmd = cmds.get(timeout=0.05)
            except queue.Empty:
                if time.time() - follow["last_test"] > 20.0:
                    follow_training()
                v.sync()
                continue
            follow["last_test"] = time.time()
            kind = cmd.get("type")
            if kind == "scene":
                follow["scene"] = cmd
            if follow["names"] is not None or follow["shown"] is not None:
                was_following = follow["names"] is not None
                follow["names"], follow["shown"] = None, None
                try:
                    v.clear_texts()
                except Exception:
                    pass
                if was_following and kind == "command" and follow.get("scene"):
                    cmds.put(cmd)              # restore the test console's scene first, then run it
                    cmd = follow["scene"]
                    kind = "scene"
            if kind == "quit":
                break
            if kind == "load" and cmd.get("path"):
                model, _ = load_policy(cmd["path"], "cpu")
                runner = PolicyRunner(model, "cpu", control="goal", kin=env.kin)
            elif kind == "scene":
                objs = [SceneObject(o[0], o[0].split("_", 1)[0], o[0].split("_", 1)[1], np.array(o[1:4]),
                                    float(o[4]) if len(o) > 4 else 0.0) for o in cmd["objects"]]
                with v.lock():
                    env.reset(Layout(objs), np.array(cmd.get("q") or np.concatenate([HOME_Q, HOME_Q])))
                v.sync()
            elif kind == "command":
                text, controller = cmd.get("text", ""), cmd.get("controller", "goal")
                ref = parse(text, env.layout, tok, env.kin, env.q())
                targets = None
                if ref is not None:
                    targets = {a: (g.target if g.mode == "reach" else env.home_tcp[a] if g.mode == "home" else None)
                               for a, g in ref.goals.items()}
                expert = Expert(ref) if controller == "expert" and ref is not None else None
                if expert is None and runner is None:
                    continue
                if runner is not None:
                    runner.reset()
                    if controller in ("goal", "chunk"):
                        runner.control = controller
                tokens = tok.encode(text)
                t_next = time.time()
                for _ in range(MAX_STEPS):
                    if not v.is_running() or not cmds.empty():
                        break
                    obs = env.observe()
                    action = expert.chunk(obs["q"])[0] if expert is not None else runner.act(obs, tokens)
                    preds = None
                    if expert is None and "aux" in runner.last:
                        preds = {a: runner.last["aux"][i] for i, a in enumerate(ARMS)}
                    with v.lock():
                        env.set_markers(targets, preds)
                        env.step(action)
                    v.sync()
                    follow["last_test"] = time.time()
                    t_next += 0.1
                    time.sleep(max(0.0, t_next - time.time()))
    env.close()


if __name__ == "__main__":
    main()
