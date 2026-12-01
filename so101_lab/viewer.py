"""MuJoCo's native interactive viewer, mirroring the web test console.

Started by the web app ("Open MuJoCo viewer"). It receives JSON lines on stdin:
  {"type": "scene", "objects": [[name, x, y, z], ...], "q": [...12]}
  {"type": "command", "text": "...", "controller": "goal" | "chunk" | "expert"}
  {"type": "load", "path": "models/so101_tinyvla.safetensors"}
and executes them in its own simulation, shown in a desktop window you can orbit/zoom.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time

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
        while v.is_running():
            try:
                cmd = cmds.get(timeout=0.05)
            except queue.Empty:
                v.sync()
                continue
            kind = cmd.get("type")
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
                    t_next += 0.1
                    time.sleep(max(0.0, t_next - time.time()))
    env.close()


if __name__ == "__main__":
    main()
