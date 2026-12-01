"""Interactive test console: a simulation owned by the web server.

All MuJoCo/rendering work happens in one dedicated thread (EGL contexts are per thread);
HTTP handlers only enqueue commands. Frames are published for the WebSocket broadcaster.
"""
from __future__ import annotations

import os
import queue
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from ..config import MODELS_DIR, RUNS_DIR


def available_models() -> list[dict]:
    out = []
    final = MODELS_DIR / "so101_tinyvla.safetensors"
    if final.exists():
        out.append(dict(id="final", label="Exported model (models/so101_tinyvla.safetensors)", path=str(final),
                        mtime=final.stat().st_mtime))
    # per run: its best round ("improve"), the model saved when it was paused, its final export, its latest weights
    kinds = (("best/so101_tinyvla_fp32.pt", "best", "Best so far of run {}"),
             ("paused/so101_tinyvla_fp32.pt", "paused", "Paused model of run {}"),
             ("so101_tinyvla_fp32.pt", "export", "Final model of run {}"),
             ("policy_latest.pt", "run", "Latest weights of run {}"))
    run_dirs = sorted((d for d in RUNS_DIR.iterdir() if d.is_dir() and (d / "status.json").exists()),
                      key=lambda d: d.stat().st_mtime, reverse=True) if RUNS_DIR.exists() else []
    for d in run_dirs[:6]:
        for rel, kind, label in kinds:
            p = d / rel
            if p.exists():
                out.append(dict(id=f"{kind}:{d.name}", label=label.format(d.name), path=str(p), mtime=p.stat().st_mtime))
    return out


def _obj_info(o) -> dict:
    """What the UI needs about an object (its abilities drive the suggested commands)."""
    t = o.kind
    return dict(name=o.name, color=o.color, shape=o.shape, x=round(float(o.pos[0]), 3), y=round(float(o.pos[1]), 3),
                pushable=t.pushable, stackable=t.stackable, base=t.stack_base)


class TestSession:
    def __init__(self):
        self.cmd_q: queue.Queue = queue.Queue()
        self.stop_flag = threading.Event()
        self.lock = threading.Lock()
        self.frame = None          # (seq, display_jpeg, strip_jpeg, meta)
        self.seq = 0
        self.state = dict(ready=False, busy=False, model=None, model_id=None, objects=[], result=None,
                          text=None, notes=[], parsed=None, error=None, controller="model", history=[])
        self.viewer_hook = None    # callable(dict) forwarding scene/commands to the native viewer
        self.thread = threading.Thread(target=self._loop, name="test-session", daemon=True)
        self.thread.start()

    # ------------------------------------------------------------------ API (any thread)
    def submit(self, cmd: dict) -> None:
        if cmd.get("type") == "stop":
            self.stop_flag.set()
            return
        self.cmd_q.put(cmd)

    def snapshot(self) -> dict:
        with self.lock:
            return dict(self.state)

    # ------------------------------------------------------------------ worker thread
    def _set(self, **kw):
        with self.lock:
            self.state.update(kw)

    def _loop(self):
        try:
            os.environ.setdefault("MUJOCO_GL", "egl")
            import torch
            torch.set_num_threads(2)
            from ..lang.grammar import Tokenizer
            from ..sim.env import BimanualEnv
            self.env = BimanualEnv(render_policy=True, render_display=True, seed=int(time.time()))
            self.tok = Tokenizer()
            self.runner = None
            self._new_scene(seed=None, n=5)
            models = available_models()
            if models:
                self._load(models[0]["id"])
            self._set(ready=True)
        except Exception:
            self._set(error=traceback.format_exc())
            return
        while True:
            cmd = self.cmd_q.get()
            try:
                kind = cmd.get("type")
                if kind == "scene":
                    self._new_scene(cmd.get("seed"), int(cmd.get("n", 5)))
                elif kind == "load":
                    self._load(cmd["model_id"])
                elif kind == "command":
                    self._run_command(cmd["text"], cmd.get("controller", "model"))
                elif kind == "home":
                    self._run_command("both arms go home", "expert")
            except Exception:
                self._set(error=traceback.format_exc(), busy=False)

    def _load(self, model_id: str):
        from ..model.runner import PolicyRunner, load_policy
        match = [m for m in available_models() if m["id"] == model_id]
        if not match:
            raise ValueError(f"unknown model {model_id}")
        model, extra = load_policy(Path(match[0]["path"]), "cpu")
        self._loaded = (model_id, match[0]["path"], Path(match[0]["path"]).stat().st_mtime)
        self.runner = PolicyRunner(model, "cpu", control="goal", kin=self.env.kin)
        n = sum(p.numel() for p in model.parameters())
        info = dict(id=model_id, label=match[0]["label"], params=n,
                    iteration=extra.get("iteration") or extra.get("iterations"), loaded=time.time())
        self._set(model=info, model_id=model_id)
        if self.viewer_hook:
            self.viewer_hook(dict(type="load", path=match[0]["path"]))

    def _new_scene(self, seed, n):
        from ..sim.env import HOME_Q, sample_layout
        rng = np.random.default_rng(seed)
        layout = sample_layout(rng, n_min=max(2, n), n_max=max(2, n))
        q = np.concatenate([HOME_Q, HOME_Q])
        self.env.reset(layout, q)
        self.env.set_markers()
        objs = [_obj_info(o) for o in layout.objects]
        self._set(objects=objs, result=None, text=None, parsed=None)
        self._publish(None, dict(source="test", text=None, step=0))
        if self.viewer_hook:
            self.viewer_hook(dict(type="scene", objects=[[o.name, *map(float, o.pos), float(o.yaw)] for o in layout.objects],
                                  q=q.tolist()))

    def _publish(self, last: dict | None, meta: dict):
        from ..viz import camera_strip, jpeg_bytes
        obs = self.env.observe()
        disp = self.env.render_display()
        strip = camera_strip(obs, last.get("maps") if last else None)
        with self.lock:
            self.seq += 1
            self.frame = (self.seq, jpeg_bytes(disp), jpeg_bytes(strip), meta)

    def _why_unscored(self, words: list[str]) -> str:
        from ..lang import grammar as G
        from ..lang.parser import LAST_REASON
        if LAST_REASON[0].startswith("middle:"):
            name = LAST_REASON[0].split(":", 1)[1].replace("_", " ")
            return (f"The {name} is in the middle of the table, so either arm could take it: say which one, "
                    f"e.g. 'left arm, pick up the {name}'.")
        if LAST_REASON[0] == "cross":
            return ("That destination is on the other arm's side, which this arm cannot reach. "
                    "Hand the object over first (e.g. 'hand the red cube to the left arm'), then place it.")
        colors = [c for c, ws in G.COLOR_WORDS.items() if set(ws) & set(words)]
        shapes = [s for s, ws in G.SHAPE_WORDS.items() if set(ws) & set(words) - ({"can"} if "you" in words else set())]
        if colors or shapes:
            want = " ".join([colors[0] if colors else "", shapes[0] if shapes else "object"]).strip()
            found = self.env.layout.find(colors[0] if colors else None, shapes[0] if shapes else None)
            if not found:
                have = ", ".join(o.name.replace("_", " ") for o in self.env.layout.objects)
                return f"There is no {want} in this scene (objects: {have}), so the command is not scored."
            if len(found) > 1:
                return f"'{want}' matches several objects; name the colour and the shape."
        return "The referee could not read this command, so it is not scored."

    def _refresh_model(self):
        """The file behind the loaded model was replaced (e.g. a better training round was promoted
        to models/ while the app runs): load the new weights before running the next command."""
        ld = getattr(self, "_loaded", None)
        if not ld:
            return
        try:
            if Path(ld[1]).stat().st_mtime > ld[2] + 1e-6:
                self._load(ld[0])
        except (OSError, ValueError):
            pass

    def _run_command(self, text: str, controller: str):
        if controller != "expert":
            self._refresh_model()
        controller = {"model": "goal"}.get(controller, controller)
        if controller not in ("goal", "chunk", "expert"):
            controller = "goal"
        from ..lang.parser import parse
        from ..lang.tasks import Task
        from ..rollout import judge
        from ..sim.expert import TaskExpert
        from ..sim.scene import ARMS
        self.stop_flag.clear()
        words, notes = self.tok.normalize(text)
        self.env.sync_layout()
        q12 = self.env.q()
        ref = parse(text, self.env.layout, self.tok, self.env.kin, q12)
        parsed = None if ref is None else {a: dict(mode=g.mode, desc=g.desc,
                                                   target=None if g.target is None else [round(float(x), 3) for x in g.target])
                                           for a, g in ref.goals.items()}
        self._set(busy=True, text=text, notes=notes, parsed=parsed, result=None, controller=controller)
        if self.viewer_hook:
            self.viewer_hook(dict(type="command", text=text, controller=controller))
        if controller == "expert" and (ref is None or any(g.mode == "reach" and g.q_goal is None for g in ref.goals.values())):
            self._set(busy=False, result=dict(success=None, message="The referee could not read this command, "
                                                                     "so the scripted expert cannot run it."))
            return
        if controller != "expert" and self.runner is None:
            self._set(busy=False, result=dict(success=None, message="No trained model yet - start training first."))
            return
        tokens = self.tok.encode(text)
        tcp_start = {a: self.env.tcp(a) for a in ARMS}
        obj_start = {o.name: self.env.obj_pos(o.name) for o in self.env.layout.objects}
        targets = None
        if ref is not None:
            targets = {a: (g.target if g.mode == "reach" else self.env.home_tcp[a] if g.mode == "home"
                           else g.dest if g.dest is not None else None)
                       for a, g in ref.goals.items()}
        expert = TaskExpert(ref, self.env.kin) if controller == "expert" else None
        max_steps = ref.max_steps if ref is not None and ref.manipulation else (150 if expert is None else 40)
        if self.runner is not None:
            self.runner.reset()
            if controller != "expert":
                self.runner.control = controller
        last = {}
        t_next = time.time()
        steps = 0
        settle = 0
        for t in range(max_steps):
            if self.stop_flag.is_set():
                break
            obs = self.env.observe()
            if expert is not None:
                action = expert.label(self.env, obs["q"], tcp_start)[0][0]
                last = {}
            else:
                action = self.runner.act(obs, tokens, want_maps=True)
                last = self.runner.last
            preds = None
            if "aux" in last:
                md = [int(np.argmax(last["mode_prob"][i])) for i in range(2)]
                preds = {a: (last["aux"][i][3:6] if md[i] in (4, 5) else last["aux"][i][:3]) for i, a in enumerate(ARMS)}
            self.env.set_markers(targets, preds)
            self.env.step(action)
            steps += 1
            meta = dict(source="test", text=text, step=t + 1, controller=controller, words=words,
                        word_attn=last["word_attn"].round(3).tolist() if "word_attn" in last else None,
                        modes={a: [round(float(x), 3) for x in last["mode_prob"][i]] for i, a in enumerate(ARMS)}
                        if "mode_prob" in last else None,
                        dist={a: round(float(np.linalg.norm(self.env.tcp(a) - targets[a])) * 100, 1)
                              for a in ARMS if targets and targets.get(a) is not None})
            self._publish(last, meta)
            if ref is not None and judge(self.env, ref, tcp_start, obj_start)[0]:
                settle += 1
                if settle > 6:
                    break
            elif ref is None and t >= 40 and not any(int(np.argmax(last.get("mode_prob", np.zeros((2, 6)))[i])) >= 3
                                                     for i in range(2)):
                break
            t_next += 0.1
            time.sleep(max(0.0, t_next - time.time()))
        result = dict(steps=steps, stopped=self.stop_flag.is_set())
        unreachable = [a for a, g in (ref.goals.items() if ref is not None else []) if g.mode == "reach" and g.q_goal is None]
        if unreachable:
            result.update(success=None, message=f"The {' and '.join(unreachable)} arm cannot reach that target (outside "
                                                f"its workspace), so the command is not scored. Try the other arm.")
        elif ref is not None:
            ok_all, ok, dist = judge(self.env, ref, tcp_start, obj_start)
            result.update(success=bool(ok_all), arm_ok=ok, dist_cm={a: round(d * 100, 1) for a, d in dist.items()},
                          goals={a: g.desc or g.mode for a, g in ref.goals.items()})
        else:
            result.update(success=None, message=self._why_unscored(words))
        self.env.sync_layout()
        objs = [_obj_info(o) for o in self.env.layout.objects]
        self._set(objects=objs)
        hist = (self.snapshot().get("history") or [])[-19:] + [dict(text=text, controller=controller,
                                                                     success=result.get("success"))]
        self._set(busy=False, result=result, history=hist)
