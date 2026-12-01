"""Web-UI side of the physical robot: connect, digital twin, safety stop, commands, camera
calibration and unattended self-training. Works in "mock" mode (simulated hardware) today."""
from __future__ import annotations

import io
import json
import queue
import threading
import time
import traceback

import numpy as np

from ..config import MODELS_DIR


class RealRobotManager:
    def __init__(self):
        self.env = None
        self.mode = "off"
        self.lock = threading.Lock()
        self.cmd_q: queue.Queue = queue.Queue()
        self.busy = None           # what the worker thread is doing
        self.stop_flag = threading.Event()
        self.log: list[str] = []
        self.stats: dict = {}
        self.error = None
        self._jpeg = None
        self.thread = threading.Thread(target=self._loop, name="real-robot", daemon=True)
        self.thread.start()

    # ------------------------------------------------------------------ status (any thread)
    def status(self) -> dict:
        from ..real.robot import REAL_CONFIG
        cfg = {}
        if REAL_CONFIG.exists():
            try:
                cfg = json.loads(REAL_CONFIG.read_text())
            except Exception:
                cfg = {}
        out = dict(mode=self.mode, busy=self.busy, log=self.log[-30:], stats=self.stats, error=self.error,
                   config_exists=REAL_CONFIG.exists(), camera_calibrated=bool(cfg.get("global_camera_model")),
                   shapes=cfg.get("shapes", {}))
        env = self.env
        if env is not None:
            try:
                q = env.q()
                out.update(q=[round(float(x), 3) for x in q], stopped=env.stopped,
                           temps=[round(float(t), 1) for t in env.last_temps], events=env.events[-10:],
                           tcp={a: [round(float(v), 3) for v in env.tcp(a, q)] for a in ("left", "right")})
            except Exception as e:  # bus hiccup: report, do not crash the UI
                out["bus_error"] = str(e)
        return out

    def jpeg(self) -> bytes | None:
        return self._jpeg

    def _say(self, msg: str) -> None:
        self.log = (self.log + [f"{time.strftime('%H:%M:%S')} {msg}"])[-200:]

    # ------------------------------------------------------------------ requests
    def submit(self, cmd: dict) -> None:
        if cmd.get("type") in ("estop", "stop"):
            self.stop_flag.set()
            if self.env is not None and cmd["type"] == "estop":
                self.env.estop()
            return
        self.cmd_q.put(cmd)

    # ------------------------------------------------------------------ worker thread (owns the hardware)
    def _loop(self):
        while True:
            try:
                cmd = self.cmd_q.get(timeout=0.5)
            except queue.Empty:
                self._refresh_view()
                continue
            kind = cmd.get("type")
            self.busy = kind
            self.stop_flag.clear()
            try:
                if kind == "connect":
                    self._connect(cmd.get("mode", "mock"))
                elif kind == "disconnect":
                    self._disconnect()
                elif kind == "release":
                    if self.env is not None:
                        self.env.release()
                        self._say("released: commands accepted again")
                elif kind == "command":
                    self._command(cmd["text"])
                elif kind == "calibrate_camera":
                    self._calibrate_camera(cmd["clicks"], cmd["width"], cmd["height"])
                elif kind == "self_train":
                    self._self_train(int(cmd.get("episodes", 20)), float(cmd.get("beta", 0.3)))
                self.error = None
            except Exception:
                self.error = traceback.format_exc(limit=3)
                self._say("error: " + self.error.strip().splitlines()[-1])
            self.busy = None

    def _connect(self, mode: str):
        from ..real.robot import REAL_CONFIG, RealBimanualEnv, RealConfig
        self._disconnect()
        if mode == "mock":
            cfg = RealConfig.mock()
        else:
            if not REAL_CONFIG.exists():
                raise RuntimeError(f"no hardware configuration yet: write {REAL_CONFIG.name} (see README, 'Real robot')")
            cfg = RealConfig.load()
        self.env = RealBimanualEnv(cfg)
        self.mode = mode
        if mode == "mock":
            from ..sim.env import sample_layout
            from ..sim.objects import BLOB_TYPES
            sim = self.env.sim.env
            rng = np.random.default_rng()
            lay = sample_layout(rng, 4, 5, types=BLOB_TYPES)
            seen, objs = set(), []
            for o in lay.objects:  # one object per colour, as for real self-training
                if o.color not in seen:
                    seen.add(o.color)
                    objs.append(o)
            from ..sim.env import Layout
            sim.reset(Layout(objs), sim.q())
            sim.settle(30)
            self.env.sim.pending = sim.q()
        self._say(f"connected ({'simulated hardware' if mode == 'mock' else 'hardware'})")

    def _disconnect(self):
        if self.env is not None:
            self.env.close()
            self._say("disconnected")
        self.env, self.mode = None, "off"

    def _refresh_view(self):
        env = self.env
        if env is None:
            return
        try:
            from PIL import Image
            obs = env.observe()
            big = obs.get("raw_global")
            if big is None and env.sim is not None:
                big = self._mock_overview(480, 360)
            img = Image.fromarray(big if big is not None else obs["global"])
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=80)
            self._jpeg = buf.getvalue()
        except Exception:
            pass

    def _mock_overview(self, w, h):
        import mujoco
        sim = self.env.sim.env
        if getattr(self, "_mock_r", None) is None or self._mock_r[1] != (w, h):
            self._mock_r = (mujoco.Renderer(sim.model, h, w), (w, h))
        r = self._mock_r[0]
        r.update_scene(sim.data, camera=sim.h.cam["global"])
        return r.render().copy()

    def _runner(self):
        from ..lang.grammar import Tokenizer
        from ..model.runner import PolicyRunner, load_policy
        path = MODELS_DIR / "so101_tinyvla.safetensors"
        model, meta = load_policy(path, "cpu")
        tok = Tokenizer(meta.get("vocab"))
        return PolicyRunner(model, "cpu", control="goal", kin=self.env.kin), tok

    def _command(self, text: str):
        if self.env is None:
            raise RuntimeError("connect first")
        runner, tok = self._runner()
        tokens = tok.encode(text)
        self._say(f"running on the robot: {text!r}")
        runner.reset()
        for _ in range(180):
            if self.stop_flag.is_set() or self.env.stopped:
                self._say("stopped")
                return
            obs = self.env.observe()
            self.env.step(runner.act(obs, tokens))
            self._refresh_view()
            modes = runner.last.get("mode_prob")
            if modes is not None and all(int(np.argmax(m)) == 2 for m in modes):
                break  # both arms report "hold": done
        self._say("command finished")

    def _camera(self):
        from ..real.perception import CameraModel
        from ..real.robot import REAL_CONFIG
        if self.mode == "mock":
            sim = self.env.sim.env
            return CameraModel.from_mujoco(sim.model, sim.data, sim.h.cam["global"], 480, 360), \
                (lambda: self._mock_overview(480, 360))
        cfg = json.loads(REAL_CONFIG.read_text())
        if not cfg.get("global_camera_model"):
            raise RuntimeError("calibrate the overview camera first (click the 6 mat points)")
        return CameraModel.from_dict(cfg["global_camera_model"]), (lambda: self.env.cams.read()["global"])

    def _calibrate_camera(self, clicks, width, height):
        from ..real.perception import fit_camera, mat_reference_points
        from ..real.robot import REAL_CONFIG
        pts = np.stack(list(mat_reference_points().values()))
        cam, rms = fit_camera(pts, np.asarray(clicks, float), int(width), int(height))
        if REAL_CONFIG.exists():
            cfg = json.loads(REAL_CONFIG.read_text())
            cfg["global_camera_model"] = cam.to_dict()
            REAL_CONFIG.write_text(json.dumps(cfg, indent=2))
        self._say(f"camera calibrated: reprojection error {rms:.1f} px"
                  + ("" if REAL_CONFIG.exists() else " (mock mode: not saved)"))

    def _self_train(self, episodes: int, beta: float):
        from ..real.robot import REAL_CONFIG
        from ..real.self_train import RealWorld, self_train
        if self.env is None:
            raise RuntimeError("connect first")
        cam, image_fn = self._camera()
        if self.mode == "mock":
            shapes = {o.color: o.shape for o in self.env.sim.env.layout.objects}
        else:
            shapes = json.loads(REAL_CONFIG.read_text()).get("shapes", {})
            if not shapes:
                raise RuntimeError("set which shape each colour is (real_robot.json 'shapes')")
        runner, tok = self._runner()
        world = RealWorld(self.env, cam, shapes, image_fn)
        self.stats = dict(episodes=0, success=0, saved_steps=0, target=episodes)
        self._say(f"self-training: {episodes} attempts, teacher drives {beta:.0%} of them")

        def log(m):
            self._say(m)
            self._refresh_view()
        from ..real.self_train import REAL_DATA
        out = REAL_DATA if self.mode == "hardware" else REAL_DATA.parent / "real_data_mock"  # never mix mock into real
        st = self_train(self.env, world, runner, tok, episodes=episodes, beta=beta, log=log,
                        stop=self.stop_flag.is_set, out_dir=out)
        self.stats.update(st)
        self._say(f"self-training done: {st['success']}/{st['episodes']} solved, {st['saved_steps']} steps saved "
                  f"to runs/{out.name}" + (" (train on them with the 'real_finetune' preset)" if self.mode == "hardware" else ""))
