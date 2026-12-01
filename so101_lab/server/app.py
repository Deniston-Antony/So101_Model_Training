"""Web app: training UI, live progress, simulation view and test console.

    python -m so101_lab.server --port 8101          (normally started by ./so101.sh start)
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from fastapi import Request, Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from ..config import (CPU_CORES, GPU_BUDGET_GB, MODELS_DIR, PRESETS, RAM_BUDGET_GB, ROOT, RUNS_DIR,
                      make_config)
from ..monitor import Monitor

STATIC = Path(__file__).resolve().parent / "static"


def _read_json(p: Path, default=None):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:  # zombie check
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except Exception:
        return True


# ============================================================================ training manager
class TrainingManager:
    def __init__(self):
        self.proc: subprocess.Popen | None = None
        self.run_dir: Path | None = None
        self.lock = threading.Lock()
        RUNS_DIR.mkdir(exist_ok=True)

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def runs(self) -> list[dict]:
        out = []
        for st_path in RUNS_DIR.glob("*/status.json"):
            st = _read_json(st_path, {})
            if not st:
                continue
            state = st.get("state")
            if state in ("running", "starting") and not _pid_alive(st.get("pid")):
                state = "interrupted"
            final = st.get("final") or {}
            best = st.get("best") or {}
            out.append(dict(id=st_path.parent.name, preset=st.get("preset"), state=state,
                            progress=st.get("progress"), started=st.get("started"), stage=st.get("stage"),
                            success=(final.get("suites") or {}).get("seen", {}).get("success") if final else None,
                            control=final.get("best_control") if final else None,
                            best_score=best.get("score"), rounds=len(st.get("rounds") or []),
                            pause_reason=st.get("pause_reason"),
                            iteration=st.get("iteration"), hours=round((st.get("active_seconds") or 0) / 3600, 2)))
        return sorted(out, key=lambda r: r.get("started") or 0, reverse=True)

    def current(self) -> Path | None:
        if self.run_dir is not None:
            return self.run_dir
        runs = self.runs()
        return RUNS_DIR / runs[0]["id"] if runs else None

    def _spawn(self, args: list[str], run_dir: Path):
        run_dir.mkdir(parents=True, exist_ok=True)
        log = open(run_dir / "stdout.log", "a")
        env = dict(os.environ)
        env.setdefault("MUJOCO_GL", "egl")
        self.proc = subprocess.Popen([sys.executable, "-m", "so101_lab.train.pipeline", *args], cwd=str(ROOT),
                                     stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        self.run_dir = run_dir

    def start(self, preset: str, overrides: dict | None = None) -> str:
        with self.lock:
            if self.running():
                raise HTTPException(409, "a training run is already in progress")
            make_config(preset)  # validates the preset name
            run_id = time.strftime("%Y%m%d-%H%M%S") + f"_{preset}"
            sets = [f"{k}={v}" for k, v in (overrides or {}).items() if v not in (None, "")]
            self._spawn(["--run-dir", str(RUNS_DIR / run_id), "--preset", preset] + (["--set", *sets] if sets else []),
                        RUNS_DIR / run_id)
            return run_id

    def resume(self, run_id: str, overrides: dict | None = None) -> str:
        """Continue a paused / stopped / interrupted run from where it left off."""
        with self.lock:
            if self.running() and self.run_dir is not None and \
                    _read_json(self.run_dir / "status.json", {}).get("state") == "paused":
                try:  # it has saved everything and is just exiting
                    self.proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
            if self.running():
                raise HTTPException(409, "a training run is already in progress")
            rd = RUNS_DIR / run_id
            if not (rd / "config.json").exists():
                raise HTTPException(404, "unknown run")
            st = _read_json(rd / "status.json", {})
            if st.get("state") == "done":
                raise HTTPException(409, "this run is complete; start a new one (the 'improve' preset continues "
                                         "from the best model)")
            sets = [f"{k}={v}" for k, v in (overrides or {}).items() if v not in (None, "")]
            self._spawn(["--run-dir", str(rd), "--resume"] + (["--set", *sets] if sets else []), rd)
            return run_id

    def _control(self, action: str) -> bool:
        """Ask the running pipeline to pause (save everything) or to finish (final eval + export)."""
        with self.lock:
            if not self.running() or self.run_dir is None:
                return False
            (self.run_dir / "control.json").write_text(json.dumps(dict(action=action, time=time.time())))
            return True

    def pause(self) -> bool:
        return self._control("pause")

    def finish(self) -> bool:
        return self._control("finish")

    def stop(self) -> bool:
        """Stop = pause (the pipeline saves everything on SIGTERM too)."""
        with self.lock:
            if not self.running():
                return False
            os.kill(self.proc.pid, signal.SIGTERM)
            return True

    def auto_resume(self) -> str | None:
        """After the app (or the computer) restarts: continue the latest run if it was interrupted or
        stopped by the system - but never one the user paused on purpose."""
        for r in self.runs():
            if r["state"] == "interrupted" or (r["state"] == "paused" and r.get("pause_reason") == "system"):
                return self.resume(r["id"])
            if r["state"] in ("done", "failed", "stopped", "paused"):
                return None
        return None


# ============================================================================ native viewer
class ViewerManager:
    """Launches MuJoCo's own interactive viewer window on the desktop (optional)."""

    def __init__(self):
        self.proc: subprocess.Popen | None = None

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def open(self, model_path: str | None, scene: dict | None) -> None:
        if self.alive():
            return
        env = dict(os.environ)
        env["MUJOCO_GL"] = "egl"
        env.setdefault("DISPLAY", ":1")
        args = [sys.executable, "-m", "so101_lab.viewer"] + (["--model", model_path] if model_path else [])
        self.proc = subprocess.Popen(args, cwd=str(ROOT), stdin=subprocess.PIPE, env=env, text=True,
                                     stdout=open(RUNS_DIR / "viewer.log", "a"), stderr=subprocess.STDOUT)
        if scene:
            self.send(scene)

    def send(self, msg: dict) -> None:
        if not self.alive():
            return
        try:
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()
        except Exception:
            pass

    def close(self) -> None:
        if self.alive():
            self.proc.terminate()


# ============================================================================ app
def create_app(auto_resume: bool = True) -> FastAPI:
    app = FastAPI(title="SO-101 Bimanual Language Lab")
    mgr = TrainingManager()
    mon = Monitor()
    viewer = ViewerManager()
    from .real_manager import RealRobotManager
    real = RealRobotManager()
    from .test_session import TestSession, available_models
    session = TestSession()
    last_scene: dict = {}

    def viewer_hook(msg):
        if msg.get("type") == "scene":
            last_scene.clear()
            last_scene.update(msg)
        viewer.send(msg)
    session.viewer_hook = viewer_hook
    clients: set[WebSocket] = set()
    cache = dict(resources=None, resources_t=0.0)

    if auto_resume:
        try:
            rid = mgr.auto_resume()
            if rid:
                print(f"continued run {rid} (it was interrupted or stopped by the system)", flush=True)
        except Exception as e:
            print(f"auto-resume failed: {e}", flush=True)

    def resources():
        now = time.time()
        if cache["resources"] is None or now - cache["resources_t"] > 0.9:
            cache["resources"] = mon.snapshot()
            cache["resources_t"] = now
        return cache["resources"]

    def run_status(run_dir: Path | None):
        if run_dir is None:
            return None
        st = _read_json(run_dir / "status.json")
        if st is None:
            return dict(run_id=run_dir.name, state="starting", stage="setup", progress=0.0, stages=[])
        if st.get("state") in ("running", "starting") and not _pid_alive(st.get("pid")):
            st["state"] = "interrupted"
        st.pop("evals", None)
        st.pop("config", None)
        return st

    # ---------------------------------------------------------------- REST
    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/overview")
    def overview():
        return dict(run=run_status(mgr.current()), runs=mgr.runs(), training=mgr.running(), resources=resources(),
                    presets={k: make_config(k) for k in PRESETS},
                    budget=dict(gpu_gb=GPU_BUDGET_GB, ram_gb=RAM_BUDGET_GB, cpus=CPU_CORES),
                    test=session.snapshot(), models=available_models(), viewer=viewer.alive())

    @app.get("/api/run/{run_id}")
    def run_detail(run_id: str):
        rd = RUNS_DIR / run_id
        st = _read_json(rd / "status.json")
        if st is None:
            raise HTTPException(404, "unknown run")
        return st

    @app.get("/api/metrics/{run_id}")
    def metrics(run_id: str, after: int = 0, max_points: int = 600):
        p = RUNS_DIR / run_id / "metrics.jsonl"
        rows = []
        if p.exists():
            for line in p.read_text().splitlines():
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("iteration", 0) > after:
                    rows.append(r)
        if len(rows) > max_points:
            step = len(rows) / max_points
            rows = [rows[int(i * step)] for i in range(max_points)] + [rows[-1]]
        evals = []
        pe = RUNS_DIR / run_id / "evals.jsonl"
        if pe.exists():
            for line in pe.read_text().splitlines():
                try:
                    evals.append(json.loads(line))
                except Exception:
                    pass
        return dict(rows=rows, evals=evals)

    @app.get("/api/log/{run_id}")
    def log(run_id: str, lines: int = 200):
        p = RUNS_DIR / run_id / "log.txt"
        if not p.exists():
            return dict(lines=[])
        return dict(lines=p.read_text().splitlines()[-lines:])

    OVERRIDABLE = ("bc_iters", "dagger_iters", "warmup_steps", "buffer_gb", "workers", "lr", "target", "max_hours",
                   "patience", "round_iters")

    @app.post("/api/train/start")
    def train_start(body: dict = Body(default={})):
        preset = body.get("preset") or "standard"
        if preset not in PRESETS:
            raise HTTPException(400, f"preset must be one of {list(PRESETS)}")
        overrides = {k: body[k] for k in OVERRIDABLE if body.get(k) not in (None, "")}
        return dict(run_id=mgr.start(preset, overrides))

    @app.post("/api/train/stop")
    def train_stop():
        return dict(stopping=mgr.stop())

    @app.post("/api/train/pause")
    def train_pause():
        """Save & pause: weights, optimiser, round state and replay buffer are saved; Continue resumes."""
        if not mgr.pause():
            raise HTTPException(409, "no training run in progress")
        return dict(pausing=True)

    @app.post("/api/train/finish")
    def train_finish():
        """Stop training now and finish: final evaluation of the best weights, export, promotion."""
        if not mgr.finish():
            raise HTTPException(409, "no training run in progress")
        return dict(finishing=True)

    @app.post("/api/train/resume")
    def train_resume(body: dict = Body(...)):
        overrides = {k: body[k] for k in ("target", "max_hours", "patience") if body.get(k) not in (None, "")}
        return dict(run_id=mgr.resume(body["run_id"], overrides))

    @app.get("/api/rounds/{run_id}")
    def rounds(run_id: str):
        p = RUNS_DIR / run_id / "rounds.jsonl"
        out = []
        if p.exists():
            for line in p.read_text().splitlines():
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
        return dict(rounds=out)

    @app.get("/api/examples")
    def examples(n: int = 24, seed: int | None = None):
        from ..lang import grammar as G
        from ..lang.tasks import TaskSampler
        from ..sim.env import sample_layout
        import numpy as np
        rng = np.random.default_rng(seed)
        out = []
        for heldout in (False, True):
            sampler = TaskSampler(rng, None, heldout=heldout)
            k = 0
            while k < (n if not heldout else max(4, n // 3)):
                lay = sample_layout(rng)
                t = sampler.sample(lay, None)
                if t is None:
                    continue
                out.append(dict(text=t.text, group=t.group, heldout=heldout, meaning=t.summary()))
                k += 1
        groups = {g: len(G._split_templates(g, False)) for g in G.TEMPLATE_GROUPS}
        held = {g: len(G._split_templates(g, True)) for g in G.TEMPLATE_GROUPS}
        return dict(examples=out, vocab=G.build_vocab()[2:], vocab_size=len(G.build_vocab()),
                    templates_train=groups, templates_heldout=held, heldout_objects=sorted(G.HELDOUT_COMBOS),
                    colors=G.COLOR_WORDS, shapes=G.SHAPE_WORDS, relations={k: v[1] for k, v in G.RELATIONS.items()},
                    locations={k: v[1] for k, v in G.LOCATIONS.items()})

    @app.get("/api/model")
    def model_card():
        meta = _read_json(MODELS_DIR / "so101_tinyvla.json")
        if meta is None:
            return dict(exists=False)
        f16 = MODELS_DIR / "so101_tinyvla.safetensors"
        f32 = MODELS_DIR / "so101_tinyvla_fp32.pt"
        meta.pop("vocab", None)
        return dict(exists=True, meta=meta, size_fp16=f16.stat().st_size if f16.exists() else None,
                    size_fp32=f32.stat().st_size if f32.exists() else None)

    @app.post("/api/test/scene")
    def test_scene(body: dict = Body(default={})):
        session.submit(dict(type="scene", seed=body.get("seed"), n=body.get("n", 5)))
        return dict(ok=True)

    @app.post("/api/test/command")
    def test_command(body: dict = Body(...)):
        text = (body.get("text") or "").strip()
        if not text:
            raise HTTPException(400, "empty command")
        if session.snapshot().get("busy"):
            raise HTTPException(409, "the robot is still executing the previous command")
        session.submit(dict(type="command", text=text[:200], controller=body.get("controller", "model")))
        return dict(ok=True)

    @app.post("/api/test/stop")
    def test_stop():
        session.submit(dict(type="stop"))
        return dict(ok=True)

    @app.post("/api/test/home")
    def test_home():
        session.submit(dict(type="home"))
        return dict(ok=True)

    @app.post("/api/test/load")
    def test_load(body: dict = Body(...)):
        session.submit(dict(type="load", model_id=body["model_id"]))
        return dict(ok=True)

    @app.post("/api/viewer/open")
    def viewer_open():
        models = available_models()
        st = session.snapshot()
        path = next((m["path"] for m in models if m["id"] == st.get("model_id")), None)
        viewer.open(path, dict(last_scene) if last_scene else None)
        return dict(ok=True, alive=viewer.alive())

    @app.post("/api/viewer/close")
    def viewer_close():
        viewer.close()
        return dict(ok=True)

    @app.get("/api/frame/{source}/{part}")
    def frame(source: str, part: str):
        """Latest frame as a plain JPEG (handy for screenshots / debugging)."""
        if source == "test" and session.frame:
            data = session.frame[1] if part == "display" else session.frame[2]
            return Response(data, media_type="image/jpeg")
        rd = mgr.current()
        p = rd / "live" / f"{part}.jpg" if rd else None
        if p and p.exists():
            return Response(p.read_bytes(), media_type="image/jpeg")
        raise HTTPException(404, "no frame yet")

    # ---------------------------------------------------------------- real robot
    @app.get("/api/real/status")
    def real_status():
        return real.status()

    @app.get("/api/real/frame")
    def real_frame():
        data = real.jpeg()
        if not data:
            raise HTTPException(404, "no camera frame yet")
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/real/points")
    def real_points():
        from ..real.perception import mat_reference_points
        return dict(points=list(mat_reference_points()))

    @app.post("/api/real/{action}")
    async def real_action(action: str, request: Request):
        body = {}
        try:
            body = await request.json()
        except Exception:
            pass
        allowed = {"connect", "disconnect", "estop", "stop", "release", "command", "calibrate_camera", "self_train"}
        if action not in allowed:
            raise HTTPException(404, "unknown action")
        if action == "command" and not body.get("watching"):
            raise HTTPException(400, "confirm that you are watching the robot")
        real.submit(dict(body, type=action))
        return dict(ok=True)

    # ---------------------------------------------------------------- WebSocket
    def latest_frames() -> list[dict]:
        """Most recent training-eval frame (any age) and test frame, sent to new clients."""
        out = []
        rd = mgr.current()
        if rd is not None and (rd / "live" / "meta.json").exists():
            try:
                out.append(dict(type="frame", source="train",
                                display=base64.b64encode((rd / "live" / "display.jpg").read_bytes()).decode(),
                                strip=base64.b64encode((rd / "live" / "strip.jpg").read_bytes()).decode(),
                                meta=json.loads((rd / "live" / "meta.json").read_text())))
            except Exception:
                pass
        fr = session.frame
        if fr is not None:
            out.append(dict(type="frame", source="test", display=base64.b64encode(fr[1]).decode(),
                            strip=base64.b64encode(fr[2]).decode(), meta=fr[3]))
        return out

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        clients.add(sock)
        try:
            for m in latest_frames():
                await sock.send_text(json.dumps(m, default=float))
            while True:
                await sock.receive_text()  # keep-alive / ignored
        except WebSocketDisconnect:
            pass
        finally:
            clients.discard(sock)

    async def broadcaster():
        last_live = None
        last_test = 0
        last_status = 0.0
        while True:
            await asyncio.sleep(0.07)
            if not clients:
                continue
            msgs = []
            now = time.time()
            if now - last_status > 1.0:
                last_status = now
                msgs.append(dict(type="status", run=run_status(mgr.current()), runs=mgr.runs(),
                                 training=mgr.running(), resources=resources(), test=session.snapshot(),
                                 models=available_models(), viewer=viewer.alive()))
            rd = mgr.current()
            if rd is not None:
                mp = rd / "live" / "meta.json"
                try:
                    mt = mp.stat().st_mtime
                except OSError:
                    mt = None
                if mt and mt != last_live and now - mt < 30:
                    last_live = mt
                    try:
                        meta = json.loads(mp.read_text())
                        d = (rd / "live" / "display.jpg").read_bytes()
                        s = (rd / "live" / "strip.jpg").read_bytes()
                        msgs.append(dict(type="frame", source="train", display=base64.b64encode(d).decode(),
                                         strip=base64.b64encode(s).decode(), meta=meta))
                    except Exception:
                        pass
            fr = session.frame
            if fr is not None and fr[0] != last_test:
                last_test = fr[0]
                msgs.append(dict(type="frame", source="test", display=base64.b64encode(fr[1]).decode(),
                                 strip=base64.b64encode(fr[2]).decode(), meta=fr[3]))
            for m in msgs:
                data = json.dumps(m, default=float)
                for c in list(clients):
                    try:
                        await c.send_text(data)
                    except Exception:
                        clients.discard(c)

    @app.on_event("startup")
    async def _start():
        asyncio.create_task(broadcaster())

    @app.on_event("shutdown")
    def _shutdown():
        viewer.close()

    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8101)
    ap.add_argument("--no-auto-resume", action="store_true")
    args = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    import uvicorn
    uvicorn.run(create_app(auto_resume=not args.no_auto_resume), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
