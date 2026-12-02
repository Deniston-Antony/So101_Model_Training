"""Autonomous training pipeline for TinyVLA.

Fixed presets (smoke | quick | standard | full | finetune | real_finetune):
    setup -> collect (expert demos) -> train_bc -> dagger -> final_eval -> export -> done

"improve" preset - train until it performs better:
    setup -> collect -> rounds (train ~15k iterations, then score on fixed scenes; repeat) -> final_eval -> export
  The best round so far is kept in runs/<id>/best/ and promoted to models/ as soon as it beats
  the deployed model. It stops at the target success, after `patience` rounds without
  improvement, after `max_hours` of training, or when the user presses "Finish".

Save & pause / Continue (any preset): the web server writes runs/<id>/control.json with
{"action": "pause"} (or "finish"). The pipeline then saves everything - weights, optimiser, round
state, the GPU replay buffer (to runs/<id>/replay/) and a usable copy of the current model
(runs/<id>/paused/) - and exits. `--resume` continues exactly where it stopped. SIGTERM (stop /
shutdown) is handled the same way.

Run:  python -m so101_lab.train.pipeline --run-dir runs/<id> --preset improve [--resume]

Everything the web UI shows comes from files in the run directory:
  status.json   current state (atomic rewrite ~2x per second)
  metrics.jsonl training curves          evals.jsonl   periodic evaluation results
  rounds.jsonl  round scores ("improve") log.txt       human-readable log
  live/         latest evaluation frames  checkpoint.pt resumable state
  policy_latest.pt  weights handed to workers
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import queue
import shutil
import signal
import sys
import time
import traceback
from collections import deque
from pathlib import Path

import numpy as np

from ..config import GPU_BUDGET_GB, MODELS_DIR, ROOT, make_config
from ..sim.expert import N_AUX
from ..viz import atomic_write

N_MODES = 6  # reach, home, hold, pick, place, push
CAPABILITIES = "reach+pick+place+stack+push+handover+everyday-objects"

STAGES_FIXED = [
    ("setup", "Environment & model setup"),
    ("collect", "Expert demonstrations"),
    ("train_bc", "Behaviour cloning"),
    ("dagger", "DAgger self-correction"),
    ("final_eval", "Final evaluation"),
    ("export", "Export small model"),
]
STAGES_ROUNDS = [
    ("setup", "Environment & model setup"),
    ("collect", "Expert demonstrations"),
    ("rounds", "Train until better (rounds)"),
    ("final_eval", "Final evaluation"),
    ("export", "Export small model"),
]
STAGE_WEIGHT = {"setup": 0.02, "collect": 0.06, "train_bc": 0.40, "dagger": 0.42, "final_eval": 0.09, "export": 0.01,
                "rounds": 0.82}


class Interrupt(Exception):
    """Raised inside the run when the user pauses (or finishes) it."""

    def __init__(self, action: str):
        super().__init__(action)
        self.action = action


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def deploy_score(res: dict | None) -> float:
    """0.5 x seen + 0.15 x unseen phrasing + 0.15 x unseen objects + 0.2 x new looks (best read-out)."""
    su = (res or {}).get("suites") or {}
    seen = su.get("seen", {}).get("success")
    if seen is None:
        return -1.0
    return 0.5 * seen + 0.15 * su.get("unseen_phrasing", {}).get("success", seen) + \
        0.15 * su.get("unseen_objects", {}).get("success", seen) + 0.2 * su.get("new_looks", {}).get("success", seen)


def round_score(res: dict | None) -> float:
    """Score of a round evaluation: 0.7 x seen + 0.3 x new looks (best read-out)."""
    su = (res or {}).get("suites") or {}
    seen = su.get("seen", {}).get("success")
    if seen is None:
        return -1.0
    return 0.7 * seen + 0.3 * su.get("new_looks", {}).get("success", seen)


# ============================================================================ run state
class RunState:
    def __init__(self, run_dir: Path, cfg: dict, resume: bool):
        self.dir = run_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "live").mkdir(exist_ok=True)
        old = {}
        if resume and (self.dir / "status.json").exists():
            try:
                old = json.loads((self.dir / "status.json").read_text())
            except Exception:
                old = {}
        stages = STAGES_ROUNDS if cfg.get("continuous") else STAGES_FIXED
        self.status = dict(
            run_id=self.dir.name, preset=cfg["preset"], config=cfg, state="starting", stage="setup",
            stages=[dict(key=k, label=l, status="pending", progress=0.0) for k, l in stages],
            progress=0.0, eta_s=None, started=old.get("started", time.time()), pid=os.getpid(),
            iteration=0, total_iters=cfg.get("total_iters"), latest={}, eval=None, evals=[], data={},
            model={}, final=None, export=None, message="", resumed=resume, continuous=bool(cfg.get("continuous")),
            active_seconds=old.get("active_seconds", 0.0), rounds=old.get("rounds", []), best=old.get("best"),
            target=cfg.get("target"), max_hours=cfg.get("max_hours"), pauses=old.get("pauses", 0),
        )
        self._t_active = time.time()
        self._last_write = 0.0
        self.metrics_f = open(self.dir / "metrics.jsonl", "a")
        self.evals_f = open(self.dir / "evals.jsonl", "a")
        self.log_f = open(self.dir / "log.txt", "a")

    def log(self, msg: str) -> None:
        line = time.strftime("%H:%M:%S ") + msg
        print(line, flush=True)
        self.log_f.write(line + "\n")
        self.log_f.flush()
        self.status["message"] = msg

    def set_stage(self, key: str, progress: float = 0.0) -> None:
        self.status["stage"] = key
        seen = False
        for s in self.status["stages"]:
            if s["key"] == key:
                s["status"], s["progress"], seen = "active", progress, True
            elif not seen:
                s["status"], s["progress"] = "done", 1.0
            else:
                s["status"], s["progress"] = "pending", 0.0
        self._overall()
        self.write(force=True)

    def stage_progress(self, p: float) -> None:
        for s in self.status["stages"]:
            if s["key"] == self.status["stage"]:
                s["progress"] = float(min(1.0, max(0.0, p)))
        self._overall()

    def _overall(self) -> None:
        tot = 0.0
        for s in self.status["stages"]:
            tot += STAGE_WEIGHT[s["key"]] * (1.0 if s["status"] == "done" else s["progress"] if s["status"] == "active" else 0.0)
        self.status["progress"] = round(tot, 4)

    def write(self, force: bool = False) -> None:
        now = time.time()
        if not force and now - self._last_write < 0.5:
            return
        self._last_write = now
        self.status["updated"] = now
        self.status["active_seconds"] = self.status.get("active_seconds", 0.0) + (now - self._t_active)
        self._t_active = now
        atomic_write(self.dir / "status.json", json.dumps(self.status, default=float))

    def metric(self, rec: dict) -> None:
        self.metrics_f.write(json.dumps(rec, default=float) + "\n")
        self.metrics_f.flush()

    def eval_record(self, rec: dict) -> None:
        self.evals_f.write(json.dumps(rec, default=float) + "\n")
        self.evals_f.flush()


# ============================================================================ GPU replay
class GPUReplay:
    """FIFO replay buffer that lives on the GPU (images as uint8). Can be saved to / loaded from
    disk (Save & pause), streamed in chunks so host memory stays small."""

    def __init__(self, capacity: int, device, chunk: int = 10, max_tokens: int = 32):
        import torch
        from ..sim.scene import GLOBAL_WH, WRIST_WH
        self.torch = torch
        gw, gh = GLOBAL_WH
        ww, wh = WRIST_WH
        spec = {
            "global": ((gh, gw, 3), torch.uint8), "left": ((wh, ww, 3), torch.uint8),
            "right": ((wh, ww, 3), torch.uint8), "q": ((12,), torch.float32),
            "chunk": ((chunk, 12), torch.float32), "aux": ((2, N_AUX), torch.float32),
            "modes": ((2,), torch.int64), "tokens": ((max_tokens,), torch.int64),
        }
        self.cap = int(capacity)
        self.data = {k: torch.empty((self.cap, *shape), dtype=dt, device=device) for k, (shape, dt) in spec.items()}
        self.size = 0
        self.ptr = 0
        self.added = 0
        self.device = device

    @staticmethod
    def bytes_per_sample(chunk: int = 10, max_tokens: int = 32) -> int:
        from ..sim.scene import GLOBAL_WH, WRIST_WH
        return (GLOBAL_WH[0] * GLOBAL_WH[1] * 3 + 2 * WRIST_WH[0] * WRIST_WH[1] * 3
                + 4 * (12 + chunk * 12 + 2 * N_AUX) + 8 * (2 + max_tokens))

    def add(self, arrays: dict) -> None:
        torch = self.torch
        n = len(arrays["q"])
        if n > self.cap:
            arrays = {k: v[-self.cap:] for k, v in arrays.items()}
            n = self.cap
        aux = arrays["aux"]
        if aux.shape[-1] != N_AUX:  # data recorded with an older label layout (e.g. real-robot runs)
            pad = np.zeros((*aux.shape[:-1], N_AUX), np.float32)
            pad[..., :min(N_AUX, aux.shape[-1])] = aux[..., :N_AUX]
            arrays = dict(arrays, aux=pad)
        first = min(n, self.cap - self.ptr)
        for k, buf in self.data.items():
            src = torch.from_numpy(np.ascontiguousarray(arrays[k])).to(self.device)
            if src.dtype != buf.dtype:
                src = src.to(buf.dtype)
            buf[self.ptr:self.ptr + first] = src[:first]
            if first < n:
                buf[:n - first] = src[first:]
        self.ptr = (self.ptr + n) % self.cap
        self.size = min(self.cap, self.size + n)
        self.added += n

    def sample(self, b: int) -> dict:
        idx = self.torch.randint(0, self.size, (b,), device=self.device)
        return {k: v[idx] for k, v in self.data.items()}

    def save(self, path: Path, chunk: int = 4096) -> int:
        """Write the filled part to path/<key>.npy (+ meta.json). Returns bytes written."""
        path = Path(path)
        tmp = path.with_name(path.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        total = 0
        for k, buf in self.data.items():
            dtype = np.dtype(str(buf.dtype).split(".")[-1])
            with open(tmp / f"{k}.npy", "wb") as f:  # plain sequential writes (much faster than a memmap)
                np.lib.format.write_array_header_2_0(f, dict(descr=np.lib.format.dtype_to_descr(dtype),
                                                             fortran_order=False, shape=(self.size, *buf.shape[1:])))
                for i in range(0, self.size, chunk):
                    a = buf[i:min(self.size, i + chunk)].cpu().numpy()
                    f.write(a.tobytes())
                    total += a.nbytes
        (tmp / "meta.json").write_text(json.dumps(dict(size=self.size, ptr=self.ptr, added=self.added, cap=self.cap,
                                                       n_aux=N_AUX)))
        shutil.rmtree(path, ignore_errors=True)
        os.replace(tmp, path)
        return total

    def load(self, path: Path, chunk: int = 4096) -> int:
        """Fill the buffer from a saved copy (as much as fits). Returns samples loaded."""
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        if meta.get("n_aux") != N_AUX:
            return 0
        n = min(int(meta["size"]), self.cap)
        for k, buf in self.data.items():
            arr = np.load(path / f"{k}.npy", mmap_mode="r")
            if arr.shape[1:] != tuple(buf.shape[1:]):
                return 0
            for i in range(0, n, chunk):
                j = min(n, i + chunk)
                buf[i:j] = self.torch.from_numpy(np.array(arr[i:j])).to(self.device, buf.dtype)
        self.size = n
        self.ptr = int(meta["ptr"]) % self.cap if n == self.cap else n % self.cap
        self.added = int(meta.get("added", n))
        return n


# ============================================================================ pipeline
class Pipeline:
    def __init__(self, run_dir: Path, cfg: dict, resume: bool):
        self.run_dir = run_dir
        self.cfg = cfg
        self.resume = resume
        self.st = RunState(run_dir, cfg, resume)
        self.stop_requested = False      # SIGTERM / SIGINT: save everything and exit (like pause)
        self.procs: dict = {}
        self.restarts = 0
        self.policy_path = run_dir / "policy_latest.pt"
        self.control_path = run_dir / "control.json"
        self.version = -1
        self.ep_stats = deque(maxlen=400)
        self.rate_t0 = time.time()
        self.rate_n = 0
        self.incoming_rate = 0.0
        self.total_steps_in = 0
        self.total_episodes = 0
        self.eval_results: dict = {}     # tag -> list of eval results
        self.it = 0
        self.last_eval = None
        self.credit = 0.0                # replay-ratio token bucket (samples the trainer may still draw)
        self.wait_s = 0.0                # time spent waiting for fresh data
        self.snapshots: dict = {}        # version -> EMA weights (CPU) awaiting evaluation
        self.scores: dict = {}           # version -> dict(score, iteration, ...)
        self.latest_val = None
        self.pcfg_dict = None
        self.round = 0                   # "improve": current round
        self.round_start_it = 0
        self.no_improve = 0
        self.finishing = False

    # ------------------------------------------------------------------ control (pause / finish)
    def check_control(self) -> None:
        """Raise Interrupt('pause') or switch to finishing when the user asked for it."""
        if self.stop_requested:
            raise Interrupt("system")   # SIGTERM: app/computer shutting down - resumes by itself later
        try:
            raw = self.control_path.read_text()
        except OSError:
            return
        try:
            action = json.loads(raw).get("action")
        except Exception:
            action = None
        self.control_path.unlink(missing_ok=True)
        if action == "pause":
            raise Interrupt("pause")
        if action == "finish" and not self.finishing:
            self.finishing = True
            self.st.log("finish requested: wrapping up with the best weights so far")

    # ------------------------------------------------------------------ workers
    def start_workers(self):
        from .workers import Control, evaluator
        ctx = mp.get_context("spawn")
        self.ctx = ctx
        self.out_q = ctx.Queue(maxsize=48)
        self.job_q = ctx.Queue()
        self.ctl = Control(ctx)
        seed = self.cfg["seed"] * 1000 + int(time.time()) % 1000
        for i in range(self.cfg["workers"]):
            self._spawn_data_worker(i, seed + i)
        suite = {"seen": int(self.cfg.get("periodic_eval", 16))}
        p = ctx.Process(target=evaluator, name="evaluator",
                        args=(seed + 99, self.out_q, self.job_q, self.ctl, str(self.policy_path),
                              str(self.run_dir / "live"), suite), daemon=True)
        p.start()
        self.procs["eval"] = p
        self.st.log(f"started {self.cfg['workers']} simulation workers + 1 evaluator")

    def _spawn_data_worker(self, i, seed):
        from .workers import data_worker
        p = self.ctx.Process(target=data_worker, name=f"sim-worker-{i}",
                             args=(i, seed, self.out_q, self.job_q, self.ctl, str(self.policy_path),
                                   bool(self.cfg.get("all_data", False)), float(self.cfg.get("randomize", 0.8)),
                                   float(self.cfg.get("reach_share", 0.3)), int(self.cfg.get("record_every", 2)),
                                   float(self.cfg.get("approach_share", 0.25)),
                                   self.cfg.get("friction_range")),
                             daemon=True)
        p.start()
        self.procs[i] = p

    def check_workers(self):
        for k, p in list(self.procs.items()):
            if not p.is_alive() and not self.ctl.stop.is_set():
                self.restarts += 1
                if self.restarts > 20:
                    raise RuntimeError("workers keep crashing; see log")
                self.st.log(f"worker {k} exited (code {p.exitcode}); restarting")
                if k == "eval":
                    from .workers import evaluator
                    suite = {"seen": int(self.cfg.get("periodic_eval", 16))}
                    np_ = self.ctx.Process(target=evaluator, name="evaluator",
                                           args=(int(time.time()) % 100000, self.out_q, self.job_q, self.ctl,
                                                 str(self.policy_path), str(self.run_dir / "live"), suite), daemon=True)
                    np_.start()
                    self.procs["eval"] = np_
                else:
                    self._spawn_data_worker(k, int(time.time()) % 100000 + k)

    def stop_workers(self):
        if not hasattr(self, "ctl"):
            return
        self.ctl.stop.set()
        t0 = time.time()
        while time.time() - t0 < 8:
            try:
                self.out_q.get(timeout=0.1)  # unblock workers waiting on a full queue
            except Exception:
                pass
            if all(not p.is_alive() for p in self.procs.values()):
                break
        for p in self.procs.values():
            if p.is_alive():
                p.kill()  # workers ignore SIGTERM while busy (see workers._on_term)
            p.join(timeout=2)
        for q in (getattr(self, "out_q", None), getattr(self, "job_q", None)):
            if q is not None:
                q.cancel_join_thread()  # never block the process exit on unread queue data

    # ------------------------------------------------------------------ messages
    def drain(self, max_items: int = 8, timeout: float = 0.0) -> int:
        n = 0
        while n < max_items:
            try:
                msg = self.out_q.get(timeout=timeout) if (timeout and n == 0) else self.out_q.get_nowait()
            except queue.Empty:
                break
            n += 1
            kind = msg[0]
            if kind == "episode":
                _, wid, arrays, meta = msg
                nsteps = len(arrays["q"])
                if self.val is not None and meta.get("kind") in ("kinematic", "demo", "approach") and self.val.size < self.val.cap and np.random.rand() < 0.04:
                    self.val.add(arrays)
                else:
                    self.replay.add(arrays)
                    r = self.cfg.get("max_replay_ratio", 0)
                    if r:
                        self.credit = min(self.credit + nsteps * r, r * self.replay.cap)
                self.total_steps_in += nsteps
                self.total_episodes += 1
                self.rate_n += nsteps
                self.ep_stats.append(meta)
            elif kind == "eval":
                rec = dict(msg[2])
                rec["time"] = time.time()
                rec["train_iteration"] = self.it
                self.last_eval = rec
                self.st.status["eval"] = rec
                self.st.status["evals"].append(rec)
                self.st.status["evals"] = self.st.status["evals"][-300:]
                self.st.eval_record(rec)
                g, c = rec.get("success_seen_goal"), rec.get("success_seen_chunk")
                self.st.log(f"eval @it {rec.get('iteration')}: success on {rec.get('episodes')} fixed episodes - "
                            f"goal read-out {g:.0%}, end-to-end read-out {c:.0%}" if g is not None else f"eval: {rec}")
                v = rec.get("version")
                if g is not None and v is not None:
                    snap = self.snapshots.get(v, {})
                    self.scores[v] = dict(score=(g + c) / 2, goal=g, chunk=c, iteration=rec.get("iteration"),
                                          val_loss=snap.get("val_loss"))
            elif kind == "eval_result":
                res = msg[2]
                self.eval_results.setdefault(res.get("tag", "final"), []).append(res)
            elif kind == "hello":
                self.st.log(f"worker {msg[1]} ready (pid {msg[2]})")
            elif kind == "error":
                self.st.log(f"worker {msg[1]} error:\n{msg[2]}")
        now = time.time()
        if now - self.rate_t0 > 2.0:
            self.incoming_rate = 0.7 * self.incoming_rate + 0.3 * self.rate_n / (now - self.rate_t0) if self.incoming_rate else self.rate_n / (now - self.rate_t0)
            self.rate_t0, self.rate_n = now, 0
        return n

    def best_version(self):
        """Highest periodic-evaluation score; ties go to the later (longer-trained) checkpoint."""
        cands = [(sc["score"], sc.get("iteration") or 0, v) for v, sc in self.scores.items() if v in self.snapshots]
        return max(cands)[2] if cands else None

    def data_status(self) -> dict:
        from .workers import MODE_NAMES
        pol = [m for m in self.ep_stats if m["policy"]]
        pol_goal = [m for m in pol if m.get("kind") == "dagger_goal"]
        exp = [m for m in self.ep_stats if m.get("kind") in ("expert", "demo")]
        kin = [m for m in self.ep_stats if m.get("kind") == "kinematic"]
        n_steps = sum(m.get("n", 0) for m in self.ep_stats) or 1
        return dict(buffer=self.replay.size, capacity=self.replay.cap, val=self.val.size if self.val else 0,
                    incoming_steps_per_s=round(self.incoming_rate, 1), episodes=self.total_episodes,
                    steps_total=self.total_steps_in, mode=MODE_NAMES.get(self.ctl.mode.value, "?"),
                    beta=round(self.ctl.beta.value, 3),
                    learner_success=round(float(np.mean([m["success"] for m in pol_goal])), 3) if len(pol_goal) >= 8 else None,
                    learner_success_e2e=round(float(np.mean([m["success"] for m in pol if m.get("kind") == "dagger_chunk"])), 3)
                    if len([m for m in pol if m.get("kind") == "dagger_chunk"]) >= 8 else None,
                    learner_episodes=len(pol),
                    expert_success=round(float(np.mean([m["success"] for m in exp])), 3) if exp else None,
                    recent_kinematic_share=round(len(kin) / max(1, len(self.ep_stats)), 2),
                    reach_sample_share=round(sum(m.get("n", 0) for m in self.ep_stats if not m.get("manip")) / n_steps, 2),
                    approach_sample_share=round(sum(m.get("n", 0) for m in self.ep_stats if m.get("kind") == "approach") / n_steps, 2),
                    workers=sum(p.is_alive() for p in self.procs.values()), restarts=self.restarts,
                    buffer_gb=round(self.replay.cap * GPUReplay.bytes_per_sample() / 1e9, 2))

    # ------------------------------------------------------------------ data
    def _load_real_data(self, cfg) -> None:
        """Episodes recorded on the physical robot (real/self_train.py) join the replay buffer,
        repeated `real_repeat` times so they are not drowned by simulated data."""
        if not cfg.get("real_data"):
            return
        from ..real.self_train import REAL_DATA
        files = sorted(REAL_DATA.glob("*.npz"))
        n = 0
        for f in files:
            d = dict(np.load(f))
            for _ in range(int(cfg.get("real_repeat", 4))):
                self.replay.add(d)
            n += len(d["q"])
        self.st.log(f"loaded {len(files)} real-robot episodes ({n} steps) x{cfg.get('real_repeat', 4)} into the replay buffer")

    def collect(self, need: int):
        st = self.st
        st.set_stage("collect")
        t0 = time.time()
        k = 0
        while self.replay.size < need:
            self.drain(max_items=16, timeout=0.5)
            st.stage_progress(self.replay.size / need)
            st.status["data"] = self.data_status()
            el = time.time() - t0
            st.status["eta_s"] = None if self.replay.size == 0 else el / max(self.replay.size, 1) * (need - self.replay.size)
            st.write()
            k += 1
            if k % 4 == 0:
                self.check_control()
            if time.time() - t0 > 5:
                self.check_workers()
        st.log(f"collected {self.replay.size:,} steps from {self.total_episodes} demonstrations in {time.time() - t0:.0f}s")

    # ------------------------------------------------------------------ evaluation jobs
    def run_eval(self, sizes: dict, tag: str, stage_progress: bool = True) -> list:
        """Score the currently published weights on fixed episodes (both read-outs, same scenes).
        Data workers and the evaluator all help; returns the results."""
        from .workers import MODE_EVAL
        prev_mode = self.ctl.mode.value
        self.eval_results[tag] = []
        self.ctl.mode.value = MODE_EVAL
        jobs = [(s, i, c, tag) for s, n in sizes.items() for i in range(n) for c in ("goal", "chunk")]
        for j in jobs:
            self.job_q.put(j)
        n_jobs = len(jobs)
        t0 = time.time()
        k = 0
        try:
            while len(self.eval_results[tag]) < n_jobs:
                self.drain(max_items=32, timeout=0.5)
                done = len(self.eval_results[tag])
                if stage_progress:
                    self.st.stage_progress(done / n_jobs)
                self.st.status["eta_s"] = (time.time() - t0) / max(done, 1) * (n_jobs - done) + 10 if done else None
                self.st.status["eval_progress"] = dict(tag=tag, done=done, total=n_jobs)
                self.st.write()
                k += 1
                if k % 4 == 0:
                    self.check_control()
                self.check_workers()
        except Interrupt:
            while True:  # drop the queued jobs so nothing runs them after resuming
                try:
                    self.job_q.get_nowait()
                except queue.Empty:
                    break
            raise
        finally:
            self.st.status.pop("eval_progress", None)
            self.ctl.mode.value = prev_mode
        return self.eval_results[tag]

    def summarise(self, res: list, partial: bool = False) -> dict:
        out = dict(episodes=len(res), partial=partial, by_control={}, groups={}, suites={})
        for c in ("goal", "chunk"):
            rc = [x for x in res if x.get("control", "goal") == c]
            suites = {}
            for s in ("seen", "unseen_phrasing", "unseen_objects", "new_looks"):
                r = [x for x in rc if x["suite"] == s]
                if not r:
                    continue
                k = sum(x["success"] for x in r)
                reach = [d for x in r for a, d in x["dist"].items()]
                suites[s] = dict(n=len(r), success=k / len(r), ci95=wilson(k, len(r)),
                                 contact_rate=float(np.mean([x["contact"] for x in r])),
                                 median_dist_cm=float(np.median(reach) * 100) if reach else None)
            if suites:
                out["by_control"][c] = suites
            seen = [x for x in rc if x["suite"] == "seen"]
            out["groups"][c] = {g: dict(n=len([x for x in seen if x["group"] == g]),
                                        success=float(np.mean([x["success"] for x in seen if x["group"] == g])))
                                for g in sorted({x["group"] for x in seen})}
        best = None
        for c, suites in out["by_control"].items():
            if "seen" in suites and (best is None or suites["seen"]["success"] > out["by_control"][best]["seen"]["success"]):
                best = c
        out["best_control"] = best
        if best:
            out["suites"] = out["by_control"][best]
        fails = [dict(text=x["text"], suite=x["suite"], control=x.get("control"),
                      dist={a: round(d * 100, 1) for a, d in x["dist"].items()})
                 for x in res if not x["success"] and x.get("control") == best]
        out["failures"] = fails[:25]
        return out

    # ------------------------------------------------------------------ model files
    def _meta(self, results: dict | None, extra: dict | None = None) -> dict:
        from ..lang.grammar import MAX_TOKENS
        meta = dict(name="SO101-TinyVLA", capabilities=CAPABILITIES, run_id=self.run_dir.name, preset=self.cfg["preset"],
                    vocab=self.tok.vocab, params=self.n_params, iterations=self.it, results=results, created=time.time(),
                    inputs=dict(global_camera="3x96x128 RGB", wrist_cameras="2 x 3x64x64 RGB",
                                joints="12 (6 per arm)", text=f"up to {MAX_TOKENS} words"),
                    outputs="10-step chunk of 12 joint targets (1 s @ 10 Hz) + intent + object/destination/size")
        meta.update(extra or {})
        return meta

    def export_to(self, folder: Path, ema, meta: dict) -> int:
        from ..model.runner import export_safetensors, save_policy
        folder.mkdir(parents=True, exist_ok=True)
        size16 = export_safetensors(ema, folder / "so101_tinyvla.safetensors", meta)
        save_policy(folder / "so101_tinyvla_fp32.pt", ema, extra=dict(iteration=self.it, stage=meta.get("stage", "export")))
        return size16

    def deployed(self) -> tuple[str, float, float]:
        """(capabilities, deploy score, round score) of the model in models/."""
        p = MODELS_DIR / "so101_tinyvla.json"
        if not p.exists():
            return "", -1.0, -1.0
        try:
            m = json.loads(p.read_text())
        except Exception:
            return "", -1.0, -1.0
        rs = m.get("round_score")
        return m.get("capabilities", ""), deploy_score(m.get("results")), \
            float(rs) if rs is not None else round_score(m.get("results"))

    def promote(self, ema, meta: dict, score: float, kind: str) -> bool:
        """Copy the model to models/ if it is better than the deployed one. kind: 'deploy' compares
        full final evaluations, 'round' compares round scores. A model with more skills replaces one
        with fewer only once it is genuinely trained (score >= 0.5)."""
        if self.cfg["preset"] == "smoke":
            return False
        caps, old_deploy, old_round = self.deployed()
        old = old_deploy if kind == "deploy" else old_round
        upgrade = caps != CAPABILITIES and score >= 0.5
        better = caps == CAPABILITIES and score > old
        if not (upgrade or better):
            return False
        MODELS_DIR.mkdir(exist_ok=True)
        if upgrade and (MODELS_DIR / "so101_tinyvla.json").exists():
            arch = MODELS_DIR / "archive" / (caps or "reach_only")
            arch.mkdir(parents=True, exist_ok=True)
            for f in MODELS_DIR.glob("so101_tinyvla*"):
                if f.is_file():
                    f.replace(arch / f.name)
            self.st.log(f"archived the previous model ({caps or 'reach only'}) to {arch}")
        self.export_to(MODELS_DIR, ema, meta)
        self.st.log(f"promoted to models/ ({kind} score {score:.3f} vs {old:.3f} of the previous model)")
        return True

    # ------------------------------------------------------------------ main
    def run(self):
        try:
            self._run()
        except Interrupt as e:
            self.pause(e.action)

    def _run(self):
        import torch
        cfg = self.cfg
        st = self.st
        st.status["state"] = "running"
        st.set_stage("setup")
        st.log(f"run {self.run_dir.name}: preset={cfg['preset']} resume={self.resume}")
        self.control_path.unlink(missing_ok=True)
        torch.set_num_threads(1)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        dev = torch.device("cuda")
        self.dev = dev
        total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
        # GPU budget: the trainer's allocator is capped; the remaining ~1.6 GB of the 8 GB budget
        # covers the CUDA context and the EGL rendering contexts of the workers/evaluator/UI.
        frac = min(0.95, max(0.1, (GPU_BUDGET_GB - 1.6) / total_gb))
        torch.cuda.set_per_process_memory_fraction(frac, 0)
        st.log(f"GPU budget {GPU_BUDGET_GB:.1f} GB of {total_gb:.1f} GB -> trainer allocator cap {frac * total_gb:.2f} GB")

        from ..lang.grammar import MAX_TOKENS, Tokenizer
        from ..model.policy import PolicyConfig, TinyVLA, count_params
        from ..model.runner import (AUX_CENTER, AUX_SCALE, CHUNK_SCALE, images_to_tensor, q_to_tensor,
                                    save_policy)
        from ..sim.expert import CHUNK

        self.tok = tok = Tokenizer()
        (self.run_dir / "vocab.json").write_text(json.dumps(tok.vocab))
        pcfg = PolicyConfig(vocab_size=len(tok), max_tokens=MAX_TOKENS, chunk=CHUNK)
        model = TinyVLA(pcfg).to(dev)
        ema = copy.deepcopy(model).eval()
        for p in ema.parameters():
            p.requires_grad_(False)
        self.model, self.ema = model, ema
        self.n_params = n_params = count_params(model)
        st.status["model"] = dict(params=n_params, size_fp32_mb=round(n_params * 4 / 1e6, 2),
                                  size_fp16_mb=round(n_params * 2 / 1e6, 2), config=pcfg.to_dict(), vocab=len(tok))
        st.log(f"TinyVLA: {n_params:,} parameters ({n_params * 4 / 1e6:.2f} MB fp32, {n_params * 2 / 1e6:.2f} MB fp16)")
        decay, no_decay = [], []
        for n_, p in model.named_parameters():
            (no_decay if p.dim() < 2 or "emb" in n_ or "pos" in n_ or "arm_q" in n_ else decay).append(p)
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]},
                                 {"params": no_decay, "weight_decay": 0.0}], lr=cfg["lr"], betas=(0.9, 0.98),
                                fused=True)
        self.opt = opt
        ckpt_path = self.run_dir / "checkpoint.pt"
        resumed_ck = self.resume and ckpt_path.exists()
        if not resumed_ck:
            self._init_weights(model, ema, pcfg)
        if cfg.get("all_data"):
            st.log("training on ALL phrasings and objects (held-out sets included) for deployment")
        it0 = 0
        ck = None
        if resumed_ck:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"])
            ema.load_state_dict(ck["ema"])
            opt.load_state_dict(ck["opt"])
            it0 = ck["iteration"]
            self.version = ck.get("version", 0)
            st.status["evals"] = ck.get("evals", [])
            rs = ck.get("round_state") or {}
            self.round = rs.get("round", 0)
            self.round_start_it = rs.get("round_start_it", it0)
            self.no_improve = rs.get("no_improve", 0)
            self.finishing = rs.get("finishing", False)
            st.status["rounds"] = rs.get("rounds", st.status.get("rounds", []))
            st.status["best"] = rs.get("best", st.status.get("best"))
            st.log(f"resumed from checkpoint at iteration {it0}" + (f" (round {self.round + 1})" if cfg.get("continuous") else ""))
        self.it = it0
        st.status["iteration"] = it0

        # replay buffers on the GPU
        bps = GPUReplay.bytes_per_sample(CHUNK, MAX_TOKENS)
        cap = int(cfg["buffer_gb"] * 1e9 / bps)
        self.replay = GPUReplay(cap, dev, CHUNK, MAX_TOKENS)
        self.val = GPUReplay(min(4000, max(256, cap // 25)), dev, CHUNK, MAX_TOKENS)
        restored = 0
        rdir = self.run_dir / "replay"
        if self.resume and (rdir / "meta.json").exists():
            try:
                restored = self.replay.load(rdir)
                if (self.run_dir / "replay_val" / "meta.json").exists():
                    self.val.load(self.run_dir / "replay_val")
                st.log(f"restored the replay buffer: {restored:,} samples (no new warm-up needed)")
            except Exception as e:
                st.log(f"could not restore the replay buffer ({e}); collecting fresh data")
                restored = 0
            shutil.rmtree(rdir, ignore_errors=True)
            shutil.rmtree(self.run_dir / "replay_val", ignore_errors=True)
        self._load_real_data(cfg)
        st.log(f"GPU replay buffer: {cap:,} samples ({cap * bps / 1e9:.2f} GB) + validation {self.val.cap:,}")
        r = cfg.get("max_replay_ratio", 0)
        self.credit = min(r * self.replay.size, r * self.replay.cap) * 0.25 if r else 0.0

        self.chunk_scale = torch.as_tensor(CHUNK_SCALE, device=dev)
        self.aux_c = torch.as_tensor(AUX_CENTER, device=dev)
        self.aux_s = torch.as_tensor(AUX_SCALE, device=dev)
        self.images_to_tensor, self.q_to_tensor, self.save_policy = images_to_tensor, q_to_tensor, save_policy
        self.cmodel = model
        if cfg["compile"]:
            try:
                self.cmodel = torch.compile(model)
            except Exception as e:  # pragma: no cover
                st.log(f"torch.compile unavailable ({e}); running eagerly")
        self.pcfg_dict = pcfg.to_dict()
        self.params = [p for p in model.parameters()]
        self.ema_params = [p for p in ema.parameters()]

        # ---------------------------------------------------------------- collect
        self.start_workers()
        if it0 > 0 and self.policy_path.exists():
            self.ctl.version.value = self.version
        if cfg.get("continuous"):
            need = cfg["warmup_steps"] if not (self.resume and it0) else max(cfg["batch"] * 20, cfg["warmup_steps"] // 3)
        else:
            need = cfg["warmup_steps"] if not self.resume else min(cfg["warmup_steps"], max(cfg["batch"] * 20, cfg["warmup_steps"] // 2))
        need = min(need, int(0.95 * self.replay.cap))
        if self.replay.size < need:
            self.collect(need)
        if not self.policy_path.exists() or self.version < 0:
            self.publish("start")
        self.t_last_ckpt = time.time()
        if cfg.get("continuous"):
            self.run_rounds()
        else:
            self.run_fixed()

    # ------------------------------------------------------------------ weights
    def _init_weights(self, model, ema, pcfg) -> None:
        import torch
        cfg = self.cfg
        src = cfg.get("init_from") or ""
        if not src:
            return
        if src == "auto":
            # continue from the best compatible model trained so far: the deployed one or the best
            # round of an earlier "improve" run (same architecture and vocabulary)
            cands = [MODELS_DIR] + sorted((p.parent for p in (MODELS_DIR.parent / "runs").glob("*/best/so101_tinyvla.json")
                                           if p.parent.parent != self.run_dir), key=lambda d: d.stat().st_mtime)
            best = None
            for d in cands:
                f, mp = d / "so101_tinyvla_fp32.pt", d / "so101_tinyvla.json"
                if not f.exists() or not mp.exists():
                    continue
                try:
                    meta = json.loads(mp.read_text())
                    ck0 = torch.load(f, map_location="cpu", weights_only=False)
                except Exception:
                    continue
                if ck0.get("config") != pcfg.to_dict() or meta.get("vocab") != self.tok.vocab:
                    continue
                sc = meta.get("round_score")
                sc = float(sc) if sc is not None else round_score(meta.get("results"))
                if best is None or sc > best[0]:
                    best = (sc, d, ck0)
            if best is None:
                self.st.log("no compatible earlier model (architecture / vocabulary changed) - training from scratch")
                return
            model.load_state_dict(best[2]["state_dict"])
            ema.load_state_dict(best[2]["state_dict"])
            where = "models/" if best[1] == MODELS_DIR else f"{best[1].parent.name}/best"
            self.st.log(f"continuing from the best earlier model ({where}, round score {best[0]:.1%})")
            return
        p = Path(src)
        p = p if p.is_absolute() else ROOT / p
        ck0 = torch.load(p, map_location="cpu", weights_only=False)
        model.load_state_dict(ck0["state_dict"])
        ema.load_state_dict(ck0["state_dict"])
        self.st.log(f"initialised from {p.name} (fine-tuning)")

    def publish(self, stage: str):
        self.version += 1
        self.save_policy(self.policy_path, self.ema, extra=dict(iteration=self.it, stage=stage, version=self.version))
        self.ctl.version.value = self.version
        self.snapshots[self.version] = dict(iteration=self.it, val_loss=self.latest_val,
                                            state={k: v.detach().cpu().clone() for k, v in self.ema.state_dict().items()})
        best = self.best_version()
        for old in sorted(self.snapshots)[:-16]:
            if old != best:
                self.snapshots.pop(old, None)

    def save_checkpoint(self):
        import torch
        ckpt_path = self.run_dir / "checkpoint.pt"
        tmp = ckpt_path.with_suffix(".tmp")
        rs = dict(round=self.round, round_start_it=self.round_start_it, no_improve=self.no_improve,
                  finishing=self.finishing, rounds=self.st.status.get("rounds", []), best=self.st.status.get("best"))
        torch.save(dict(model=self.model.state_dict(), ema=self.ema.state_dict(), opt=self.opt.state_dict(),
                        iteration=self.it, version=self.version, cfg=self.cfg, evals=self.st.status["evals"][-200:],
                        round_state=rs), tmp)
        os.replace(tmp, ckpt_path)

    def pause(self, action: str):
        """Save everything so the run continues exactly here, keep a usable copy of the model, stop."""
        st = self.st
        st.log("saving and pausing: weights, optimiser and training state ...")
        st.status["message"] = "saving everything so training can continue later ..."
        st.write(force=True)
        try:
            if hasattr(self, "opt"):
                self.save_checkpoint()
            if getattr(self, "replay", None) is not None and self.replay.size > 0:
                t0 = time.time()
                nb = self.replay.save(self.run_dir / "replay")
                if self.val is not None and self.val.size:
                    self.val.save(self.run_dir / "replay_val")
                st.log(f"replay buffer saved ({self.replay.size:,} samples, {nb / 1e9:.1f} GB, {time.time() - t0:.0f}s)")
            if getattr(self, "ema", None) is not None and hasattr(self, "tok"):
                self.export_to(self.run_dir / "paused", self.ema,
                               self._meta(None, dict(stage="paused", paused_at=time.time())))
                st.log(f"the model as of iteration {self.it:,} is saved in {self.run_dir.name}/paused/ "
                       "(selectable in the test console)")
        except Exception as e:
            st.log(f"saving failed: {e}")
        self.stop_workers()
        st.status["iteration"] = self.it
        st.status["state"] = "paused"
        st.status["pause_reason"] = "user" if action == "pause" else "system"
        st.status["pauses"] = st.status.get("pauses", 0) + 1
        st.status["eta_s"] = None
        st.status["paused_at"] = time.time()
        st.log("paused - press Continue to resume from here" if action == "pause" else
               "stopped by the system - continues automatically when the app starts again")
        st.write(force=True)

    # ------------------------------------------------------------------ training
    def compute_loss(self, net, batch, augment):
        import torch
        cfg = self.cfg
        imgs = self.images_to_tensor({k: batch[k] for k in ("global", "left", "right")}, self.dev, augment=augment)
        qn = self.q_to_tensor(batch["q"], self.dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(imgs, qn, batch["tokens"])
        pred = out["chunk"].float()
        tgt = batch["chunk"] / self.chunk_scale
        l_act = (pred - tgt).abs().mean()
        # aux loss weighted towards the points that matter: the object / destination of an arm that is
        # manipulating, and the target of a reaching arm (an idle arm's points are trivial)
        modes = batch["modes"].long()                                   # (B, 2)
        manip = (modes >= 3).float().unsqueeze(-1)                      # pick / place / push
        reach = (modes == 0).float().unsqueeze(-1)
        w = torch.ones_like(batch["aux"])
        w[..., 0:3] += 2.0 * manip[..., 0:1] + 1.0 * reach[..., 0:1]
        w[..., 3:6] += 1.0 * manip[..., 0:1]
        l_el = torch.nn.functional.smooth_l1_loss(out["aux"].float(), (batch["aux"] - self.aux_c) / self.aux_s,
                                                  reduction="none")
        l_aux = (l_el * w).sum() / w.sum()
        l_mode = torch.nn.functional.cross_entropy(out["mode"].float().reshape(-1, N_MODES), modes.reshape(-1))
        first = ((pred[:, 0] - tgt[:, 0]) * self.chunk_scale[0]).abs().mean()  # rad, first action
        pa = out["aux"].float() * self.aux_s + self.aux_c
        err1 = (pa[..., :3] - batch["aux"][..., :3]).norm(dim=-1)        # (B, 2) metres
        err2 = (pa[..., 3:6] - batch["aux"][..., 3:6]).norm(dim=-1)
        aux_err = err1.mean()
        m = manip[..., 0]
        obj_err = (err1 * m).sum() / m.sum().clamp(min=1)                # object point, manipulating arms
        dest_err = (err2 * m).sum() / m.sum().clamp(min=1)               # destination, manipulating arms
        loss = l_act + cfg["aux_weight"] * l_aux + cfg["mode_weight"] * l_mode
        return loss, dict(l_act=l_act, l_aux=l_aux, l_mode=l_mode, first_rad=first, aux_m=aux_err, obj_m=obj_err,
                          dest_m=dest_err)

    def train_steps(self, n_iters: int, lr_fn, stage: str, progress_fn=None):
        """Run n_iters training iterations (stops early on finish). Raises Interrupt on pause."""
        import torch
        cfg, st = self.cfg, self.st
        bsz = cfg["batch"]
        model, ema, opt = self.model, self.ema, self.opt
        t_log, it_log = time.time(), self.it
        acc: dict = {}
        if not getattr(self, "_compiled_ok", False) and cfg["compile"]:
            st.log("compiling the model for the GPU (one-time, about a minute)...")
            st.write(force=True)
        end = self.it + n_iters
        while self.it < end:
            if self.it % 25 == 0:
                self.check_control()
                if self.finishing:
                    return
            self.drain(max_items=6)
            if cfg.get("max_replay_ratio"):
                # never reuse samples more than max_replay_ratio times on average: wait for fresh data
                t_w = time.time()
                k = 0
                while self.credit < bsz:
                    self.drain(max_items=8, timeout=0.25)
                    k += 1
                    if k % 8 == 0:
                        self.check_control()
                        self.check_workers()
                self.wait_s += time.time() - t_w
                self.credit -= bsz
            lr = lr_fn(self.it)
            for g in opt.param_groups:
                g["lr"] = lr
            batch = self.replay.sample(bsz)
            model.train()
            loss, parts = self.compute_loss(self.cmodel, batch, augment=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(self.params, cfg["grad_clip"])
            opt.step()
            with torch.no_grad():
                d = min(cfg["ema"], (1 + self.it) / (10 + self.it))
                torch._foreach_lerp_(self.ema_params, self.params, 1 - d)
            self.it += 1
            if not getattr(self, "_compiled_ok", False):
                self._compiled_ok = True
                st.log(f"first training step done ({time.time() - t_log:.0f}s incl. compilation)")
                t_log, it_log = time.time(), self.it
                continue
            for k_, v in parts.items():
                acc[k_] = acc.get(k_, 0.0) + v.detach()
            acc["loss"] = acc.get("loss", 0.0) + loss.detach()
            acc["gn"] = acc.get("gn", 0.0) + gn.detach()
            acc["n"] = acc.get("n", 0) + 1
            if self.it % cfg["publish_every"] == 0:
                self.publish(stage)
            if self.it % 50 == 0 and acc.get("n"):
                now = time.time()
                ips = (self.it - it_log) / max(1e-6, now - t_log)
                n = acc.pop("n")
                rec = {k_: float(v) / n for k_, v in acc.items()}
                acc = {}
                rec.update(iteration=self.it, lr=lr, it_per_s=ips, samples_per_s=ips * bsz, time=now, stage=stage,
                           buffer=self.replay.size, incoming=self.incoming_rate,
                           data_wait=min(1.0, self.wait_s / max(1e-6, now - t_log)),
                           beta=self.ctl.beta.value if stage in ("dagger", "rounds") else None,
                           round=self.round + 1 if cfg.get("continuous") else None)
                ds = self.data_status()
                rec["learner_success"] = ds["learner_success"]
                if self.it % 500 == 0 and self.val.size >= bsz:
                    ema.eval()
                    with torch.no_grad():
                        vl = [self.compute_loss(ema, self.val.sample(bsz), augment=False) for _ in range(3)]
                    rec["val_loss"] = float(sum(float(v[0]) for v in vl) / 3)
                    rec["val_first_rad"] = float(sum(float(v[1]["first_rad"]) for v in vl) / 3)
                    rec["val_aux_m"] = float(sum(float(v[1]["aux_m"]) for v in vl) / 3)
                    rec["val_obj_m"] = float(sum(float(v[1]["obj_m"]) for v in vl) / 3)
                    self.latest_val = rec["val_loss"]
                st.metric(rec)
                st.status["latest"] = rec
                st.status["iteration"] = self.it
                st.status["data"] = ds
                if progress_fn:
                    progress_fn(ips)
                st.write()
                t_log, it_log = now, self.it
                self.wait_s = 0.0
                if self.it % 1000 == 0:
                    st.log(f"it {self.it:,} loss {rec['loss']:.4f} act-err {rec['first_rad'] * 1000:.1f} mrad "
                           f"target-err {rec['aux_m'] * 100:.1f} cm (object {rec.get('obj_m', 0) * 100:.1f} cm, "
                           f"destination {rec.get('dest_m', 0) * 100:.1f} cm)  {ips:.1f} it/s  buffer {self.replay.size:,}")
                    self.check_workers()
            if time.time() - self.t_last_ckpt > cfg["checkpoint_every_s"]:
                self.save_checkpoint()
                self.t_last_ckpt = time.time()

    # ------------------------------------------------------------------ fixed presets
    def run_fixed(self):
        from .workers import MODE_DAGGER, MODE_PAUSE
        cfg, st = self.cfg, self.st
        total = cfg["total_iters"]

        def lr_at(i):
            if i < cfg["warmup_iters"]:
                return cfg["lr"] * (i + 1) / cfg["warmup_iters"]
            p = (i - cfg["warmup_iters"]) / max(1, total - cfg["warmup_iters"])
            return cfg["min_lr"] + 0.5 * (cfg["lr"] - cfg["min_lr"]) * (1 + math.cos(math.pi * min(1.0, p)))

        for stage, lo, hi in (("train_bc", 0, cfg["bc_iters"]), ("dagger", cfg["bc_iters"], total)):
            if self.it >= hi or self.finishing or hi <= lo:
                continue
            st.set_stage(stage, (self.it - lo) / max(1, hi - lo))
            if stage == "dagger":
                self.publish(stage)
                self.ctl.mode.value = MODE_DAGGER
                st.log("DAgger: workers now roll out the learner and the expert labels its mistakes")

            def prog(ips, lo=lo, hi=hi, stage=stage):
                if stage == "dagger":
                    p = (self.it - cfg["bc_iters"]) / max(1, cfg["dagger_iters"])
                    self.ctl.beta.value = cfg["beta_start"] + (cfg["beta_end"] - cfg["beta_start"]) * p
                st.stage_progress((self.it - lo) / max(1, hi - lo))
                st.status["eta_s"] = (total - self.it) / max(ips, 1e-3) + 150
            self.train_steps(hi - self.it, lr_at, stage, prog)
        self.save_checkpoint()
        self.publish("final")
        final_v = self.version
        st.log("training finished; scoring the final weights on the fixed evaluation scenes")

        # ---------------------------------------------------------------- checkpoint selection
        st.set_stage("final_eval")
        st.status["message"] = "scoring the final weights before choosing the checkpoint to export"
        self.ctl.mode.value = MODE_PAUSE  # data workers idle; the evaluator runs at full speed
        t0 = time.time()
        while final_v not in self.scores and time.time() - t0 < 900:
            self.check_control()
            self.drain(max_items=8, timeout=0.5)
            st.write()
            self.check_workers()
        best_v = self.best_version()
        chosen = best_v if best_v is not None else final_v
        info = self.scores.get(chosen, {})
        if chosen != final_v:
            self.ema.load_state_dict(self.snapshots[chosen]["state"])
            st.log(f"selected checkpoint from iteration {info.get('iteration')} (fixed-scene success "
                   f"{info.get('score', 0):.0%}) over the final weights "
                   f"({self.scores.get(final_v, {}).get('score', float('nan')):.0%})")
        else:
            st.log(f"keeping the final weights (fixed-scene success {info.get('score', float('nan')):.0%})")
        st.status["selected"] = dict(version=chosen, final_version=final_v, **info)
        self.publish("selected")
        self.final_and_export()

    # ------------------------------------------------------------------ "improve": rounds until better
    def run_rounds(self):
        from .workers import MODE_DAGGER, MODE_EXPERT
        cfg, st = self.cfg, self.st
        R = int(cfg["round_iters"])
        target, patience, max_h = float(cfg["target"]), int(cfg["patience"]), float(cfg["max_hours"])
        st.set_stage("rounds", 0.0)
        st.log(f"training until better: rounds of {R:,} iterations, target score {target:.0%}, "
               f"stop after {patience} rounds without improvement or {max_h:g} h")

        def lr_round(i):
            """Warm-up once, then a cosine cycle per round whose peak decays from round to round."""
            if i < cfg["warmup_iters"]:
                return cfg["lr"] * (i + 1) / cfg["warmup_iters"]
            k = self.round
            peak = max(cfg["lr_floor"], cfg["lr"] * cfg["lr_round_decay"] ** k)
            p = (i - self.round_start_it) / max(1, R)
            return cfg["min_lr"] + 0.5 * (peak - cfg["min_lr"]) * (1 + math.cos(math.pi * min(1.0, p)))

        while not self.finishing:
            k = self.round
            if k < int(cfg.get("bc_rounds", 1)):
                self.ctl.mode.value = MODE_EXPERT
                self.ctl.beta.value = 1.0
            else:
                self.ctl.mode.value = MODE_DAGGER
                self.ctl.beta.value = max(cfg["beta_end"], cfg["beta_start"] * 0.75 ** (k - int(cfg.get("bc_rounds", 1))))
            st.status["round"] = dict(index=k + 1, start_it=self.round_start_it, iters=R,
                                      mode="expert demos" if self.ctl.mode.value == MODE_EXPERT else
                                      f"DAgger (teacher drives {self.ctl.beta.value:.0%})")
            st.log(f"round {k + 1}: {st.status['round']['mode']}")

            def prog(ips):
                done = (self.it - self.round_start_it) / R
                best = (st.status.get("best") or {}).get("score", 0.0) or 0.0
                hours = st.status.get("active_seconds", 0.0) / 3600
                st.stage_progress(min(0.99, max(best / target, hours / max_h)))
                st.status["round"]["progress"] = round(min(1.0, done), 3)
                st.status["eta_s"] = (self.round_start_it + R - self.it) / max(ips, 1e-3)
            self.train_steps(self.round_start_it + R - self.it, lr_round, "rounds", prog)
            if self.finishing:
                break
            # ---- score this round's weights
            self.publish(f"round{k + 1}")
            self.save_checkpoint()
            st.log(f"round {k + 1} done at iteration {self.it:,}: scoring it on fixed scenes")
            res = self.run_eval(dict(cfg["round_eval"]), tag=f"round{k + 1}", stage_progress=False)
            summ = self.summarise(res)
            score = round_score(summ)
            rec = dict(round=k + 1, iteration=self.it, score=score, time=time.time(),
                       hours=round(st.status.get("active_seconds", 0.0) / 3600, 2),
                       seen=summ["suites"].get("seen", {}).get("success"),
                       new_looks=summ["suites"].get("new_looks", {}).get("success"),
                       goal=summ["by_control"].get("goal", {}).get("seen", {}).get("success"),
                       chunk=summ["by_control"].get("chunk", {}).get("seen", {}).get("success"),
                       best_control=summ.get("best_control"),
                       groups={g: round(v["success"], 3) for g, v in summ["groups"].get(summ.get("best_control") or "goal", {}).items()})
            with open(self.run_dir / "rounds.jsonl", "a") as f:
                f.write(json.dumps(rec, default=float) + "\n")
            st.status["rounds"] = (st.status.get("rounds") or []) + [rec]
            best = st.status.get("best") or {}
            improved = score > (best.get("score") if best.get("score") is not None else -1.0) + 1e-9
            st.log(f"round {k + 1}: score {score:.1%} (seen {rec['seen']:.0%}, new looks "
                   f"{(rec['new_looks'] or 0):.0%}; goal {rec['goal'] or 0:.0%} / end-to-end {rec['chunk'] or 0:.0%})"
                   + (" - new best" if improved else f" - best is still round {best.get('round')} ({best.get('score', 0):.1%})"))
            if improved:
                self.no_improve = 0
                st.status["best"] = dict(round=k + 1, iteration=self.it, score=score, seen=rec["seen"],
                                         new_looks=rec["new_looks"], control=rec["best_control"])
                meta = self._meta(summ, dict(stage=f"round{k + 1}", round_score=score, round=k + 1))
                self.export_to(self.run_dir / "best", self.ema, meta)
                (self.run_dir / "best" / "round.json").write_text(json.dumps(rec, default=float))
                self.promote(self.ema, meta, score, "round")
            else:
                self.no_improve += 1
            self.round += 1
            self.round_start_it = self.it
            self.save_checkpoint()
            hours = st.status.get("active_seconds", 0.0) / 3600
            if score >= target:
                st.log(f"target reached ({score:.1%} >= {target:.0%})")
                break
            if self.no_improve >= patience:
                st.log(f"no improvement for {patience} rounds - finishing")
                break
            if hours >= max_h:
                st.log(f"time limit reached ({hours:.1f} h)")
                break
            if self.round >= int(cfg.get("max_rounds", 1000)):
                break
        self.finishing = True
        self.save_checkpoint()
        # ---- final evaluation of the best round
        best_dir = self.run_dir / "best" / "so101_tinyvla_fp32.pt"
        if best_dir.exists():
            import torch
            sd = torch.load(best_dir, map_location="cpu", weights_only=False)["state_dict"]
            self.ema.load_state_dict(sd)
            b = st.status.get("best") or {}
            st.log(f"final evaluation of the best weights (round {b.get('round')}, score {b.get('score', 0):.1%})")
        else:
            st.log("final evaluation of the current weights (no round finished yet)")
        self.publish("selected")
        self.final_and_export()

    # ------------------------------------------------------------------ final evaluation + export
    def final_and_export(self):
        cfg, st = self.cfg, self.st
        st.set_stage("final_eval")
        sizes = cfg["final_eval"]
        st.log(f"final evaluation: {2 * sum(sizes.values())} episodes ({sizes})")
        res = self.run_eval(sizes, tag="final")
        final = self.summarise(res)
        final["trained_on_all"] = bool(cfg.get("all_data"))
        final["init_from"] = cfg.get("init_from") or None
        st.status["final"] = final
        (self.run_dir / "results.json").write_text(json.dumps(final, indent=2))
        for c, suites in final["by_control"].items():
            st.log(f"final results ({c} read-out): " + ", ".join(f"{s}: {v['success']:.1%}" for s, v in suites.items()))

        st.set_stage("export")
        MODELS_DIR.mkdir(exist_ok=True)
        extra = dict(stage="final", selected_checkpoint=st.status.get("selected") or st.status.get("best"))
        if cfg.get("continuous") and st.status.get("best"):
            extra["round_score"] = st.status["best"].get("score")
        meta = self._meta(final, extra)
        size16 = self.export_to(self.run_dir, self.ema, meta)
        size32 = (self.run_dir / "so101_tinyvla_fp32.pt").stat().st_size
        new_score = deploy_score(final)
        caps, old_score, _ = self.deployed()
        st.log(f"deployment score {new_score:.3f} vs current models/ {old_score:.3f}")
        if cfg.get("continuous"):
            # rounds already promoted on their round score; refresh the deployed copy's full results
            # if models/ holds this very model
            try:
                dm = json.loads((MODELS_DIR / "so101_tinyvla.json").read_text())
            except Exception:
                dm = {}
            if dm.get("run_id") == self.run_dir.name:
                self.export_to(MODELS_DIR, self.ema, meta)
                promoted = True
                st.log("updated models/ with the final evaluation of this run's best model")
            else:
                promoted = self.promote(self.ema, meta, new_score, "deploy")
        else:
            promoted = self.promote(self.ema, meta, new_score, "deploy")
        if not promoted:
            st.log(f"kept the existing models/so101_tinyvla.safetensors; this run's model is in {self.run_dir.name}/")
        st.status["export"] = dict(path=str((MODELS_DIR if promoted else self.run_dir) / "so101_tinyvla.safetensors"),
                                   size_fp16_bytes=size16, size_fp32_bytes=size32, params=self.n_params, promoted=promoted)
        self.stop_workers()
        st.set_stage("export", 1.0)
        for s in st.status["stages"]:
            s["status"], s["progress"] = "done", 1.0
        st.status["progress"] = 1.0
        st.status["state"] = "done"
        st.status["stage"] = "done"
        st.status["eta_s"] = 0
        st.status["finished"] = time.time()
        st.log("pipeline complete")
        st.write(force=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--preset", default="standard")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    args = ap.parse_args(argv)
    run_dir = Path(args.run_dir)
    cfg_path = run_dir / "config.json"
    if args.resume and cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        overrides = dict(kv.split("=", 1) for kv in args.set)
        for k, v in overrides.items():  # e.g. a new target / time limit when continuing
            if k in cfg and not isinstance(cfg[k], dict):
                cfg[k] = type(cfg[k])(v)
        cfg_path.write_text(json.dumps(cfg, indent=2))
    else:
        overrides = dict(kv.split("=", 1) for kv in args.set)
        cfg = make_config(args.preset, **overrides)
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(json.dumps(cfg, indent=2))
    pipe = Pipeline(run_dir, cfg, args.resume)

    def on_signal(signum, frame):
        pipe.stop_requested = True
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    try:
        pipe.run()
    except Exception:
        tb = traceback.format_exc()
        pipe.st.log("FAILED:\n" + tb)
        pipe.st.status["state"] = "failed"
        pipe.st.status["error"] = tb[-3000:]
        pipe.st.write(force=True)
        pipe.stop_workers()
        sys.exit(1)


if __name__ == "__main__":
    main()
