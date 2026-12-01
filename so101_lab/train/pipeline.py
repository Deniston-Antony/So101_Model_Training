"""Autonomous training pipeline for TinyVLA.

    setup -> collect (expert demos) -> train_bc -> dagger -> final_eval -> export -> done

Run:  python -m so101_lab.train.pipeline --run-dir runs/<id> --preset standard [--resume]

Everything the web UI shows comes from files in the run directory:
  status.json   current state (atomic rewrite ~2x per second)
  metrics.jsonl training curves          evals.jsonl   periodic evaluation results
  log.txt       human-readable log       live/         latest evaluation frames
  checkpoint.pt resumable state          policy_latest.pt  weights handed to workers
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import queue
import signal
import sys
import time
import traceback
from collections import deque
from pathlib import Path

import numpy as np

from ..config import GPU_BUDGET_GB, MODELS_DIR, make_config
from ..viz import atomic_write
N_AUX = 8   # per-arm auxiliary targets (see sim/expert.py)
N_MODES = 6  # reach, home, hold, pick, place, push
CAPABILITIES = "reach+pick+place+stack+push+handover"

STAGES = [
    ("setup", "Environment & model setup"),
    ("collect", "Expert demonstrations"),
    ("train_bc", "Behaviour cloning"),
    ("dagger", "DAgger self-correction"),
    ("final_eval", "Final evaluation"),
    ("export", "Export small model"),
]
STAGE_WEIGHT = {"setup": 0.02, "collect": 0.06, "train_bc": 0.40, "dagger": 0.42, "final_eval": 0.09, "export": 0.01}


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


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
        self.status = dict(
            run_id=self.dir.name, preset=cfg["preset"], config=cfg, state="starting", stage="setup",
            stages=[dict(key=k, label=l, status="pending", progress=0.0) for k, l in STAGES],
            progress=0.0, eta_s=None, started=old.get("started", time.time()), pid=os.getpid(),
            iteration=0, total_iters=cfg["total_iters"], latest={}, eval=None, evals=[], data={},
            model={}, final=None, export=None, message="", resumed=resume,
            active_seconds=old.get("active_seconds", 0.0),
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
    """FIFO replay buffer that lives on the GPU (images as uint8)."""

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


# ============================================================================ pipeline
class Pipeline:
    def __init__(self, run_dir: Path, cfg: dict, resume: bool):
        self.run_dir = run_dir
        self.cfg = cfg
        self.resume = resume
        self.st = RunState(run_dir, cfg, resume)
        self.stop_requested = False
        self.procs: dict = {}
        self.restarts = 0
        self.policy_path = run_dir / "policy_latest.pt"
        self.version = -1
        self.ep_stats = deque(maxlen=400)
        self.rate_t0 = time.time()
        self.rate_n = 0
        self.incoming_rate = 0.0
        self.total_steps_in = 0
        self.total_episodes = 0
        self.final_results: list = []
        self.it = 0
        self.last_eval = None
        self.credit = 0.0            # replay-ratio token bucket (samples the trainer may still draw)
        self.wait_s = 0.0            # time spent waiting for fresh data
        self.snapshots: dict = {}    # version -> EMA weights (CPU) awaiting evaluation
        self.scores: dict = {}       # version -> dict(score, iteration, ...)
        self.latest_val = None
        self.pcfg_dict = None

    # ------------------------------------------------------------------ workers
    def start_workers(self):
        from .workers import Control, data_worker, evaluator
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
                                   bool(self.cfg.get("all_data", False)), float(self.cfg.get("randomize", 0.8))),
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
                    suite = {"seen": 32}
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
        while time.time() - t0 < 5:
            try:
                self.out_q.get(timeout=0.1)  # unblock workers waiting on a full queue
            except Exception:
                pass
            if all(not p.is_alive() for p in self.procs.values()):
                break
        for p in self.procs.values():
            if p.is_alive():
                p.terminate()
            p.join(timeout=2)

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
                if self.val is not None and meta.get("kind") in ("kinematic", "demo") and self.val.size < self.val.cap and np.random.rand() < 0.04:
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
                self.st.eval_record(rec)
                g, c = rec.get("success_seen_goal"), rec.get("success_seen_chunk")
                self.st.log(f"eval @it {rec.get('iteration')}: success on {rec.get('episodes')} fixed episodes - "
                            f"goal read-out {g:.0%}, end-to-end read-out {c:.0%}" if g is not None else f"eval: {rec}")
                v = rec.get("version")
                if g is not None and v is not None:
                    snap = self.snapshots.get(v, {})
                    self.scores[v] = dict(score=(g + c) / 2, goal=g, chunk=c, iteration=rec.get("iteration"),
                                          val_loss=snap.get("val_loss"))
                    best = self.best_version()
                    if best == v:
                        self.st.status["best"] = dict(version=v, **self.scores[v])
            elif kind == "eval_result":
                self.final_results.append(msg[2])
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
        exp = [m for m in self.ep_stats if m.get("kind") == "expert"]
        kin = [m for m in self.ep_stats if m.get("kind") == "kinematic"]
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
                    workers=sum(p.is_alive() for p in self.procs.values()), restarts=self.restarts,
                    buffer_gb=round(self.replay.cap * GPUReplay.bytes_per_sample() / 1e9, 2))

    # ------------------------------------------------------------------ main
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

    def run(self):
        import torch
        cfg = self.cfg
        st = self.st
        st.status["state"] = "running"
        st.set_stage("setup")
        st.log(f"run {self.run_dir.name}: preset={cfg['preset']} resume={self.resume}")
        torch.set_num_threads(1)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        dev = torch.device("cuda")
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
        from .workers import MODE_DAGGER, MODE_EVAL, MODE_EXPERT, MODE_PAUSE

        tok = Tokenizer()
        (self.run_dir / "vocab.json").write_text(json.dumps(tok.vocab))
        pcfg = PolicyConfig(vocab_size=len(tok), max_tokens=MAX_TOKENS, chunk=CHUNK)
        model = TinyVLA(pcfg).to(dev)
        ema = copy.deepcopy(model).eval()
        for p in ema.parameters():
            p.requires_grad_(False)
        n_params = count_params(model)
        st.status["model"] = dict(params=n_params, size_fp32_mb=round(n_params * 4 / 1e6, 2),
                                  size_fp16_mb=round(n_params * 2 / 1e6, 2), config=pcfg.to_dict(), vocab=len(tok))
        st.log(f"TinyVLA: {n_params:,} parameters ({n_params * 4 / 1e6:.2f} MB fp32, {n_params * 2 / 1e6:.2f} MB fp16)")
        decay, no_decay = [], []
        for n_, p in model.named_parameters():
            (no_decay if p.dim() < 2 or "emb" in n_ or "pos" in n_ or "arm_q" in n_ else decay).append(p)
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]},
                                 {"params": no_decay, "weight_decay": 0.0}], lr=cfg["lr"], betas=(0.9, 0.98),
                                fused=True)
        if cfg.get("init_from"):
            from ..config import ROOT
            src = Path(cfg["init_from"])
            src = src if src.is_absolute() else ROOT / src
            ck0 = torch.load(src, map_location="cpu", weights_only=False)
            model.load_state_dict(ck0["state_dict"])
            ema.load_state_dict(ck0["state_dict"])
            st.log(f"initialised from {src.name} (fine-tuning)")
        if cfg.get("all_data"):
            st.log("training on ALL phrasings and objects (held-out sets included) for deployment")
        it0 = 0
        ckpt_path = self.run_dir / "checkpoint.pt"
        if self.resume and ckpt_path.exists():
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"])
            ema.load_state_dict(ck["ema"])
            opt.load_state_dict(ck["opt"])
            it0 = ck["iteration"]
            self.version = ck.get("version", 0)
            st.status["evals"] = ck.get("evals", [])
            st.log(f"resumed from checkpoint at iteration {it0}")
        self.it = it0
        st.status["iteration"] = it0

        # replay buffers on the GPU
        bps = GPUReplay.bytes_per_sample(CHUNK, MAX_TOKENS)
        cap = int(cfg["buffer_gb"] * 1e9 / bps)
        self.replay = GPUReplay(cap, dev, CHUNK, MAX_TOKENS)
        self.val = GPUReplay(min(4000, max(256, cap // 25)), dev, CHUNK, MAX_TOKENS)
        self._load_real_data(cfg)
        st.log(f"GPU replay buffer: {cap:,} samples ({cap * bps / 1e9:.2f} GB) + validation {self.val.cap:,}")

        chunk_scale = torch.as_tensor(CHUNK_SCALE, device=dev)
        aux_c = torch.as_tensor(AUX_CENTER, device=dev)
        aux_s = torch.as_tensor(AUX_SCALE, device=dev)
        cmodel = model
        if cfg["compile"]:
            try:
                cmodel = torch.compile(model)
            except Exception as e:  # pragma: no cover
                st.log(f"torch.compile unavailable ({e}); running eagerly")

        self.pcfg_dict = pcfg.to_dict()

        def publish(stage):
            self.version += 1
            save_policy(self.policy_path, ema, extra=dict(iteration=self.it, stage=stage, version=self.version))
            self.ctl.version.value = self.version
            self.snapshots[self.version] = dict(iteration=self.it, val_loss=self.latest_val,
                                                state={k: v.detach().cpu().clone() for k, v in ema.state_dict().items()})
            # keep the newest few (awaiting evaluation) plus the best evaluated one
            best = self.best_version()
            for old in sorted(self.snapshots)[:-16]:
                if old != best:
                    self.snapshots.pop(old, None)

        def save_checkpoint():
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), iteration=self.it,
                            version=self.version, cfg=cfg, evals=st.status["evals"][-200:]), tmp)
            os.replace(tmp, ckpt_path)

        # ---------------------------------------------------------------- collect
        self.start_workers()
        in_dagger_already = it0 >= cfg["bc_iters"]
        if in_dagger_already and self.policy_path.exists():
            self.ctl.version.value = self.version
        st.set_stage("collect")
        need = cfg["warmup_steps"] if not self.resume else min(cfg["warmup_steps"], max(cfg["batch"] * 20, cfg["warmup_steps"] // 2))
        t0 = time.time()
        while self.replay.size < need:
            if self.stop_requested:
                return self.finish_stopped(save_checkpoint)
            self.drain(max_items=16, timeout=0.5)
            st.stage_progress(self.replay.size / need)
            st.status["data"] = self.data_status()
            el = time.time() - t0
            st.status["eta_s"] = None if self.replay.size == 0 else el / max(self.replay.size, 1) * (need - self.replay.size)
            st.write()
            if time.time() - t0 > 5:
                self.check_workers()
        st.log(f"collected {self.replay.size:,} expert steps from {self.total_episodes} demonstrations in {time.time() - t0:.0f}s")

        # ---------------------------------------------------------------- train
        total = cfg["total_iters"]
        bsz = cfg["batch"]
        stage = "train_bc" if it0 < cfg["bc_iters"] else "dagger"
        if stage == "dagger":
            self.ctl.mode.value = MODE_DAGGER
        st.set_stage(stage, 0.0)
        params = [p for p in model.parameters()]
        ema_params = [p for p in ema.parameters()]

        def lr_at(i):
            if i < cfg["warmup_iters"]:
                return cfg["lr"] * (i + 1) / cfg["warmup_iters"]
            p = (i - cfg["warmup_iters"]) / max(1, total - cfg["warmup_iters"])
            return cfg["min_lr"] + 0.5 * (cfg["lr"] - cfg["min_lr"]) * (1 + math.cos(math.pi * min(1.0, p)))

        def compute_loss(net, batch, augment):
            imgs = images_to_tensor({k: batch[k] for k in ("global", "left", "right")}, dev, augment=augment)
            qn = q_to_tensor(batch["q"], dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(imgs, qn, batch["tokens"])
            pred = out["chunk"].float()
            tgt = batch["chunk"] / chunk_scale
            l_act = (pred - tgt).abs().mean()
            l_aux = torch.nn.functional.smooth_l1_loss(out["aux"].float(), (batch["aux"] - aux_c) / aux_s)
            l_mode = torch.nn.functional.cross_entropy(out["mode"].float().reshape(-1, N_MODES), batch["modes"].reshape(-1))
            first = ((pred[:, 0] - tgt[:, 0]) * chunk_scale[0]).abs().mean()  # rad, first action
            aux_err = ((out["aux"].float() * aux_s + aux_c) - batch["aux"])[..., :3].norm(dim=-1).mean()  # metres
            loss = l_act + cfg["aux_weight"] * l_aux + cfg["mode_weight"] * l_mode
            return loss, dict(l_act=l_act, l_aux=l_aux, l_mode=l_mode, first_rad=first, aux_m=aux_err)

        if not self.policy_path.exists() or self.version < 0:
            publish(stage)
        t_last_ckpt = time.time()
        t_log = time.time()
        it_log = it0
        acc = {}
        compiled_ok = False
        if not compiled_ok and cfg["compile"]:
            st.log("compiling the model for the GPU (one-time, about a minute)...")
            st.status["message"] = "compiling the model for the GPU (one-time, about a minute)"
            st.write(force=True)
        for it in range(it0, total):
            self.it = it
            if self.stop_requested:
                return self.finish_stopped(save_checkpoint)
            new_stage = "train_bc" if it < cfg["bc_iters"] else "dagger"
            if new_stage != stage:
                stage = new_stage
                st.set_stage(stage, 0.0)
                publish(stage)
                self.ctl.mode.value = MODE_DAGGER
                st.log("switching to DAgger: workers now roll out the learner and the expert labels its mistakes")
            if stage == "dagger":
                p = (it - cfg["bc_iters"]) / max(1, cfg["dagger_iters"])
                self.ctl.beta.value = cfg["beta_start"] + (cfg["beta_end"] - cfg["beta_start"]) * p
            self.drain(max_items=6)
            if cfg.get("max_replay_ratio"):
                # never reuse samples more than max_replay_ratio times on average: wait for fresh data
                t_w = time.time()
                while self.credit < bsz and not self.stop_requested:
                    self.drain(max_items=8, timeout=0.25)
                self.wait_s += time.time() - t_w
                self.credit -= bsz
            lr = lr_at(it)
            for g in opt.param_groups:
                g["lr"] = lr
            batch = self.replay.sample(bsz)
            model.train()
            loss, parts = compute_loss(cmodel, batch, augment=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
            opt.step()
            with torch.no_grad():
                d = min(cfg["ema"], (1 + it) / (10 + it))
                torch._foreach_lerp_(ema_params, params, 1 - d)
            if not compiled_ok:
                compiled_ok = True
                st.log(f"first training step done ({time.time() - t_log:.0f}s incl. compilation)")
                t_log = time.time()
                it_log = it + 1
                continue
            for k, v in parts.items():
                acc[k] = acc.get(k, 0.0) + v.detach()
            acc["loss"] = acc.get("loss", 0.0) + loss.detach()
            acc["gn"] = acc.get("gn", 0.0) + gn.detach()
            acc["n"] = acc.get("n", 0) + 1
            if (it + 1) % cfg["publish_every"] == 0:
                publish(stage)
            if (it + 1) % 50 == 0:
                now = time.time()
                ips = (it + 1 - it_log) / max(1e-6, now - t_log)
                n = acc.pop("n")
                rec = {k: float(v) / n for k, v in acc.items()}
                acc = {}
                rec.update(iteration=it + 1, lr=lr, it_per_s=ips, samples_per_s=ips * bsz, time=now, stage=stage,
                           buffer=self.replay.size, incoming=self.incoming_rate,
                           data_wait=min(1.0, self.wait_s / max(1e-6, now - t_log)),
                           beta=self.ctl.beta.value if stage == "dagger" else None)
                ds = self.data_status()
                rec["learner_success"] = ds["learner_success"]
                if (it + 1) % 500 == 0 and self.val.size >= bsz:
                    ema.eval()
                    with torch.no_grad():
                        vl = [compute_loss(ema, self.val.sample(bsz), augment=False) for _ in range(3)]
                    rec["val_loss"] = float(sum(float(v[0]) for v in vl) / 3)
                    rec["val_first_rad"] = float(sum(float(v[1]["first_rad"]) for v in vl) / 3)
                    rec["val_aux_m"] = float(sum(float(v[1]["aux_m"]) for v in vl) / 3)
                    self.latest_val = rec["val_loss"]
                st.metric(rec)
                st.status["latest"] = rec
                st.status["iteration"] = it + 1
                st.status["data"] = ds
                lo = cfg["bc_iters"] if stage == "dagger" else 0
                hi = total if stage == "dagger" else cfg["bc_iters"]
                st.stage_progress((it + 1 - lo) / max(1, hi - lo))
                remaining = (total - it - 1) / max(ips, 1e-3)
                st.status["eta_s"] = remaining + 150
                st.write()
                t_log, it_log = now, it + 1
                self.wait_s = 0.0
                if (it + 1) % 1000 == 0:
                    st.log(f"it {it + 1}/{total} loss {rec['loss']:.4f} act-err {rec['first_rad'] * 1000:.1f} mrad "
                           f"target-err {rec['aux_m'] * 100:.1f} cm  {ips:.1f} it/s  buffer {self.replay.size:,}")
                    self.check_workers()
            if time.time() - t_last_ckpt > cfg["checkpoint_every_s"]:
                save_checkpoint()
                t_last_ckpt = time.time()
        self.it = total
        st.status["iteration"] = total
        save_checkpoint()
        publish("final")
        final_v = self.version
        st.log("training finished; scoring the final weights on the fixed evaluation scenes")

        # ---------------------------------------------------------------- checkpoint selection
        st.set_stage("final_eval")
        st.status["message"] = "scoring the final weights before choosing the checkpoint to export"
        self.ctl.mode.value = MODE_PAUSE  # data workers idle; the evaluator runs at full speed
        t0 = time.time()
        while final_v not in self.scores and time.time() - t0 < 900:
            if self.stop_requested:
                return self.finish_stopped(save_checkpoint)
            self.drain(max_items=8, timeout=0.5)
            st.write()
            self.check_workers()
        best_v = self.best_version()
        chosen = best_v if best_v is not None else final_v
        info = self.scores.get(chosen, {})
        if chosen != final_v:
            ema.load_state_dict(self.snapshots[chosen]["state"])
            st.log(f"selected checkpoint from iteration {info.get('iteration')} (fixed-scene success "
                   f"{info.get('score', 0):.0%}) over the final weights "
                   f"({self.scores.get(final_v, {}).get('score', float('nan')):.0%})")
        else:
            st.log(f"keeping the final weights (fixed-scene success {info.get('score', float('nan')):.0%})")
        st.status["selected"] = dict(version=chosen, final_version=final_v, **info)
        publish("selected")
        # ---------------------------------------------------------------- final evaluation
        self.ctl.mode.value = MODE_EVAL
        sizes = cfg["final_eval"]
        # both read-outs of the same network on exactly the same episodes
        jobs = [(s, i, c) for s, n in sizes.items() for i in range(n) for c in ("goal", "chunk")]
        for j in jobs:
            self.job_q.put(j)
        n_jobs = len(jobs)
        st.log(f"final evaluation: {n_jobs} episodes ({sizes})")
        t0 = time.time()
        while len(self.final_results) < n_jobs:
            if self.stop_requested:
                return self.finish_stopped(save_checkpoint)
            self.drain(max_items=32, timeout=0.5)
            st.stage_progress(len(self.final_results) / n_jobs)
            done = len(self.final_results)
            st.status["eta_s"] = (time.time() - t0) / max(done, 1) * (n_jobs - done) + 10 if done else None
            st.status["final"] = self.summarise(partial=True)
            st.write()
            self.check_workers()
        final = self.summarise(partial=False)
        final["trained_on_all"] = bool(cfg.get("all_data"))
        final["init_from"] = cfg.get("init_from") or None
        st.status["final"] = final
        (self.run_dir / "results.json").write_text(json.dumps(final, indent=2))
        for c, suites in final["by_control"].items():
            st.log(f"final results ({c} read-out): " + ", ".join(f"{s}: {v['success']:.1%}" for s, v in suites.items()))

        # ---------------------------------------------------------------- export
        st.set_stage("export")
        from ..model.runner import export_safetensors
        MODELS_DIR.mkdir(exist_ok=True)
        meta = dict(name="SO101-TinyVLA", capabilities=CAPABILITIES, run_id=self.run_dir.name, preset=cfg["preset"], vocab=tok.vocab,
                    params=n_params, iterations=total, results=final, created=time.time(),
                    selected_checkpoint=st.status.get("selected"),
                    inputs=dict(global_camera="3x96x128 RGB", wrist_cameras="2 x 3x64x64 RGB",
                                joints="12 (6 per arm)", text=f"up to {MAX_TOKENS} words"),
                    outputs="10-step chunk of 12 joint targets (1 s @ 10 Hz)")
        size16 = export_safetensors(ema, self.run_dir / "so101_tinyvla.safetensors", meta)
        save_policy(self.run_dir / "so101_tinyvla_fp32.pt", ema, extra=dict(iteration=total, stage="final"))
        size32 = (self.run_dir / "so101_tinyvla_fp32.pt").stat().st_size
        # models/ always holds the best model trained so far (a short test run never replaces a better one).
        # Deployment score: 0.6 x seen + 0.2 x each extra suite (best read-out).
        def deploy_score(res):
            su = (res or {}).get("suites") or {}
            seen = su.get("seen", {}).get("success")
            if seen is None:
                return -1.0
            return 0.5 * seen + 0.15 * su.get("unseen_phrasing", {}).get("success", seen) + \
                0.15 * su.get("unseen_objects", {}).get("success", seen) + \
                0.2 * su.get("new_looks", {}).get("success", seen)
        new_score = deploy_score(final)
        old_meta = MODELS_DIR / "so101_tinyvla.json"
        old_score = -1.0
        if old_meta.exists():
            try:
                old_score = deploy_score(json.loads(old_meta.read_text()).get("results"))
            except Exception:
                old_score = -1.0
        old_caps = ""
        if old_meta.exists():
            try:
                old_caps = json.loads(old_meta.read_text()).get("capabilities", "")
            except Exception:
                pass
        # a model with more skills replaces a reach-only one, but only if it is genuinely trained
        upgraded = old_caps != CAPABILITIES and cfg["preset"] != "smoke" and new_score >= 0.5
        promoted = upgraded or (new_score >= old_score and old_caps == CAPABILITIES)
        if upgraded and old_meta.exists():
            arch = MODELS_DIR / "archive" / (old_caps or "reach_only")
            arch.mkdir(parents=True, exist_ok=True)
            for f in MODELS_DIR.glob("so101_tinyvla*"):
                if f.is_file():
                    f.replace(arch / f.name)
            st.log(f"archived the previous model ({old_caps or 'reach only'}) to {arch}")
        st.log(f"deployment score {new_score:.3f} vs current models/ {old_score:.3f}")
        if promoted:
            export_safetensors(ema, MODELS_DIR / "so101_tinyvla.safetensors", meta)
            save_policy(MODELS_DIR / "so101_tinyvla_fp32.pt", ema, extra=dict(iteration=total, stage="final"))
            st.log(f"exported {MODELS_DIR / 'so101_tinyvla.safetensors'} ({size16 / 1e6:.2f} MB fp16)")
        else:
            st.log(f"kept the existing models/so101_tinyvla.safetensors (score {old_score:.3f} > this run's "
                   f"{new_score:.3f}); this run's model is in {self.run_dir.name}/")
        st.status["export"] = dict(path=str((MODELS_DIR if promoted else self.run_dir) / "so101_tinyvla.safetensors"),
                                   size_fp16_bytes=size16, size_fp32_bytes=size32, params=n_params, promoted=promoted)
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

    def summarise(self, partial: bool) -> dict:
        res = self.final_results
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
        # headline: the better read-out on the seen suite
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

    def finish_stopped(self, save_checkpoint):
        self.st.log("stop requested: saving checkpoint")
        try:
            save_checkpoint()
        except Exception as e:
            self.st.log(f"checkpoint failed: {e}")
        self.stop_workers()
        self.st.status["state"] = "stopped"
        self.st.write(force=True)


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
