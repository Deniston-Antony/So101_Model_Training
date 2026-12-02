"""Paths, resource limits and training presets."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs"
MODELS_DIR = ROOT / "models"

# ---- resource budget (what the user allotted to this project) ---------------------------
GPU_BUDGET_GB = float(os.environ.get("SO101_GPU_BUDGET_GB", "8"))
RAM_BUDGET_GB = float(os.environ.get("SO101_RAM_BUDGET_GB", "16"))
CPU_CORES = [int(c) for c in os.environ.get("SO101_CPUS", "0,1,2,3").split(",")]

# ---- presets ----------------------------------------------------------------------------
# warmup_steps : expert samples collected before training starts
# bc_iters     : behaviour-cloning iterations (workers keep streaming fresh expert demos)
# dagger_iters : DAgger iterations (workers roll out the learner, the expert labels)
# buffer_gb    : GPU replay buffer size (images are stored on the GPU as uint8)
EVAL4 = lambda n: dict(seen=n, unseen_phrasing=n // 2, unseen_objects=n * 3 // 8, new_looks=n * 3 // 8)  # noqa: E731
PRESETS = {
    "smoke": dict(workers=2, warmup_steps=1500, bc_iters=300, dagger_iters=200, buffer_gb=0.25,
                  batch=64, eval_every=150, periodic_eval=4, final_eval=dict(seen=8, unseen_phrasing=4,
                                                                             unseen_objects=4, new_looks=4)),
    "quick": dict(workers=3, warmup_steps=12000, bc_iters=8000, dagger_iters=2000, buffer_gb=2.0,
                  batch=256, eval_every=2000, periodic_eval=12, final_eval=EVAL4(48)),
    "standard": dict(workers=3, warmup_steps=50000, bc_iters=55000, dagger_iters=15000, buffer_gb=4.0,
                     batch=256, eval_every=5000, periodic_eval=16, final_eval=EVAL4(160)),
    "full": dict(workers=3, warmup_steps=60000, bc_iters=110000, dagger_iters=30000, buffer_gb=4.0,
                 batch=256, eval_every=8000, periodic_eval=20, final_eval=EVAL4(240)),
    # deployment fine-tune: start from the exported model, train on ALL phrasings and objects
    "finetune": dict(workers=3, warmup_steps=40000, bc_iters=20000, dagger_iters=6000, buffer_gb=4.0,
                     batch=256, eval_every=4000, periodic_eval=16, lr=3e-4, min_lr=2e-5, warmup_iters=200,
                     init_from="models/so101_tinyvla_fp32.pt", all_data=True, final_eval=EVAL4(240)),
    # train until better: rounds of training, each scored on fixed scenes; keeps the best, promotes it
    # to models/ when it beats the deployed model; stops at the target score, after `patience` rounds
    # without improvement or after `max_hours`; can be paused and continued at any time
    "improve": dict(workers=3, warmup_steps=40000, buffer_gb=4.0, batch=256, eval_every=5000, periodic_eval=12,
                    continuous=True, round_iters=15000, max_rounds=400, round_eval=dict(seen=96, new_looks=48),
                    target=0.9, patience=10, max_hours=12.0, lr=1e-3, min_lr=5e-5, lr_round_decay=0.85,
                    lr_floor=1.5e-4, bc_rounds=2, beta_start=0.5, beta_end=0.15, init_from="auto",
                    final_eval=EVAL4(120)),
    # after real-world self-training: fine-tune on simulated + recorded real-robot episodes
    "real_finetune": dict(workers=3, warmup_steps=20000, bc_iters=15000, dagger_iters=0, buffer_gb=4.0,
                          batch=256, eval_every=3000, periodic_eval=12, lr=2e-4, min_lr=2e-5, warmup_iters=200,
                          init_from="models/so101_tinyvla_fp32.pt", all_data=True, real_data=True, real_repeat=4,
                          final_eval=EVAL4(120)),
}
DEFAULT_PRESET = "standard"

COMMON = dict(
    lr=1e-3, min_lr=5e-5, weight_decay=1e-4, warmup_iters=500, ema=0.999, grad_clip=1.0,
    beta_start=0.2, beta_end=0.0,          # DAgger: probability that the expert drives an episode
    aux_weight=0.5, mode_weight=0.1,
    max_replay_ratio=32,                   # each sample is drawn at most ~32x on average (anti-overfitting;
                                           # manipulation demos need physics, so data is dearer than before)
    publish_every=500,                     # iterations between pushing weights to workers
    checkpoint_every_s=180,
    compile=True,
    seed=0,
    init_from="",                          # start from these weights (fine-tuning)
    all_data=False,                        # include held-out phrasings/objects in training
    randomize=0.8,                         # share of training episodes with randomised looks (sim-to-real)
    real_data=False, real_repeat=4,        # mix in episodes recorded on the physical robot
    reach_share=0.3,                       # share of training samples from reaching tasks (the rest: manipulation)
    record_every=3,                        # physics episodes: keep every 3rd step (more scenes per GB of replay)
    approach_share=0.25,                   # share of approach-phase samples made without physics (many scenes)
    friction_range=[0.25, 1.0],            # per-episode friction scale (1.0 = pads 1.5, objects 1.2)
    continuous=False,                      # "improve" preset: rounds until better (see train/pipeline.py)
    bc_iters=0, dagger_iters=0,
)


def make_config(preset: str = DEFAULT_PRESET, **overrides) -> dict:
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {list(PRESETS)}")
    cfg = dict(COMMON)
    cfg.update(PRESETS[preset])
    cfg["preset"] = preset
    for k, v in overrides.items():
        if v is not None and k in cfg:
            if isinstance(cfg[k], bool):
                cfg[k] = str(v).lower() in ("1", "true", "yes") if isinstance(v, str) else bool(v)
            elif isinstance(cfg[k], dict):
                import json
                cfg[k] = json.loads(v) if isinstance(v, str) else dict(v)
            else:
                cfg[k] = type(cfg[k])(v)
    cfg["total_iters"] = None if cfg.get("continuous") else cfg["bc_iters"] + cfg["dagger_iters"]
    return cfg
