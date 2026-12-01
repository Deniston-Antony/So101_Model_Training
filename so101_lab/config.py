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
PRESETS = {
    "smoke": dict(workers=2, warmup_steps=1500, bc_iters=300, dagger_iters=200, buffer_gb=0.25,
                  batch=64, eval_every=150, final_eval=dict(seen=12, unseen_phrasing=6, unseen_objects=6)),
    "quick": dict(workers=3, warmup_steps=10000, bc_iters=5000, dagger_iters=2000, buffer_gb=1.5,
                  batch=256, eval_every=1000, final_eval=dict(seen=100, unseen_phrasing=50, unseen_objects=40)),
    "standard": dict(workers=3, warmup_steps=40000, bc_iters=45000, dagger_iters=15000, buffer_gb=4.0,
                     batch=256, eval_every=3000, final_eval=dict(seen=400, unseen_phrasing=200, unseen_objects=120)),
    "full": dict(workers=3, warmup_steps=50000, bc_iters=75000, dagger_iters=25000, buffer_gb=4.5,
                 batch=256, eval_every=4000, final_eval=dict(seen=600, unseen_phrasing=300, unseen_objects=200)),
    # deployment fine-tune: start from the exported model, train on ALL phrasings and objects
    "finetune": dict(workers=3, warmup_steps=30000, bc_iters=10000, dagger_iters=2000, buffer_gb=4.0,
                     batch=256, eval_every=3000, lr=3e-4, min_lr=2e-5, warmup_iters=200,
                     init_from="models/so101_tinyvla_fp32.pt", all_data=True,
                     final_eval=dict(seen=400, unseen_phrasing=200, unseen_objects=120)),
}
DEFAULT_PRESET = "standard"

COMMON = dict(
    lr=1e-3, min_lr=5e-5, weight_decay=1e-4, warmup_iters=500, ema=0.999, grad_clip=1.0,
    beta_start=0.2, beta_end=0.0,          # DAgger: probability that the expert drives an episode
    aux_weight=0.5, mode_weight=0.1,
    max_replay_ratio=16,                   # each sample is drawn at most ~16x on average (anti-overfitting)
    publish_every=500,                     # iterations between pushing weights to workers
    checkpoint_every_s=180,
    compile=True,
    seed=0,
    init_from="",                          # start from these weights (fine-tuning)
    all_data=False,                        # include held-out phrasings/objects in training
)


def make_config(preset: str = DEFAULT_PRESET, **overrides) -> dict:
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {list(PRESETS)}")
    cfg = dict(COMMON)
    cfg.update(PRESETS[preset])
    cfg["preset"] = preset
    for k, v in overrides.items():
        if v is not None and k in cfg:
            cfg[k] = type(cfg[k])(v) if not isinstance(cfg[k], dict) else v
    cfg["total_iters"] = cfg["bc_iters"] + cfg["dagger_iters"]
    return cfg
