"""Run the deployed TinyVLA on one sampled task per skill and save frames for the README."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import torch
from PIL import Image

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
torch.set_num_threads(2)

from so101_lab.lang.grammar import Tokenizer
from so101_lab.lang.tasks import TaskSampler
from so101_lab.model.runner import PolicyRunner, load_policy
from so101_lab.rollout import eval_episode, run_episode
from so101_lab.train.workers import prepare_eval_appearance
from so101_lab.sim.env import BimanualEnv
from so101_lab.sim.scene import ARMS
from so101_lab.viz import camera_strip

GROUPS = sys.argv[3].split(",")
TRIES = 8
CONTROL = sys.argv[4] if len(sys.argv) > 4 else 'chunk'

env = BimanualEnv(render_policy=True, render_display=True, seed=7)
tok = Tokenizer()
model, _ = load_policy(ROOT / "models/so101_tinyvla.safetensors", "cpu")
runner = PolicyRunner(model, "cpu", control=CONTROL, kin=env.kin)
summary = []

class Pol:
    def __init__(self, strips):
        self.strips = strips
    def reset(self):
        runner.reset()
    def __call__(self, obs, toks):
        a = runner.act(obs, toks, want_maps=True)
        self.strips.append(camera_strip(obs, runner.last.get("maps")))
        return a[None]


index = 1000
for gi, group in enumerate(GROUPS):
    rng = np.random.default_rng(1000 + gi)
    attempt = 0
    while True:
        index += 1
        prepare_eval_appearance(env, "seen", index)
        task = eval_episode(env, "seen", index)
        if task.group != group:
            continue
        attempt += 1
        tokens = tok.encode(task.text)
        frames, strips = [], []
        policy = Pol(strips)

        def on_step(t, e, tk):
            frames.append(e.render_display().copy())

        frames.append(env.render_display().copy())
        rec = run_episode(env, task, tokens, policy=policy, beta=0.0, rng=rng, record=False, on_step=on_step)
        ok = bool(rec.success)
        print(f"{group} try {attempt}: {'OK ' if ok else 'FAIL'} {len(frames)} frames  {task.text!r}", flush=True)
        if ok or attempt == TRIES:
            d = OUT / group
            d.mkdir(exist_ok=True)
            idx = np.linspace(0, len(frames) - 1, 4).round().astype(int)
            for k, i in enumerate(idx):
                Image.fromarray(frames[i]).save(d / f"key{k}.png")
            for i, f in enumerate(frames):
                Image.fromarray(f).save(d / f"f{i:03d}.jpg", quality=88)
            Image.fromarray(strips[len(strips) // 2]).save(d / "strip_mid.png")
            summary.append(dict(group=group, text=task.text, summary=task.summary(), success=ok,
                                tries=attempt, steps=len(frames) - 1))
            break

(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
