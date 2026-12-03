"""Per-skill evaluation of the deployed model (both read-outs), one shard of the episode indices."""
import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import torch

ROOT, OUT, SHARD, NSHARD = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
from so101_lab.lang.grammar import Tokenizer
from so101_lab.model.runner import PolicyRunner, load_policy
from so101_lab.rollout import eval_episode, run_episode
from so101_lab.sim.env import BimanualEnv
from so101_lab.train.workers import prepare_eval_appearance

QUOTA = {g: 20 for g in ("pick", "place", "stack", "push", "give", "dual_pick")}
QUOTA.update({g: 10 for g in ("obj_arm", "rel", "loc", "dual", "home_arm")})
quota = {g: -(-q // NSHARD) for g, q in QUOTA.items()}

env = BimanualEnv(render_policy=True, render_display=False, seed=SHARD)
tok = Tokenizer()
model, _ = load_policy(ROOT / "models/so101_tinyvla.safetensors", "cpu")
runner = PolicyRunner(model, "cpu", control="chunk", kin=env.kin)
done = Counter()
out = open(OUT / f"skill_eval_{SHARD}.jsonl", "w")
index = 20_000 + SHARD
while any(done[g] < q for g, q in quota.items()):
    index += NSHARD
    prepare_eval_appearance(env, "seen", index)
    task = eval_episode(env, "seen", index)
    if task.group not in quota or done[task.group] >= quota[task.group]:
        continue
    done[task.group] += 1
    for control in ("chunk", "goal"):
        task = eval_episode(env, "seen", index)          # identical scene for both read-outs
        runner.control = control
        rec = run_episode(env, task, tok.encode(task.text), policy=runner, beta=0.0,
                          rng=np.random.default_rng(index), record=False)
        out.write(json.dumps(dict(index=index, group=task.group, control=control, success=bool(rec.success),
                                  text=task.text)) + "\n")
        out.flush()
print("shard", SHARD, "done", dict(done), flush=True)
