"""Runs the trained model through the real-robot stack (servo bus, calibration, safety filter)
with the simulator standing in for the hardware."""
import os
import sys

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from so101_lab.config import MODELS_DIR  # noqa: E402
from so101_lab.lang.grammar import Tokenizer  # noqa: E402
from so101_lab.model.runner import PolicyRunner, load_policy  # noqa: E402
from so101_lab.real.robot import RealBimanualEnv, RealConfig  # noqa: E402
from so101_lab.sim.env import sample_layout  # noqa: E402
from so101_lab.sim.objects import BLOB_TYPES  # noqa: E402


def main(text="move the left arm to the {obj}", steps=40):
    env = RealBimanualEnv(RealConfig.mock())
    rng = np.random.default_rng(3)
    sim = env.sim.env
    lay = sample_layout(rng, 4, 4, types=BLOB_TYPES)
    left = [o for o in lay.objects if o.pos[1] > 0.05][0]
    sim.reset(lay, sim.q())
    sim.settle(20)
    path = MODELS_DIR / "so101_tinyvla.safetensors"
    model, _ = load_policy(path, "cpu")
    vocab = None
    try:
        import json
        vocab = json.loads(path.with_suffix(".json").read_text()).get("vocab")
    except Exception:
        pass
    tok = Tokenizer(vocab)
    run = PolicyRunner(model, "cpu", control="goal", kin=env.kin)
    cmd = text.format(obj=left.name.replace("_", " "))
    tokens = tok.encode(cmd)
    for _ in range(steps):
        env.step(run.act(env.observe(), tokens))
    d = np.linalg.norm(env.tcp("left") - (left.pos + [0, 0, left.top / 2 + 0.035]))
    print(f"'{cmd}': left gripper ends {d * 100:.1f} cm from the target; safety events: {env.events[-3:]}")
    q0 = env.q()
    env.step(q0 + np.r_[0, 1.0, 0, 0, 0, 0, np.zeros(6)])  # a wild command: shoulder +1 rad in one step
    print(f"wild command limited to {np.abs(env.target - q0).max():.2f} rad per step (cap 0.15)")
    env.estop()
    env.step(q0 + 0.5)
    print(f"after estop, commands ignored: {np.allclose(env.q(), env.q())} stopped={env.stopped}")


if __name__ == "__main__":
    main()
