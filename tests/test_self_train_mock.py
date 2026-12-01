"""Real-world self-training loop against the simulator: the teacher only sees through the overview
camera (no physics-engine ground truth), exactly as it would on the physical robot."""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco  # noqa: E402

from so101_lab.lang.grammar import Tokenizer  # noqa: E402
from so101_lab.real.perception import CameraModel  # noqa: E402
from so101_lab.real.robot import RealBimanualEnv, RealConfig  # noqa: E402
from so101_lab.real.self_train import RealWorld, self_train  # noqa: E402
from so101_lab.sim.env import Layout, sample_layout  # noqa: E402
from so101_lab.sim.objects import BLOB_TYPES  # noqa: E402


class NoModel:
    def reset(self):
        pass

    def act(self, obs, tokens):
        raise RuntimeError("teacher-only test")


def main(episodes=int(sys.argv[1]) if len(sys.argv) > 1 else 6):
    env = RealBimanualEnv(RealConfig.mock())
    sim = env.sim.env
    rng = np.random.default_rng(11)
    lay = sample_layout(rng, 4, 6, types=BLOB_TYPES)
    seen, objs = set(), []
    for o in lay.objects:
        if o.color not in seen:
            seen.add(o.color)
            objs.append(o)
    sim.reset(Layout(objs), sim.q())
    sim.settle(30)
    env.sim.pending = sim.q()
    r = mujoco.Renderer(sim.model, 240, 320)
    cid = sim.h.cam["global"]

    def image():
        r.update_scene(sim.data, camera=cid)
        return r.render().copy()

    cam = CameraModel.from_mujoco(sim.model, sim.data, cid, 320, 240)
    world = RealWorld(env, cam, {o.color: o.shape for o in objs}, image)
    out = Path(tempfile.mkdtemp())
    stats = self_train(env, world, NoModel(), Tokenizer(), episodes=episodes, beta=1.0, rng=rng, out_dir=out)
    print(stats, "files:", len(list(out.glob("*.npz"))))


if __name__ == "__main__":
    main()
