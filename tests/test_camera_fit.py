"""Click-based camera calibration: recover the simulator's overview camera from 6 noisy clicks."""
import os
import sys

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from so101_lab.real.perception import CameraModel, fit_camera, mat_reference_points  # noqa: E402
from so101_lab.sim.env import BimanualEnv  # noqa: E402

env = BimanualEnv(render_policy=False)
rng = np.random.default_rng(0)
W, H = 640, 480
for trial in range(5):
    env.randomize_appearance(rng, strength=2.0)  # move the true camera a bit (as a real mount would be)
    import mujoco
    mujoco.mj_forward(env.model, env.data)
    true = CameraModel.from_mujoco(env.model, env.data, env.h.cam["global"], W, H)
    pts = np.stack(list(mat_reference_points().values()))
    clicks = true.project(pts) + rng.normal(0, 2.0, (len(pts), 2))  # 2-pixel click noise
    cam, rms = fit_camera(pts, clicks, W, H)
    # how well does the fitted camera locate objects? project random table points both ways
    probe = np.c_[rng.uniform(0.1, 0.35, 50), rng.uniform(-0.38, 0.38, 50), np.full(50, 0.03)]
    uv = true.project(probe)
    back = cam.to_plane(uv[:, 0], uv[:, 1], 0.03)
    err = np.linalg.norm(back[:, :2] - probe[:, :2], axis=1) * 100
    print(f"trial {trial}: reprojection {rms:.2f} px, camera position error {np.linalg.norm(cam.pos - true.pos) * 100:.1f} cm, "
          f"table-point error median {np.median(err):.2f} cm, max {err.max():.2f} cm")
