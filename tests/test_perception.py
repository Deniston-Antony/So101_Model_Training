"""Checks the real-world teacher's object detector against the simulator's ground truth."""
import os
import sys
import time

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from so101_lab.real.perception import CameraModel, detect_by_color  # noqa: E402
from so101_lab.sim.env import HOME_Q, BimanualEnv, Layout  # noqa: E402
from so101_lab.sim.env import sample_layout  # noqa: E402
from so101_lab.sim.objects import BLOB_TYPES  # noqa: E402


def main(n=25, w=320, h=240, randomize=False):
    import mujoco
    env = BimanualEnv(render_policy=False)
    r = mujoco.Renderer(env.model, h, w)
    rng = np.random.default_rng(0)
    errs, yaw_errs, missed, t_det, bias, per_type = [], [], 0, [], [], {}
    for k in range(n):
        lay = sample_layout(rng, 3, 6, types=BLOB_TYPES)
        # one object per colour, as in real-world self-training
        seen, objs = set(), []
        for o in lay.objects:
            if o.color not in seen:
                seen.add(o.color)
                objs.append(o)
        lay = Layout(objs)
        if randomize:
            env.randomize_appearance(rng)
        env.reset(lay, np.concatenate([HOME_Q, HOME_Q]))
        env.settle(20)
        cam_id = env.h.cam["global"]
        r.update_scene(env.data, camera=cam_id)
        img = r.render()
        cam = CameraModel.from_mujoco(env.model, env.data, cam_id, w, h)
        t0 = time.time()
        from so101_lab.sim.scene import OBJ_HEIGHT
        det = detect_by_color(img, cam, heights={o.color: OBJ_HEIGHT[o.shape] for o in lay.objects})
        t_det.append(time.time() - t0)
        for o in lay.objects:
            d = det.get(o.color)
            if d is None:
                missed += 1
                continue
            errs.append(np.hypot(*(d.pos[:2] - env.obj_pos(o.name)[:2])))
            per_type.setdefault(o.shape, []).append(errs[-1] * 100)
            v = d.pos[:2] - cam.pos[:2]
            bias.append(float((env.obj_pos(o.name)[:2] - d.pos[:2]) @ (v / np.linalg.norm(v))))
            if o.shape == "cube":
                e = abs((d.yaw - env.obj_yaw(o.name) + np.pi / 4) % (np.pi / 2) - np.pi / 4)
                yaw_errs.append(np.degrees(e))
    errs = np.array(errs) * 100
    print(f"objects {len(errs) + missed}, missed {missed}, position error median {np.median(errs):.2f} cm, "
          f"95th pct {np.percentile(errs, 95):.2f} cm, max {errs.max():.2f} cm; cube yaw error median "
          f"{np.median(yaw_errs):.1f} deg; {np.mean(t_det) * 1000:.0f} ms per image; "
          f"along-view bias {np.mean(bias) * 100:.2f} cm")
    print("median error per object type (cm):", {k: round(float(np.median(v)), 2) for k, v in sorted(per_type.items())})
    return np.median(errs), missed


if __name__ == "__main__":
    main(randomize="--random" in sys.argv)
