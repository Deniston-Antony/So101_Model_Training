"""Unattended real-world self-training (DAgger on the physical robot).

Loop, with no human in it:
  1. look   - the overview camera finds the coloured objects (perception.py)
  2. invent - a random instruction about what is on the table (the same generator as in simulation)
  3. try    - the model drives the arms; the camera-based teacher computes, at every step, what it
              should have done (the same skill controller as the simulator's teacher)
  4. judge  - the same success rules as in simulation, measured with the camera + joint encoders
  5. tidy   - if the robot is still holding something, it puts it down at a random free spot, so
              the next attempt starts from a new arrangement (the robot resets its own table)
  6. save   - every step (images, joints, teacher labels) goes to runs/real_data/*.npz; the
              "real_finetune" preset mixes these with simulated data

`RealWorld` gives the teacher the same view of the world the simulator gives it (object poses,
whether the gripper holds something), but measured instead of read from the physics engine.
Requires one object per colour and the table of shapes (e.g. {"red": "cube", ...}) set once.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..config import RUNS_DIR
from ..sim.env import HOME_Q, Layout, SceneObject
from ..sim.scene import ARMS, OBJ_HEIGHT
from .perception import CameraModel, detect_by_color

REAL_DATA = RUNS_DIR / "real_data"


class RealWorld:
    """Measured world state with the simulator-environment methods the teacher and judge use."""

    def __init__(self, env, cam: CameraModel, shapes: dict[str, str], image_fn=None):
        self.env = env          # RealBimanualEnv (or its mock)
        self.kin = env.kin
        self.cam = cam
        self.shapes = shapes
        self.heights = {c: OBJ_HEIGHT[s] for c, s in shapes.items() if s in OBJ_HEIGHT}
        self.image_fn = image_fn  # () -> high-resolution overview image (RGB uint8)
        self.layout = Layout()
        self.home_tcp = {a: env.kin.fk(a, HOME_Q)[0] for a in ARMS}
        self._held_offset: dict[str, np.ndarray] = {}
        self._cmd_grip = {a: 1.0 for a in ARMS}
        self._prev_grip: dict[str, float] = {}
        self._latched: dict[str, bool] = {}

    # ---------------------------------------------------------------- perception
    def look(self) -> Layout:
        img = self.image_fn()
        det = detect_by_color(img, self.cam, heights=self.heights)
        objs = []
        for color, d in det.items():
            shape = self.shapes.get(color)
            if shape is None:
                continue
            pos = np.array([d.pos[0], d.pos[1], OBJ_HEIGHT[shape] / 2])
            objs.append(SceneObject(f"{color}_{shape}", color, shape, pos, d.yaw))
        self.layout = Layout(objs)
        return self.layout

    def refresh(self) -> None:
        """Update object poses during an episode; held objects follow the gripper (often occluded)."""
        seen = {}
        try:
            det = detect_by_color(self.image_fn(), self.cam, heights=self.heights)
            seen = {c: d for c, d in det.items()}
        except Exception:
            pass
        for o in self.layout.objects:
            arm = self.holder(o.name)
            if arm is not None:
                if o.name not in self._held_offset:
                    self._held_offset[o.name] = o.pos - self.tcp(arm)
                o.pos = self.tcp(arm) + self._held_offset[o.name]
                continue
            self._held_offset.pop(o.name, None)
            # a gripper right at the object hides part of it from the camera and the blob centre
            # shifts: keep the last estimate while a hand is there (the grasp needs a steady target)
            if any(np.hypot(*(self.tcp(a)[:2] - o.pos[:2])) < o.kind.half_w + 0.05
                   and self.tcp(a)[2] < o.pos[2] + o.half_h + 0.06 for a in ARMS):
                continue
            d = seen.get(o.color)
            if d is not None and np.hypot(*(d.pos[:2] - o.pos[:2])) < 0.25:
                o.pos = np.array([d.pos[0], d.pos[1], OBJ_HEIGHT[o.shape] / 2])
                o.yaw = d.yaw

    # ---------------------------------------------------------------- simulator-like API
    def obj_pos(self, name: str) -> np.ndarray:
        return next(o.pos for o in self.layout.objects if o.name == name).copy()

    def obj_yaw(self, name: str) -> float:
        return float(next(o.yaw for o in self.layout.objects if o.name == name))

    def tcp(self, arm: str) -> np.ndarray:
        return self.env.tcp(arm)

    def q(self) -> np.ndarray:
        return self.env.q()

    def grip_note(self, q12_cmd: np.ndarray) -> None:
        for i, a in enumerate(ARMS):
            self._cmd_grip[a] = float(q12_cmd[6 * i + 5])

    def held(self, arm: str, name: str) -> bool:
        """Jaw stopped part-way while squeezing, and the object is the one at the fingertips."""
        i = ARMS.index(arm)
        g = float(self.q()[6 * i + 5])
        prev = self._prev_grip.get(arm, g)
        from ..sim.skills import EMPTY_GRIP
        squeezing = self._cmd_grip[arm] < g - 0.2
        if squeezing and EMPTY_GRIP < g < 1.0 and abs(g - prev) < 0.05:
            self._latched[arm] = True
        if not squeezing or g <= EMPTY_GRIP or g >= 1.0:
            self._latched[arm] = False
        if not self._latched.get(arm, False):
            return False
        o = next(o for o in self.layout.objects if o.name == name)
        return bool(np.hypot(*(o.pos[:2] - self.tcp(arm)[:2])) < o.kind.half_w + 0.035)

    def tick(self) -> None:
        q = self.q()
        for i, a in enumerate(ARMS):
            self._prev_grip[a] = float(q[6 * i + 5])

    def holder(self, name: str):
        for a in ARMS:
            if self.held(a, name):
                return a
        return None

    def table_contact(self) -> bool:
        return False


def self_train(env, world: RealWorld, runner, tok, episodes: int = 50, beta: float = 0.3,
               rng: np.random.Generator | None = None, out_dir: Path = REAL_DATA, log=print, stop=None) -> dict:
    """Run `episodes` real-world attempts. beta = share of attempts the teacher drives itself."""
    from ..lang.tasks import TaskSampler
    from ..rollout import EpisodeRecord, judge
    from ..sim.expert import TaskExpert
    rng = rng or np.random.default_rng()
    out_dir.mkdir(parents=True, exist_ok=True)
    sampler = TaskSampler(rng, env.kin, all_data=True)
    stats = dict(episodes=0, success=0, saved_steps=0)
    for ep in range(episodes):
        if stop is not None and stop():
            break
        layout = world.look()
        if len(layout.objects) < 2:
            log("fewer than 2 objects visible - waiting for objects on the table")
            time.sleep(5)
            continue
        task = sampler.sample(layout, env.q())
        if task is None:
            continue
        tokens = tok.encode(task.text)
        teacher = TaskExpert(task, env.kin)
        policy_drives = rng.random() >= beta
        runner.reset()
        tcp0 = {a: world.tcp(a) for a in ARMS}
        obj0 = {o.name: o.pos.copy() for o in layout.objects}
        rec = EpisodeRecord(task.text, task.group, False)
        for t in range(task.max_steps):
            obs = env.observe()
            world.refresh()
            label, modes, aux = teacher.label(world, obs["q"], tcp0)
            rec.images["global"].append(obs["global"])
            rec.images["left"].append(obs["left"])
            rec.images["right"].append(obs["right"])
            rec.q.append(obs["q"])
            rec.chunk.append(label - obs["q"][None, :])
            rec.aux_target.append(aux)
            rec.modes.append(modes)
            action = runner.act(obs, tokens) if policy_drives else label[0]
            world.grip_note(action)
            world.tick()
            env.step(action)
            if env.stopped:
                log("stopped by the safety layer")
                return stats
            if judge(world, task, tcp0, obj0)[0]:
                break
        ok = judge(world, task, tcp0, obj0)[0]
        stats["episodes"] += 1
        stats["success"] += int(ok)
        arrays = rec.arrays(tokens)
        np.savez_compressed(out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_{ep:04d}.npz", **arrays)
        stats["saved_steps"] += len(rec.q)
        log(f"[{ep + 1}/{episodes}] {'OK ' if ok else 'try'} {task.text!r} ({'model' if policy_drives else 'teacher'})")
        _tidy(env, world, rng)
    return stats


def _tidy(env, world: RealWorld, rng) -> None:
    """Put down anything still held at a random free spot, then send both arms home."""
    from ..lang.tasks import ArmGoal, Task
    from ..sim.expert import TaskExpert
    from ..sim.scene import MAT_X, MAT_Y
    for o in world.layout.objects:
        arm = world.holder(o.name)
        if arm is None:
            continue
        side = 1 if arm == "left" else -1
        for _ in range(50):
            p = np.array([rng.uniform(MAT_X[0] + 0.06, MAT_X[1] - 0.05), side * rng.uniform(0.08, MAT_Y[1] - 0.06), o.pos[2]])
            if all(np.hypot(*(p[:2] - x.pos[:2])) > 0.09 for x in world.layout.objects if x is not o):
                break
        task = Task("tidy", "place", "", {arm: ArmGoal("place", None, None, "tidy", obj=o.name, dest=p)})
        task.goals.setdefault("left" if arm == "right" else "right", ArmGoal("hold"))
        teacher = TaskExpert(task, env.kin)
        tcp0 = {a: world.tcp(a) for a in ARMS}
        for _ in range(120):
            world.refresh()
            label, _, _ = teacher.label(world, env.q(), tcp0)
            world.grip_note(label[0])
            world.tick()
            env.step(label[0])
            if world.holder(o.name) is None and world.tcp(arm)[2] > 0.09:
                break
    home = np.concatenate([HOME_Q, HOME_Q])
    for _ in range(25):
        q = env.q()
        env.step(q + np.clip(home - q, -0.12, 0.12))
