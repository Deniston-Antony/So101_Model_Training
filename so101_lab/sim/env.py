"""Bimanual SO-101 simulation environment.

The policy runs at 10 Hz. Each control step sends 12 joint position targets (6 per arm);
the simulator ramps the servo set-points linearly over the 100 ms control period.
Observation: three RGB cameras (global, left wrist, right wrist) + 12 joint positions.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from . import scene
from .kinematics import ArmKinematics
from .scene import ARMS, COLORS, OBJ_HEIGHT, SHAPES

CONTROL_HZ = 10
HOME_Q = np.array([0.0, -0.97, 0.38, 1.55, 0.0, 0.0])  # raised "ready" pose, TCP ~14 cm above table
GRIPPER_OPEN = 0.9
GRIPPER_CLOSED = 0.0
HOVER_ABOVE = 0.035   # TCP hovers 3.5 cm above an object's top
TABLE_HOVER_Z = 0.06  # TCP height for table locations / relations
SUCCESS_RADIUS = 0.03


@dataclass
class SceneObject:
    name: str          # e.g. "red_cube"
    color: str
    shape: str
    pos: np.ndarray    # centre (x, y, z)

    @property
    def top(self) -> float:
        return float(OBJ_HEIGHT[self.shape])


@dataclass
class Layout:
    objects: list[SceneObject] = field(default_factory=list)

    def find(self, color: str | None, shape: str | None) -> list[SceneObject]:
        return [o for o in self.objects if (color is None or o.color == color) and (shape is None or o.shape == shape)]


def sample_layout(rng: np.random.Generator, n_min: int = 3, n_max: int = 6,
                  exclude_names: set[str] | None = None, min_sep: float = 0.09,
                  include: list[str] | None = None) -> Layout:
    names = [f"{c}_{s}" for c in COLORS for s in SHAPES]
    if exclude_names:
        names = [n for n in names if n not in exclude_names]
    n = int(rng.integers(n_min, n_max + 1))
    chosen = [names[i] for i in rng.choice(len(names), size=n, replace=False)]
    for name in include or []:
        if name not in chosen:
            chosen[int(rng.integers(len(chosen)))] = name
    objs: list[SceneObject] = []
    for name in chosen:
        color, shape = name.split("_")
        for _ in range(200):
            x = rng.uniform(scene.MAT_X[0] + 0.04, scene.MAT_X[1] - 0.03)
            y = rng.uniform(scene.MAT_Y[0] + 0.04, scene.MAT_Y[1] - 0.04)
            # keep the area right in front of each base clear (unreachable when hovering)
            if any(abs(y - scene.ARM_BASE[a][1]) < 0.06 and x < 0.15 for a in ARMS):
                continue
            if all(np.hypot(x - o.pos[0], y - o.pos[1]) >= min_sep for o in objs):
                objs.append(SceneObject(f"{color}_{shape}", color, shape,
                                        np.array([x, y, OBJ_HEIGHT[shape] / 2])))
                break
    return Layout(objs)


class BimanualEnv:
    def __init__(self, render_policy: bool = True, render_display: bool = False,
                 randomize_visuals: bool = False, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.model = scene.build_model(randomize_visuals, self.rng)
        self.data = mujoco.MjData(self.model)
        self.h = scene.Handles(self.model)
        self.kin = ArmKinematics(self.model, self.h)
        self.n_sub = int(round(1.0 / CONTROL_HZ / self.model.opt.timestep))
        self.layout = Layout()
        self.ctrl = np.zeros(12)
        self._r_global = self._r_wrist = self._r_display = None
        if render_policy:
            gw, gh = scene.GLOBAL_WH
            ww, wh = scene.WRIST_WH
            self._r_global = mujoco.Renderer(self.model, gh, gw)
            self._r_wrist = mujoco.Renderer(self.model, wh, ww)
        if render_display:
            dw, dh = scene.DISPLAY_WH
            self._r_display = mujoco.Renderer(self.model, dh, dw)
        self._opt_policy = mujoco.MjvOption()
        self._opt_display = mujoco.MjvOption()
        self._opt_display.geomgroup[scene.MARKER_GROUP] = 1
        self.home_tcp = {}
        q = np.concatenate([HOME_Q, HOME_Q])
        self.set_q(q)
        for a in ARMS:
            self.home_tcp[a] = self.tcp(a)

    # ------------------------------------------------------------------ state
    def set_q(self, q12: np.ndarray) -> None:
        for i, a in enumerate(ARMS):
            self.data.qpos[self.h.qpos_adr[a]] = q12[6 * i:6 * i + 6]
            self.data.ctrl[self.h.act_ids[a]] = q12[6 * i:6 * i + 6]
        self.data.qvel[:] = 0
        self.ctrl = np.asarray(q12, float).copy()
        mujoco.mj_forward(self.model, self.data)

    def q(self) -> np.ndarray:
        return np.concatenate([self.data.qpos[self.h.qpos_adr[a]] for a in ARMS]).copy()

    def tcp(self, arm: str) -> np.ndarray:
        return self.data.site_xpos[self.h.tcp_site[arm]].copy()

    def clip_q(self, q12: np.ndarray) -> np.ndarray:
        lo = np.concatenate([self.h.q_lo[a] for a in ARMS])
        hi = np.concatenate([self.h.q_hi[a] for a in ARMS])
        return np.clip(q12, lo, hi)

    def set_layout(self, layout: Layout) -> None:
        self.layout = layout
        for name, mid in self.h.obj_mocap.items():
            self.data.mocap_pos[mid] = [0.0, 0.0, scene.PARK_Z]
        for o in layout.objects:
            self.data.mocap_pos[self.h.obj_mocap[o.name]] = o.pos
        mujoco.mj_forward(self.model, self.data)

    def set_markers(self, targets: dict | None = None, preds: dict | None = None) -> None:
        for a in ARMS:
            t = None if targets is None else targets.get(a)
            p = None if preds is None else preds.get(a)
            self.data.mocap_pos[self.h.marker_mocap[f"target_{a}"]] = t if t is not None else [0, 0, scene.PARK_Z]
            self.data.mocap_pos[self.h.marker_mocap[f"pred_{a}"]] = p if p is not None else [0, 0, scene.PARK_Z]

    def reset(self, layout: Layout, q12: np.ndarray) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.set_layout(layout)
        self.set_markers()
        self.set_q(self.clip_q(q12))

    # ------------------------------------------------------------------ control
    def step(self, target_q12: np.ndarray) -> None:
        target = self.clip_q(np.asarray(target_q12, float))
        start = self.ctrl.copy()
        ids = np.concatenate([self.h.act_ids[a] for a in ARMS])
        for k in range(self.n_sub):
            alpha = (k + 1) / self.n_sub
            self.data.ctrl[ids] = start + alpha * (target - start)
            mujoco.mj_step(self.model, self.data)
        self.ctrl = target

    def table_contact(self) -> bool:
        """True if any arm geom touches the table or the other arm."""
        table = self.model.geom("table").id
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            b1 = self.model.geom_bodyid[c.geom1]
            b2 = self.model.geom_bodyid[c.geom2]
            in_l = (b1 in self.h.arm_body_ids["left"], b2 in self.h.arm_body_ids["left"])
            in_r = (b1 in self.h.arm_body_ids["right"], b2 in self.h.arm_body_ids["right"])
            if table in (c.geom1, c.geom2) and (any(in_l) or any(in_r)):
                return True
            if (in_l[0] and in_r[1]) or (in_l[1] and in_r[0]):
                return True
        return False

    # ------------------------------------------------------------------ render
    def observe(self) -> dict:
        assert self._r_global is not None
        self._r_global.update_scene(self.data, camera=self.h.cam["global"], scene_option=self._opt_policy)
        g = self._r_global.render().copy()
        out = {"global": g}
        for a in ARMS:
            self._r_wrist.update_scene(self.data, camera=self.h.cam[a], scene_option=self._opt_policy)
            out[a] = self._r_wrist.render().copy()
        out["q"] = self.q()
        return out

    def render_display(self) -> np.ndarray:
        assert self._r_display is not None
        self._r_display.update_scene(self.data, camera=self.h.cam["display"], scene_option=self._opt_display)
        return self._r_display.render().copy()

    def render_camera(self, cam: str, wh: tuple[int, int]) -> np.ndarray:
        r = mujoco.Renderer(self.model, wh[1], wh[0])
        r.update_scene(self.data, camera=self.h.cam[cam], scene_option=self._opt_display)
        img = r.render().copy()
        r.close()
        return img

    def close(self) -> None:
        for r in (self._r_global, self._r_wrist, self._r_display):
            if r is not None:
                r.close()
        self._r_global = self._r_wrist = self._r_display = None
