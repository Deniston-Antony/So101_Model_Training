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
from .objects import TYPES, mass_properties
from .scene import ARMS, COLORS, N_SLOTS, OBJ_HEIGHT, SHAPES

CONTROL_HZ = 10
HOME_Q = np.array([0.0, -0.97, 0.38, 1.55, 0.0, 0.0])  # raised "ready" pose, TCP ~14 cm above table
GRIPPER_OPEN = 0.9
GRIPPER_CLOSED = 0.0
HOVER_ABOVE = 0.035   # TCP hovers 3.5 cm above an object's top
TABLE_HOVER_Z = 0.06  # TCP height for table locations / relations
SUCCESS_RADIUS = 0.03


@dataclass
class SceneObject:
    name: str          # "<colour>_<type>", e.g. "red_cube", "yellow_banana"
    color: str
    shape: str         # object type (see objects.py): cube, ball, cylinder, apple, banana, ...
    pos: np.ndarray    # centre (x, y, z) = grasp centre
    yaw: float = 0.0

    @property
    def kind(self):
        return TYPES[self.shape]

    @property
    def half_h(self) -> float:
        return TYPES[self.shape].half_h

    @property
    def top(self) -> float:
        """Height of the object's top when it rests on the table."""
        return float(OBJ_HEIGHT[self.shape])


@dataclass
class Layout:
    objects: list[SceneObject] = field(default_factory=list)

    def find(self, color: str | None, shape: str | None) -> list[SceneObject]:
        return [o for o in self.objects if (color is None or o.color == color) and (shape is None or o.shape == shape)]


def sample_layout(rng: np.random.Generator, n_min: int = 3, n_max: int = 6,
                  exclude_names: set[str] | None = None, min_sep: float = 0.09,
                  include: list[str] | None = None, types: tuple | None = None) -> Layout:
    """Random objects on the work mat. Each object type is equally likely (then a colour it comes
    in); a scene never holds two objects of the same type and colour."""
    types = tuple(types or SHAPES)
    n = int(min(N_SLOTS, rng.integers(n_min, n_max + 1)))
    chosen: list[str] = []
    for _ in range(100):
        if len(chosen) >= n:
            break
        t = TYPES[types[int(rng.integers(len(types)))]]
        c = t.colors[int(rng.integers(len(t.colors)))]
        name = f"{c}_{t.name}"
        if name in chosen or (exclude_names and name in exclude_names):
            continue
        chosen.append(name)
    for name in include or []:
        if name not in chosen:
            if len(chosen) < n:
                chosen.append(name)
            else:
                chosen[int(rng.integers(len(chosen)))] = name
    objs: list[SceneObject] = []
    for name in chosen:
        color, shape = name.split("_", 1)
        t = TYPES[shape]
        mx0 = scene.MAT_X[0] + max(0.04, 0.7 * t.footprint)
        mx1 = scene.MAT_X[1] - max(0.03, 0.5 * t.footprint)
        my = max(0.04, 0.6 * t.footprint)
        for _ in range(200):
            x = rng.uniform(mx0, mx1)
            y = rng.uniform(scene.MAT_Y[0] + my, scene.MAT_Y[1] - my)
            # keep the area right in front of each base clear (unreachable when hovering)
            if any(abs(y - scene.ARM_BASE[a][1]) < 0.06 + 0.5 * t.footprint and x < 0.15 + 0.5 * t.footprint
                   for a in ARMS):
                continue
            if all(np.hypot(x - o.pos[0], y - o.pos[1]) >= max(min_sep, t.footprint + o.kind.footprint + 0.02)
                   for o in objs):
                objs.append(SceneObject(name, color, shape, np.array([x, y, t.half_h]),
                                        float(rng.uniform(-t.yaw_range, t.yaw_range))))
                break
    return Layout(objs)


class PolicyCameraRenderer:
    """Renders the three policy cameras into one offscreen framebuffer (side by side) and reads
    the pixels back once per step. Reading back is the slow part of GPU rendering (a pipeline
    sync), so this is ~2.5x faster than three separate renderers, with identical images."""

    def __init__(self, model: mujoco.MjModel):
        from mujoco import gl_context
        gw, gh = scene.GLOBAL_WH
        ww, wh = scene.WRIST_WH
        self.w, self.h = gw + 2 * ww, max(gh, wh)
        assert self.w <= model.vis.global_.offwidth and self.h <= model.vis.global_.offheight
        self._ctx = gl_context.GLContext(self.w, self.h) if gl_context.GLContext is not None else None
        if self._ctx:
            self._ctx.make_current()
        self._mjr = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150.value)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN.value, self._mjr)
        self._scene = mujoco.MjvScene(model, maxgeom=10000)
        self._cam = mujoco.MjvCamera()
        self._cam.type = mujoco.mjtCamera.mjCAMERA_FIXED.value
        self._pert = mujoco.MjvPerturb()
        self.rects = {"global": mujoco.MjrRect(0, 0, gw, gh), "left": mujoco.MjrRect(gw, 0, ww, wh),
                      "right": mujoco.MjrRect(gw + ww, 0, ww, wh)}
        self.full = mujoco.MjrRect(0, 0, self.w, self.h)
        self.buf = np.empty((self.h, self.w, 3), np.uint8)
        self.model = model

    def render(self, data: mujoco.MjData, cam_ids: dict, opt: mujoco.MjvOption) -> dict:
        if self._ctx:
            self._ctx.make_current()
        for name in ("global", "left", "right"):
            self._cam.fixedcamid = cam_ids[name]
            mujoco.mjv_updateScene(self.model, data, opt, self._pert, self._cam, mujoco.mjtCatBit.mjCAT_ALL.value,
                                   self._scene)
            mujoco.mjr_render(self.rects[name], self._scene, self._mjr)
        mujoco.mjr_readPixels(self.buf, None, self.full, self._mjr)
        img = np.flipud(self.buf) if self._ctx else self.buf  # GL rows start at the bottom
        out = {}
        for name, r in self.rects.items():
            top = self.h - r.bottom - r.height
            out[name] = np.ascontiguousarray(img[top:top + r.height, r.left:r.left + r.width])
        return out

    def close(self) -> None:
        if self._ctx:
            self._ctx.make_current()
        self._mjr.free()
        if self._ctx:
            self._ctx.free()
        self._ctx = None


class BimanualEnv:
    def __init__(self, render_policy: bool = True, render_display: bool = False,
                 randomize_visuals: bool = False, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.model = scene.build_model(randomize_visuals, self.rng)
        self.data = mujoco.MjData(self.model)
        self._friction0 = self.model.geom_friction[:, 0].copy()
        self.friction_scale = 1.0
        self.h = scene.Handles(self.model)
        self.kin = ArmKinematics(self.model, self.h)
        self.n_sub = int(round(1.0 / CONTROL_HZ / self.model.opt.timestep))
        self.layout = Layout()
        self.slot_of: dict[str, int] = {}
        self.slot_obj: list = [None] * N_SLOTS
        self._obj_jitter = None
        self.ctrl = np.zeros(12)
        self._r_policy = self._r_display = None
        if render_policy:
            self._r_policy = PolicyCameraRenderer(self.model)
        if render_display:
            dw, dh = scene.DISPLAY_WH
            self._r_display = mujoco.Renderer(self.model, dh, dw)
        self._opt_policy = mujoco.MjvOption()
        self._opt_display = mujoco.MjvOption()
        self._opt_display.geomgroup[scene.MARKER_GROUP] = 1
        self._appearance0 = self._appearance_state()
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
        """Switch the object slots to this layout's objects (type, colour, mass) and place them.
        Unused slots float far below the floor: hidden, no gravity, no contacts."""
        m, d = self.model, self.data
        if len(layout.objects) > N_SLOTS:
            layout = Layout(layout.objects[:N_SLOTS])
        self.layout = layout
        self.slot_of = {}
        self.slot_obj = [None] * N_SLOTS
        for k in range(N_SLOTS):
            g = self.h.slot_all_geoms[k]
            m.geom_contype[g] = 0
            m.geom_conaffinity[g] = 0
            m.geom_group[g] = 5
        for k, o in enumerate(layout.objects):
            coll, parts = self.h.slot_geoms[k][o.shape]
            m.geom_contype[coll] = 1
            m.geom_conaffinity[coll] = 1
            m.geom_group[parts] = 1
            mp = mass_properties(o.shape)
            b = self.h.slot_body[k]
            m.body_mass[b] = mp["mass"]
            m.body_inertia[b] = mp["inertia"]
            m.body_gravcomp[b] = 0.0
            m.body_contype[b] = m.body_conaffinity[b] = 1
            self.slot_of[o.name] = k
            self.slot_obj[k] = o
        for k in range(len(layout.objects), N_SLOTS):
            b = self.h.slot_body[k]
            m.body_gravcomp[b] = 1.0
            m.body_contype[b] = m.body_conaffinity[b] = 0
        # derived constants (constraint scaling uses the bodies' inverse inertia): keep the state
        state = (d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.act.copy())
        mujoco.mj_setConst(m, d)
        d.qpos[:], d.qvel[:], d.ctrl[:] = state[0], state[1], state[2]
        if d.act.size:
            d.act[:] = state[3]
        for k in range(N_SLOTS):
            self._set_slot(k, [2.0 + 0.3 * k, 2.0, scene.PARK_Z])
        for k, o in enumerate(layout.objects):
            self._set_slot(k, o.pos, o.yaw)
        self._apply_object_colors()
        mujoco.mj_forward(m, d)

    def _set_slot(self, k: int, pos, yaw: float = 0.0) -> None:
        a = self.h.slot_qpos[k]
        self.data.qpos[a:a + 3] = pos
        self.data.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        d = self.h.slot_dof[k]
        self.data.qvel[d:d + 6] = 0

    def _set_obj(self, name: str, pos, yaw: float = 0.0) -> None:
        self._set_slot(self.slot_of[name], pos, yaw)

    def obj_body(self, name: str) -> int:
        return self.h.slot_body[self.slot_of[name]]

    def obj_pos(self, name: str) -> np.ndarray:
        return self.data.xpos[self.obj_body(name)].copy()

    def obj_yaw(self, name: str) -> float:
        m = self.data.xmat[self.obj_body(name)].reshape(3, 3)
        return float(np.arctan2(m[1, 0], m[0, 0]))

    def obj_tilt(self, name: str) -> float:
        """Angle between the object's up axis and the world's (knocked over if large)."""
        m = self.data.xmat[self.obj_body(name)].reshape(3, 3)
        return float(np.arccos(np.clip(m[2, 2], -1.0, 1.0)))

    def sync_layout(self) -> None:
        """Refresh layout object positions from the physics (objects move when manipulated)."""
        for o in self.layout.objects:
            o.pos = self.obj_pos(o.name)
            o.yaw = self.obj_yaw(o.name)

    def held(self, arm: str, name: str) -> bool:
        """True when both finger pads of `arm` touch object `name` (a real grasp)."""
        pf, pm = self.h.pads[arm]
        body = self.obj_body(name)
        touch = set()
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = c.geom1, c.geom2
            for a, b in ((g1, g2), (g2, g1)):
                if a in (pf, pm) and self.model.geom_bodyid[b] == body:
                    touch.add(a)
        if len(touch) == 2:
            return True
        # lifted off its support and right at the fingertips: still in the hand
        if len(touch) == 1 and self.data.qpos[self.h.qpos_adr[arm][5]] < 0.9:
            p = self.obj_pos(name)
            near = TYPES[name.split("_", 1)[1]].half_w + 0.025
            return bool(np.linalg.norm(p - self.tcp(arm)) < near and not self._supported(name))
        return False

    def _supported(self, name: str) -> bool:
        """Object rests on the table or on another object."""
        body = self.obj_body(name)
        table = self.model.geom("table").id
        objs = {self.h.slot_body[k] for k in range(len(self.layout.objects))}
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            b1, b2 = self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]
            if body in (b1, b2):
                other_geom = c.geom2 if b1 == body else c.geom1
                other_body = b2 if b1 == body else b1
                if other_geom == table or other_body in objs:
                    return True
        return False

    def holder(self, name: str) -> str | None:
        for a in ARMS:
            if self.held(a, name):
                return a
        return None

    def settle(self, steps: int = 60) -> None:
        """Let freshly placed objects come to rest with the arms holding position."""
        for _ in range(steps):
            mujoco.mj_step(self.model, self.data)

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

    # ------------------------------------------------------------------ appearance randomisation
    def _appearance_state(self) -> dict:
        m = self.model
        return dict(mat_rgba=m.mat_rgba.copy(), light_diffuse=m.light_diffuse.copy(), light_dir=m.light_dir.copy(),
                    cam_pos=m.cam_pos.copy(), cam_quat=m.cam_quat.copy(), cam_fovy=m.cam_fovy.copy(),
                    light_ambient=m.light_ambient.copy())

    def _apply_object_colors(self) -> None:
        """Slot materials take the colour of the object in the slot (with this episode's jitter)."""
        jit = getattr(self, "_obj_jitter", None)
        for k, o in enumerate(getattr(self, "slot_obj", [])):
            if o is None:
                continue
            base = np.array(COLORS[o.color])
            gain, sat = jit[k] if jit is not None else (1.0, 1.0)
            grey = base.mean()
            self.model.mat_rgba[self.h.slot_mat[k], :3] = np.clip((grey + (base - grey) * sat) * gain, 0, 1)

    def set_friction_scale(self, scale: float = 1.0) -> None:
        """Scale the sliding friction of every surface (pads, objects, table); 1.0 = nominal."""
        self.friction_scale = float(scale)
        self.model.geom_friction[:, 0] = self._friction0 * self.friction_scale

    def restore_appearance(self) -> None:
        a = self._appearance0
        m = self.model
        self._obj_jitter = None
        m.mat_rgba[:] = a["mat_rgba"]
        m.light_diffuse[:] = a["light_diffuse"]
        m.light_dir[:] = a["light_dir"]
        m.light_ambient[:] = a["light_ambient"]
        m.cam_pos[:] = a["cam_pos"]
        m.cam_quat[:] = a["cam_quat"]
        m.cam_fovy[:] = a["cam_fovy"]
        self._apply_object_colors()

    def randomize_appearance(self, rng: np.random.Generator, strength: float = 1.0) -> None:
        """Domain randomisation for sim-to-real: lighting, surface colours, object shades and
        small camera pose / field-of-view errors. Object colours keep their hue (the names must
        stay true), only brightness and saturation vary."""
        self.restore_appearance()
        m = self.model
        a = self._appearance0
        k = strength
        self._obj_jitter = [(1.0 + k * rng.uniform(-0.18, 0.12), 1.0 + k * rng.uniform(-0.2, 0.1))
                            for _ in range(N_SLOTS)]
        slot_mats = set(self.h.slot_mat)
        for i in range(m.nmat):
            name = m.material(i).name
            base = a["mat_rgba"][i, :3]
            if i in slot_mats:
                continue  # object colours: see _apply_object_colors
            if name.startswith("objfix_"):
                gain = 1.0 + k * rng.uniform(-0.18, 0.12)
                grey = base.mean()
                sat = 1.0 + k * rng.uniform(-0.2, 0.1)
                rgb = np.clip((grey + (base - grey) * sat) * gain, 0, 1)
            elif name in ("table_mat", "mat_mat", "floor_mat", "line_mat"):
                rgb = np.clip(base + k * rng.uniform(-0.12, 0.12, 3), 0, 1)
            else:  # robot parts: graphite to light grey
                rgb = np.clip(base * (1.0 + k * rng.uniform(-0.3, 0.6)), 0, 1)
            m.mat_rgba[i, :3] = rgb
        m.light_diffuse[:] = np.clip(a["light_diffuse"] * (1.0 + k * rng.uniform(-0.35, 0.3, (m.nlight, 1))), 0, 1)
        m.light_ambient[:] = np.clip(a["light_ambient"] + k * rng.uniform(0.0, 0.15, (m.nlight, 1)), 0, 1)
        d = a["light_dir"] + k * rng.normal(0, 0.15, a["light_dir"].shape)
        m.light_dir[:] = d / np.linalg.norm(d, axis=1, keepdims=True)
        g = self.h.cam["global"]
        m.cam_pos[g] = a["cam_pos"][g] + k * rng.normal(0, 0.012, 3)
        dq = np.r_[1.0, k * rng.normal(0, 0.012, 3)]
        dq /= np.linalg.norm(dq)
        qn = np.zeros(4)
        mujoco.mju_mulQuat(qn, a["cam_quat"][g], dq)
        m.cam_quat[g] = qn
        m.cam_fovy[g] = a["cam_fovy"][g] * (1.0 + k * rng.uniform(-0.04, 0.04))
        for arm in ARMS:  # wrist cameras: small mounting errors
            c = self.h.cam[arm]
            m.cam_pos[c] = a["cam_pos"][c] + k * rng.normal(0, 0.003, 3)
        self._apply_object_colors()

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
        assert self._r_policy is not None
        out = self._r_policy.render(self.data, self.h.cam, self._opt_policy)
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
        for r in (self._r_policy, self._r_display):
            if r is not None:
                r.close()
        self._r_policy = self._r_display = None
