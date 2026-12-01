"""Builds the bimanual SO-101 workstation as a MuJoCo model.

Two copies of the existing SO-101 arm model (TheRobotStudio SO-ARM100, Apache-2.0,
see so101_lab/assets/so101) are attached to one table, side by side, both facing +x.

World frame: x points away from the robots (into the workspace), y to the robots'
left, z up. The table top is z = 0.

Cameras
  global          fixed, in front of the table, looking back at both arms (policy input)
  left/wrist      on the left gripper, looking along the fingers (policy input)
  right/wrist     on the right gripper (policy input)
  display         a nicer, larger human view from behind the robots (UI only)
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

ASSET_DIR = Path(__file__).resolve().parent.parent / "assets" / "so101"
ARM_XML = ASSET_DIR / "so101.xml"

ARMS = ("left", "right")
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
ARM_BASE_Y = 0.18  # each arm base sits 18 cm left/right of the centre line
ARM_BASE = {"left": np.array([0.0, ARM_BASE_Y, 0.0]), "right": np.array([0.0, -ARM_BASE_Y, 0.0])}

# Objects (colours, shapes and everyday objects) are defined in objects.py.
from .objects import COLORS, FIXED_COLORS, OBJECT_TYPES, TYPES, object_names, part_quat  # noqa: E402

SHAPES = OBJECT_TYPES  # object types ("shape" kept as the attribute name used everywhere)
OBJ_HEIGHT = {name: 2 * t.half_h for name, t in TYPES.items()}  # height when resting on the table
N_SLOTS = 6            # objects per scene at most; each slot can become any object type
PARK_Z = -3.0          # unused slots float (no gravity, no contacts) far below the floor

TABLE_X = (-0.14, 0.50)
TABLE_Y = (-0.52, 0.52)
MAT_X = (0.07, 0.37)  # light work mat = the region where objects are placed
MAT_Y = (-0.42, 0.42)
ARM_RGBA = (0.30, 0.32, 0.36, 1.0)  # graphite 3D-printed parts (keeps "yellow" free for objects)
TABLE_HEIGHT = 0.74

# Camera image sizes (width, height) used by the policy.
GLOBAL_WH = (128, 96)
WRIST_WH = (64, 64)
DISPLAY_WH = (640, 400)

MARKER_GROUP = 4  # geoms only drawn in the display camera

# Fixed cameras: name -> (position, look-at point, vertical field of view in degrees)
CAMERAS = {
    "global": ([0.66, 0.0, 0.60], [0.15, 0.0, 0.04], 46.0),
    "display": ([-0.34, 0.0, 0.78], [0.22, 0.0, 0.0], 50.0),
}


def _xyaxes_lookat(pos, target, up=(0.0, 0.0, 1.0)):
    """MuJoCo camera orientation (xyaxes) for a camera at pos looking at target."""
    pos, target, up = map(lambda v: np.asarray(v, float), (pos, target, up))
    fwd = target - pos
    fwd /= np.linalg.norm(fwd)
    x = np.cross(fwd, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, fwd)
    return np.concatenate([x, y])


_GEOM = {"box": mujoco.mjtGeom.mjGEOM_BOX, "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
         "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
         "ellipsoid": mujoco.mjtGeom.mjGEOM_ELLIPSOID}


def _quat_from_xyaxes(xyaxes):
    x = np.asarray(xyaxes[:3], float)
    y = np.asarray(xyaxes[3:], float)
    z = np.cross(x, y)
    mat = np.stack([x, y, z], axis=1).reshape(-1)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, mat)
    return quat


def _load_arm_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(ARM_XML))
    spec.meshdir = str(ASSET_DIR / "assets")
    # Servo-like behaviour: the STS3215 holds position against gravity, which a plain
    # P-controller with the identified kp does not. Gravity compensation models that.
    for body in spec.bodies:
        if body.name != "world":
            body.gravcomp = 1.0
    for act in spec.actuators:
        act.gainprm[0] = 40.0           # kp
        act.biasprm[1] = -40.0          # -kp
        act.biasprm[2] = -2.0           # -kv (damping)
        act.forcerange = np.array([-3.35, 3.35])
    for mat in spec.materials:
        if mat.rgba[0] > 0.5:  # the yellow printed parts (servos are near black)
            mat.rgba = list(ARM_RGBA)
    return spec


def build_spec(randomize_visuals: bool = False, rng: np.random.Generator | None = None) -> mujoco.MjSpec:
    rng = rng or np.random.default_rng(0)
    spec = mujoco.MjSpec()
    spec.modelname = "so101_bimanual"
    spec.compiler.degree = False
    spec.option.timestep = 0.004
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    # elliptic friction cones + stiff friction (impratio): grasped objects do not creep out of the
    # fingers (with the default pyramidal cones a 6 cm apple slips out of the gripper while lifting)
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.visual.global_.offwidth = DISPLAY_WH[0]
    spec.visual.global_.offheight = DISPLAY_WH[1]
    spec.visual.quality.shadowsize = 2048
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
    spec.visual.headlight.specular = [0.05, 0.05, 0.05]

    # ---- textures / materials ------------------------------------------------------
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.62, 0.72, 0.86], rgb2=[0.10, 0.12, 0.18], width=256, height=256)
    spec.add_texture(name="floor_tex", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.22, 0.24, 0.28], rgb2=[0.18, 0.20, 0.23], width=512, height=512)
    floor_mat = spec.add_material(name="floor_mat", texrepeat=[6, 6], reflectance=0.05)
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_tex"
    spec.add_material(name="table_mat", rgba=[0.80, 0.70, 0.56, 1.0], reflectance=0.02)
    spec.add_material(name="mat_mat", rgba=[0.93, 0.93, 0.90, 1.0], reflectance=0.0)
    spec.add_material(name="line_mat", rgba=[0.55, 0.58, 0.62, 1.0])

    wb = spec.worldbody
    spec.stat.center = [0.18, 0.0, 0.05]
    spec.stat.extent = 0.8
    wb.add_light(name="key", pos=[0.5, 0.4, 1.5], dir=[-0.25, -0.25, -1.0], castshadow=True,
                 type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.55, 0.55, 0.55], specular=[0.1, 0.1, 0.1])
    wb.add_light(name="fill", pos=[-0.4, -0.5, 1.4], dir=[0.3, 0.3, -1.0], castshadow=False,
                 diffuse=[0.25, 0.25, 0.28], specular=[0.0, 0.0, 0.0])

    # ---- floor + table -------------------------------------------------------------
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.05],
                pos=[0.2, 0, -TABLE_HEIGHT], material="floor_mat", contype=0, conaffinity=0)
    cx, cy = np.mean(TABLE_X), np.mean(TABLE_Y)
    hx, hy = (TABLE_X[1] - TABLE_X[0]) / 2, (TABLE_Y[1] - TABLE_Y[0]) / 2
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, 0.02],
                pos=[cx, cy, -0.02], material="table_mat", contype=1, conaffinity=1)
    for sx in (-1, 1):
        for sy in (-1, 1):
            wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.025, 0.025, (TABLE_HEIGHT - 0.04) / 2],
                        pos=[cx + sx * (hx - 0.05), cy + sy * (hy - 0.05), -0.04 - (TABLE_HEIGHT - 0.04) / 2],
                        material="table_mat", contype=0, conaffinity=0)
    # A light work mat with a faint grid gives the cameras spatial reference lines.
    mat_x, mat_y = MAT_X, MAT_Y
    wb.add_geom(name="workmat", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[(mat_x[1] - mat_x[0]) / 2, (mat_y[1] - mat_y[0]) / 2, 0.0008],
                pos=[np.mean(mat_x), np.mean(mat_y), 0.0008], material="mat_mat", contype=0, conaffinity=0)
    for gx in np.linspace(mat_x[0], mat_x[1], 5)[1:-1]:
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0012, (mat_y[1] - mat_y[0]) / 2, 0.0004],
                    pos=[gx, np.mean(mat_y), 0.0018], material="line_mat", contype=0, conaffinity=0)
    for gy in np.linspace(mat_y[0], mat_y[1], 7)[1:-1]:
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[(mat_x[1] - mat_x[0]) / 2, 0.0012, 0.0004],
                    pos=[np.mean(mat_x), gy, 0.0018], material="line_mat", contype=0, conaffinity=0)

    # ---- the two SO-101 arms ---------------------------------------------------------
    for arm in ARMS:
        arm_spec = _load_arm_spec()
        gripper = arm_spec.body("gripper")
        _add_finger_pads(arm_spec)
        # Tool-centre point between the finger tips (the model's gripperframe site).
        gripper.add_site(name="tcp", pos=[-0.0079, -0.0002, -0.0981], size=[0.004, 0, 0],
                         group=3, rgba=[1, 0, 0, 1])
        # Wrist camera on the fixed jaw, looking along the fingers (body -z axis).
        gripper.add_camera(name="wrist", pos=[-0.045, 0.0, -0.035],
                           quat=_quat_from_xyaxes(_xyaxes_lookat([-0.045, 0, -0.035], [-0.005, 0.0, -0.14],
                                                                 up=(-1.0, 0.0, 0.0))),
                           fovy=78.0)
        frame = wb.add_frame(pos=ARM_BASE[arm].tolist(), quat=[1, 0, 0, 0])
        frame.attach_body(arm_spec.body("base"), f"{arm}/", "")  # brings joints + actuators

    # ---- cameras -----------------------------------------------------------------------
    for name, (pos, tgt, fovy) in CAMERAS.items():
        wb.add_camera(name=name, pos=pos, quat=_quat_from_xyaxes(_xyaxes_lookat(pos, tgt)), fovy=fovy)

    # ---- objects: N_SLOTS free bodies; each carries the parts of every object type -------
    # Per episode the environment switches each slot to one type and colour (see env.set_layout);
    # all other parts are hidden (group 5) and collide with nothing.
    for name, rgb in FIXED_COLORS.items():
        spec.add_material(name=f"objfix_{name}", rgba=[*rgb, 1.0], specular=0.2, shininess=0.3)
    for k in range(N_SLOTS):
        spec.add_material(name=f"slot{k}_main", rgba=[0.5, 0.5, 0.5, 1.0], specular=0.3, shininess=0.4)
        body = wb.add_body(name=f"slot{k}", pos=[2.0 + 0.3 * k, 2.0, PARK_Z])
        body.add_freejoint(name=f"slot{k}")
        # inertial frame fixed at the body origin (MuJoCo keeps a body's collision bounding volumes
        # in that frame, so it must not change at runtime); mass/inertia are set per episode
        body.explicitinertial = True
        body.mass = 0.02
        body.ipos = [0.0, 0.0, 0.0]
        body.iquat = [1.0, 0.0, 0.0, 0.0]
        body.inertia = [4e-6, 4e-6, 4e-6]
        for tname, t in TYPES.items():
            for i, part in enumerate(t.parts):
                kw = dict(name=f"slot{k}/{tname}/{i}", type=_GEOM[part.kind], size=list(part.size) + [0] * (3 - len(part.size)),
                          pos=list(part.pos), quat=list(part_quat(part)),
                          material=f"slot{k}_main" if part.color == "main" else f"objfix_{part.color}",
                          contype=1, conaffinity=1, group=5, density=0.0,
                          condim=6 if t.rolls else 4,
                          friction=[1.2, 0.02, 0.004] if t.rolls else [1.2, 0.01, 0.001],
                          solref=[0.01, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])
                body.add_geom(**kw)

    # ---- markers for the UI: true targets (green) and model predictions ----------------
    marker_rgba = {"target_left": [0.1, 0.9, 0.3, 0.45], "target_right": [0.1, 0.9, 0.3, 0.45],
                   "pred_left": [0.2, 0.6, 1.0, 0.55], "pred_right": [1.0, 0.45, 0.1, 0.55]}
    for name, rgba in marker_rgba.items():
        body = wb.add_body(name=name, mocap=True, pos=[0, 0, PARK_Z])
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.012 if name.startswith("pred") else 0.018, 0, 0],
                      rgba=rgba, contype=0, conaffinity=0, group=MARKER_GROUP)

    if randomize_visuals:
        randomize_visual_spec(spec, rng)
    return spec


def randomize_visual_spec(spec: mujoco.MjSpec, rng: np.random.Generator) -> None:
    """Mild visual domain randomisation (table tint, light strength)."""
    tint = rng.uniform(-0.06, 0.06, size=3)
    base = np.array([0.80, 0.70, 0.56])
    spec.material("table_mat").rgba = [*np.clip(base + tint, 0, 1), 1.0]
    k = rng.uniform(0.85, 1.15)
    spec.light("key").diffuse = [0.55 * k] * 3



def _add_finger_pads(arm_spec: mujoco.MjSpec) -> None:
    """Replace the jaws' convex-hull collision with thin finger pads.

    MuJoCo collides meshes through their convex hulls, which fill the space between the
    curved fingers, so nothing fits in the grip. Box pads on the inner faces fix that.
    """
    pad = dict(type=mujoco.mjtGeom.mjGEOM_BOX, contype=1, conaffinity=1, condim=4,
               friction=[1.5, 0.02, 0.002], solref=[0.004, 1],
               solimp=[0.95, 0.99, 0.0005, 0.5, 2], group=3, rgba=[0.2, 0.2, 0.2, 1])
    for name in ("gripper", "moving_jaw_so101_v1"):
        for g in arm_spec.body(name).geoms:
            if g.contype or g.conaffinity:
                if name == "moving_jaw_so101_v1" or g.meshname != "sts3215_03a_v1":
                    g.contype, g.conaffinity = 0, 0
    # weaker gripper squeeze (~1.2 N m, ~18 N at the pads) - close to the real STS3215 gripper
    arm_spec.actuator("gripper").forcerange = [-1.2, 1.2]
    # fixed finger: inner face at x = -0.0079 in the gripper frame, tip at z = -0.104
    arm_spec.body("gripper").add_geom(name="pad_fixed", pos=[-0.0104, 0.0, -0.086],
                                      size=[0.0025, 0.008, 0.018], **pad)
    # moving finger: inner face at x = -0.0123 in the jaw frame, finger along -y
    arm_spec.body("moving_jaw_so101_v1").add_geom(name="pad_moving", pos=[-0.0098, -0.065, 0.019],
                                                 quat=[0.99281, 0, 0, -0.11971], size=[0.0025, 0.0175, 0.007], **pad)

class Handles:
    """Index lookups into a compiled model (joint qpos addresses, actuators, sites, mocap)."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.qpos_adr = {a: np.array([model.joint(f"{a}/{j}").qposadr[0] for j in JOINTS]) for a in ARMS}
        self.dof_adr = {a: np.array([model.joint(f"{a}/{j}").dofadr[0] for j in JOINTS]) for a in ARMS}
        self.act_ids = {a: np.array([model.actuator(f"{a}/{j}").id for j in JOINTS]) for a in ARMS}
        self.tcp_site = {a: model.site(f"{a}/tcp").id for a in ARMS}
        self.gripper_body = {a: model.body(f"{a}/gripper").id for a in ARMS}
        self.pads = {a: (model.geom(f"{a}/pad_fixed").id, model.geom(f"{a}/pad_moving").id) for a in ARMS}
        self.cam = {"global": model.camera("global").id, "display": model.camera("display").id,
                    "left": model.camera("left/wrist").id, "right": model.camera("right/wrist").id}
        self.slot_qpos = [model.joint(f"slot{k}").qposadr[0] for k in range(N_SLOTS)]
        self.slot_dof = [model.joint(f"slot{k}").dofadr[0] for k in range(N_SLOTS)]
        self.slot_body = [model.body(f"slot{k}").id for k in range(N_SLOTS)]
        self.slot_mat = [model.material(f"slot{k}_main").id for k in range(N_SLOTS)]
        # slot -> type -> (geom ids of the colliding parts, geom ids of all parts)
        self.slot_geoms = [{tname: (np.array([model.geom(f"slot{k}/{tname}/{i}").id for i, p in enumerate(t.parts)
                                              if p.collide], int),
                                    np.array([model.geom(f"slot{k}/{tname}/{i}").id for i in range(len(t.parts))], int))
                            for tname, t in TYPES.items()} for k in range(N_SLOTS)]
        self.slot_all_geoms = [np.where(model.geom_bodyid == self.slot_body[k])[0] for k in range(N_SLOTS)]
        self.marker_mocap = {n: model.body(n).mocapid[0]
                             for n in ("target_left", "target_right", "pred_left", "pred_right")}
        lo = {a: model.jnt_range[[model.joint(f"{a}/{j}").id for j in JOINTS], 0] for a in ARMS}
        hi = {a: model.jnt_range[[model.joint(f"{a}/{j}").id for j in JOINTS], 1] for a in ARMS}
        self.q_lo, self.q_hi = lo, hi
        arm_body_ids = {a: set() for a in ARMS}
        for b in range(model.nbody):
            name = model.body(b).name
            for a in ARMS:
                if name.startswith(f"{a}/"):
                    arm_body_ids[a].add(b)
        self.arm_body_ids = arm_body_ids


def build_model(randomize_visuals: bool = False, rng: np.random.Generator | None = None) -> mujoco.MjModel:
    return build_spec(randomize_visuals, rng).compile()


if __name__ == "__main__":
    m = build_model()
    print(m.nbody, m.njnt, m.nu, m.ncam, m.nmocap)
