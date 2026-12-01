"""Object catalogue: simple shapes plus realistic everyday objects, at real-world sizes that fit
the SO-101 gripper (it opens to ~9 cm).

Each object type is built from MuJoCo primitives. Its frame origin is the grasp centre: the
middle of the object, so `bottom = centre z - half_h` and a two-finger grasp closes across
`half_w` (measured along the type's closing axis `grasp_axis`, in the object's own frame).

The scene has a few object *slots* (free bodies). Every slot carries the parts of every type,
and per episode each slot is switched to one type and one colour (collision on, visible, mass
and inertia set); unused parts are hidden and collide with nothing. So a new object type costs
geometry only, not simulation speed.

Symmetry of the grasp: 0 = round (any closing direction works), 2 = close across the narrow side
(two directions, 180 deg apart), 4 = square cross-section (four directions, 90 deg apart).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# colours that name objects (hue stays true under appearance randomisation)
COLORS = {
    "red": (0.86, 0.10, 0.09),
    "green": (0.10, 0.62, 0.18),
    "blue": (0.10, 0.30, 0.92),
    "yellow": (0.96, 0.84, 0.08),
    "purple": (0.55, 0.18, 0.78),
    "orange": (1.00, 0.48, 0.02),
}
# fixed colours of secondary parts (stems, caps, scrub layers, ...)
FIXED_COLORS = {
    "brown": (0.36, 0.22, 0.10),
    "white": (0.93, 0.93, 0.90),
    "darkgreen": (0.07, 0.30, 0.12),
    "leaf": (0.22, 0.58, 0.16),
    "grey": (0.55, 0.56, 0.58),
}
ALL = tuple(COLORS)


@dataclass(frozen=True)
class Part:
    kind: str                       # box | sphere | capsule | cylinder | ellipsoid
    size: tuple                     # MuJoCo geom size
    pos: tuple = (0.0, 0.0, 0.0)    # in the object frame
    euler: tuple = (0.0, 0.0, 0.0)  # rotations (rad) about the object's x, then y, then z axis
    color: str = "main"             # "main" = the object's named colour, else a FIXED_COLORS key
    collide: bool = True


@dataclass(frozen=True)
class ObjectType:
    name: str
    parts: tuple
    colors: tuple = ALL
    half_h: float = 0.02            # centre -> bottom (= top) distance
    half_w: float = 0.02            # half width across the closing axis at the grasp
    symmetry: int = 0               # 0 round | 2 narrow side | 4 square
    grasp_axis: float = 0.0         # closing direction in the object frame (symmetry 2/4)
    density: float = 300.0          # kg/m^3 of the colliding parts
    rolls: bool = False             # ball-like: rolling friction, never pushed
    pushable: bool = False
    stackable: bool = False         # can be put on top of a base
    stack_base: bool = False        # flat, stable top
    yaw_range: float = np.pi        # initial yaw drawn from [-yaw_range, yaw_range]
    footprint: float = 0.03         # horizontal radius used to space objects apart (computed)
    extra: dict = field(default_factory=dict)


def _cup_parts(r=0.0275, h=0.035, n=12, t=0.0016):
    """Open paper cup: 12 wall panels standing on a bottom disc (only the disc touches the table)."""
    parts = []
    for k in range(n):
        a = 2 * np.pi * k / n
        parts.append(Part("box", (t, np.pi * r / n * 1.04, h - 0.001), (r * np.cos(a), r * np.sin(a), 0.001),
                          (0.0, 0.0, a)))
    parts.append(Part("cylinder", (r, 0.002, 0), (0.0, 0.0, -h + 0.002)))
    return tuple(parts)


def _banana_parts(R=0.13, half_angle=0.66, r=0.0165, n=4):
    """Lying banana: capsules along a horizontal arc, middle of the arc at the origin; the ends
    curve towards -y. Brown tips."""
    th = np.linspace(-half_angle, half_angle, n + 1)
    pts = np.stack([R * np.sin(th), R * np.cos(th) - R], 1)
    parts = []
    for i in range(n):
        p0, p1 = pts[i], pts[i + 1]
        mid = (p0 + p1) / 2
        d = p1 - p0
        L = np.linalg.norm(d)
        yaw = np.arctan2(d[1], d[0])
        rr = r * (0.92 if i in (0, n - 1) else 1.0)
        parts.append(Part("capsule", (rr, L / 2, 0), (mid[0], mid[1], 0.0), (0.0, np.pi / 2, yaw)))
    for p, s in ((pts[0], -1), (pts[-1], 1)):
        parts.append(Part("sphere", (0.007, 0, 0), (p[0] + s * 0.006, p[1], 0.0), color="brown", collide=False))
    return tuple(parts)


def _lego_parts(hx=0.032, hy=0.016, hz=0.0095):
    """Toy brick (2x4): the block collides, the studs on top are visual."""
    parts = [Part("box", (hx, hy, hz))]
    for i in range(4):
        for j in range(2):
            parts.append(Part("cylinder", (0.0048, 0.0016, 0), (-hx + hx / 4 * (2 * i + 1), -hy + hy / 2 * (2 * j + 1),
                                                                  hz + 0.0016), collide=False))
    return tuple(parts)


TYPES: dict[str, ObjectType] = {}


def _add(t: ObjectType) -> None:
    TYPES[t.name] = t


# ---- simple shapes (as before) ------------------------------------------------------------
_add(ObjectType("cube", (Part("box", (0.02, 0.02, 0.02)),), half_h=0.02, half_w=0.02, symmetry=4,
                pushable=True, stackable=True, stack_base=True, yaw_range=np.pi / 4))
_add(ObjectType("ball", (Part("sphere", (0.02, 0, 0)),), half_h=0.02, half_w=0.02, rolls=True))
_add(ObjectType("cylinder", (Part("cylinder", (0.018, 0.025, 0)),), half_h=0.025, half_w=0.018,
                pushable=True, stackable=True))
# ---- everyday objects ---------------------------------------------------------------------
_add(ObjectType("apple", (Part("ellipsoid", (0.031, 0.031, 0.028)),
                          Part("capsule", (0.0022, 0.006, 0), (0.0, 0.0, 0.031), color="brown", collide=False),
                          Part("ellipsoid", (0.009, 0.004, 0.0015), (0.007, 0.0, 0.031), (0.0, -0.4, 0.0),
                               color="leaf", collide=False)),
                colors=("red", "green", "yellow"), half_h=0.028, half_w=0.031, density=650.0, rolls=True))
_add(ObjectType("lemon", (Part("ellipsoid", (0.034, 0.0255, 0.0255)),
                          Part("ellipsoid", (0.006, 0.006, 0.006), (0.033, 0.0, 0.0), color="main", collide=False),
                          Part("ellipsoid", (0.005, 0.005, 0.005), (-0.033, 0.0, 0.0), color="main", collide=False)),
                colors=("yellow", "green"), half_h=0.0255, half_w=0.0255, symmetry=2, grasp_axis=np.pi / 2,
                density=600.0, rolls=True, yaw_range=np.pi / 2))
_add(ObjectType("banana", _banana_parts(), colors=("yellow", "green"), half_h=0.0165, half_w=0.0165, symmetry=2,
                grasp_axis=np.pi / 2, density=550.0, rolls=True))
_add(ObjectType("marker", (Part("capsule", (0.0085, 0.052, 0), (0.0, 0.0, 0.0), (0.0, np.pi / 2, 0.0), color="white"),
                           Part("cylinder", (0.0089, 0.017, 0), (0.044, 0.0, 0.0), (0.0, np.pi / 2, 0.0)),
                           Part("cylinder", (0.0089, 0.004, 0), (-0.056, 0.0, 0.0), (0.0, np.pi / 2, 0.0),
                                collide=False)),
                half_h=0.0089, half_w=0.0085, symmetry=2, grasp_axis=np.pi / 2, density=700.0, rolls=True))
_add(ObjectType("bottle", (Part("cylinder", (0.023, 0.028, 0), (0.0, 0.0, -0.0098)),
                           Part("ellipsoid", (0.023, 0.023, 0.011), (0.0, 0.0, 0.0182)),
                           Part("cylinder", (0.0095, 0.006, 0), (0.0, 0.0, 0.0296)),
                           Part("cylinder", (0.0115, 0.0042, 0), (0.0, 0.0, 0.0338), color="white")),
                half_h=0.038, half_w=0.023, density=420.0))
_add(ObjectType("cup", _cup_parts(), half_h=0.035, half_w=0.029, density=700.0))
_add(ObjectType("sponge", (Part("box", (0.045, 0.030, 0.012), (0.0, 0.0, 0.004)),
                           Part("box", (0.045, 0.030, 0.004), (0.0, 0.0, -0.012), color="darkgreen")),
                half_h=0.016, half_w=0.030, symmetry=2, grasp_axis=np.pi / 2, density=120.0, pushable=True,
                stack_base=True, yaw_range=np.pi / 2))
_add(ObjectType("lego", _lego_parts(), half_h=0.0095, half_w=0.016, symmetry=2, grasp_axis=np.pi / 2,
                density=500.0, pushable=True, stackable=True, yaw_range=np.pi / 2))

OBJECT_TYPES = tuple(TYPES)
SIMPLE_TYPES = ("cube", "ball", "cylinder")
# types whose visible surface is (almost) all in the named colour: what a colour-blob detector
# (real/perception.py, used for real-world self-training) can localise. A marker is mostly white.
BLOB_TYPES = tuple(t for t in TYPES if t != "marker")


# ---- geometry helpers ----------------------------------------------------------------------
def _euler_mat(e) -> np.ndarray:
    ax, ay, az = e
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx  # rotate about world x, then world y, then world z (extrinsic)


def part_quat(p: Part) -> np.ndarray:
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, _euler_mat(p.euler).reshape(-1))
    return q


def support(p: Part, n: np.ndarray) -> float:
    """Extent of a part along unit direction n (object frame), from the object origin."""
    R = _euler_mat(p.euler)
    c = np.asarray(p.pos, float) @ n
    nl = R.T @ n  # direction in the part frame
    s = p.size
    if p.kind == "sphere":
        return c + s[0]
    if p.kind == "box":
        return c + float(np.abs(nl * np.asarray(s[:3])).sum())
    if p.kind == "ellipsoid":
        return c + float(np.sqrt(((nl * np.asarray(s[:3])) ** 2).sum()))
    if p.kind == "capsule":
        return c + s[0] + s[1] * abs(nl[2])
    if p.kind == "cylinder":
        return c + s[0] * float(np.sqrt(max(0.0, 1 - nl[2] ** 2))) + s[1] * abs(nl[2])
    raise ValueError(p.kind)


def extent(t: ObjectType, n) -> float:
    n = np.asarray(n, float)
    n = n / np.linalg.norm(n)
    return max(support(p, n) for p in t.parts if p.collide)


def footprint(t: ObjectType) -> float:
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    return max(extent(t, [np.cos(x), np.sin(x), 0.0]) for x in a)


def grasp_dz(half_h: float) -> float:
    """TCP height above the object's bottom when the fingers close: low enough to hold the widest
    part, high enough that the fingertips stay above the support and the palm clears the top."""
    return float(max(np.clip(half_h - 0.008, 0.008, 0.032), 2 * half_h - 0.038))


# fill in the computed footprints
for _k, _t in list(TYPES.items()):
    object.__setattr__(_t, "footprint", round(footprint(_t), 4))


def check_catalog() -> list[str]:
    """Sanity checks used by the tests: declared sizes match the geometry."""
    problems = []
    for t in TYPES.values():
        up, down = extent(t, [0, 0, 1]), extent(t, [0, 0, -1])
        if abs(up - t.half_h) > 1.5e-3 or abs(down - t.half_h) > 1.5e-3:
            problems.append(f"{t.name}: half_h {t.half_h} but extent up {up:.4f} down {down:.4f}")
        if 2 * t.half_w > 0.066:
            problems.append(f"{t.name}: too wide for the gripper ({2 * t.half_w:.3f} m)")
    return problems


def type_of(name: str) -> ObjectType:
    """'red_apple' -> TYPES['apple']"""
    return TYPES[name.split("_", 1)[1]]


def object_names() -> list[str]:
    return [f"{c}_{t.name}" for t in TYPES.values() for c in t.colors]


def grasp_yaw_features(t: ObjectType | None, yaw: float) -> np.ndarray:
    """(sin 4psi, cos 4psi, sin 2psi, cos 2psi) of the closing axis psi; zeros for round objects."""
    out = np.zeros(4)
    if t is None or t.symmetry == 0:
        return out
    psi = yaw + t.grasp_axis
    if t.symmetry == 4:
        out[:2] = np.sin(4 * psi), np.cos(4 * psi)
    else:
        out[2:] = np.sin(2 * psi), np.cos(2 * psi)
    return out


def decode_grasp_yaw(f: np.ndarray) -> tuple[int, float]:
    """Inverse of grasp_yaw_features for predictions: (symmetry, closing-axis angle)."""
    f = np.asarray(f, float)
    n4, n2 = np.hypot(f[0], f[1]), np.hypot(f[2], f[3])
    if max(n4, n2) < 0.5:
        return 0, 0.0
    if n2 >= n4:
        return 2, float(np.arctan2(f[2], f[3]) / 2)
    return 4, float(np.arctan2(f[0], f[1]) / 4)


_MASS_CACHE: dict = {}


def mass_properties(tname: str) -> dict:
    """Mass, centre of mass, principal inertia and its frame for one object type (from its
    colliding parts and density), computed once by compiling the type on its own."""
    if tname not in _MASS_CACHE:
        import mujoco
        from .scene import _GEOM
        t = TYPES[tname]
        spec = mujoco.MjSpec()
        body = spec.worldbody.add_body(name="o")
        body.add_freejoint()
        for p in t.parts:
            if p.collide:
                body.add_geom(type=_GEOM[p.kind], size=list(p.size) + [0] * (3 - len(p.size)), pos=list(p.pos),
                              quat=list(part_quat(p)), density=t.density)
        m = spec.compile()
        b = m.body("o").id
        mass, c = float(m.body_mass[b]), m.body_ipos[b].copy()
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.body_iquat[b])
        R = R.reshape(3, 3)
        # inertia about the object origin (the slot body's fixed inertial frame): parallel-axis theorem;
        # the off-diagonal terms vanish for these mirror-symmetric shapes, so the diagonal is kept
        I = R @ np.diag(m.body_inertia[b]) @ R.T + mass * (c @ c * np.eye(3) - np.outer(c, c))
        _MASS_CACHE[tname] = dict(mass=mass, com=c, inertia=np.diag(I).copy(),
                                  off_diag=float(np.abs(I - np.diag(np.diag(I))).max()))
    return _MASS_CACHE[tname]
