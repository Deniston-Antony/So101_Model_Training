"""The real-world teacher's eyes: find the coloured objects on the table with the overview camera.

In simulation the teacher reads object positions from the physics engine. On a real table it
has to see them. The objects are plain, strongly coloured shapes on a light mat, so a classic
pipeline is enough and needs no training:

  1. classify every pixel by colour (chromaticity distance to the six object colours),
  2. group pixels into blobs (connected components),
  3. cast each blob pixel's camera ray onto the table plane (camera calibrated once),
  4. centre = mean of the projected points, yaw = principal axis of the footprint (cubes).

Pure NumPy, so it runs anywhere. Accuracy in simulation is checked by tests/test_perception.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..sim.scene import COLORS

OBJECT_TOP_Z = 0.03   # rays are intersected with a plane between the object's base and top


@dataclass
class CameraModel:
    """Pinhole camera: pixel (u right, v down) <-> world rays."""
    fx: float
    fy: float
    cx: float
    cy: float
    R: np.ndarray       # (3, 3) world-from-camera rotation; camera looks along -z, x right, y up (OpenGL)
    pos: np.ndarray     # (3,) camera centre in world coordinates

    @staticmethod
    def from_fovy(width: int, height: int, fovy_deg: float, pos, R) -> "CameraModel":
        f = 0.5 * height / np.tan(np.radians(fovy_deg) / 2)
        return CameraModel(f, f, (width - 1) / 2, (height - 1) / 2, np.asarray(R, float), np.asarray(pos, float))

    @staticmethod
    def from_mujoco(model, data, cam_id: int, width: int, height: int) -> "CameraModel":
        R = data.cam_xmat[cam_id].reshape(3, 3).copy()
        return CameraModel.from_fovy(width, height, float(model.cam_fovy[cam_id]), data.cam_xpos[cam_id].copy(), R)

    def to_dict(self) -> dict:
        return dict(fx=self.fx, fy=self.fy, cx=self.cx, cy=self.cy, R=self.R.tolist(), pos=self.pos.tolist())

    @staticmethod
    def from_dict(d: dict) -> "CameraModel":
        return CameraModel(d["fx"], d["fy"], d["cx"], d["cy"], np.array(d["R"]), np.array(d["pos"]))

    def rays(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        d_cam = np.stack([(u - self.cx) / self.fx, -(v - self.cy) / self.fy, -np.ones_like(u, float)], -1)
        d = d_cam @ self.R.T
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    def to_plane(self, u, v, z: float) -> np.ndarray:
        d = self.rays(np.asarray(u, float), np.asarray(v, float))
        t = (z - self.pos[2]) / d[..., 2]
        return self.pos + d * t[..., None]

    def project(self, p: np.ndarray) -> np.ndarray:
        """World points (..., 3) -> pixels (..., 2)."""
        pc = (np.asarray(p, float) - self.pos) @ self.R
        return np.stack([self.cx + self.fx * pc[..., 0] / -pc[..., 2], self.cy - self.fy * pc[..., 1] / -pc[..., 2]], -1)


@dataclass
class Detection:
    color: str
    pos: np.ndarray     # (3,) estimated centre on the table (z = OBJECT_HALF_HEIGHT)
    yaw: float          # footprint orientation, modulo 90 degrees
    pixels: int
    footprint: float    # area of the projected blob (m^2) - helps tell balls from cubes


def _min_box_yaw(p: np.ndarray) -> tuple[float, float]:
    """Orientation of the smallest enclosing rectangle (cube edges), modulo 90 degrees, and its area."""
    best = (0.0, np.inf)
    for a in np.radians(np.arange(0.0, 90.0, 2.0)):
        c, s = np.cos(a), np.sin(a)
        x = p[:, 0] * c + p[:, 1] * s
        y = -p[:, 0] * s + p[:, 1] * c
        area = (np.percentile(x, 97) - np.percentile(x, 3)) * (np.percentile(y, 97) - np.percentile(y, 3))
        if area < best[1]:
            best = (a, area)
    yaw = (best[0] + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return float(yaw), float(best[1])


def CENTRE_BIAS(cam: "CameraModel", c: np.ndarray) -> np.ndarray:
    """Blobs include the faces turned to the camera, which pulls the centre towards it.
    Shift back along the camera's viewing direction (gain measured in simulation)."""
    v = c - cam.pos[:2]
    n = np.linalg.norm(v)
    return np.zeros(2) if n < 1e-6 else v / n * BIAS_GAIN


BIAS_GAIN = 0.0078  # metres, measured in simulation (tests/test_perception.py)


def _chroma(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = img.astype(np.float32) / 255.0
    s = x.sum(-1, keepdims=True) + 1e-6
    mx, mn = x.max(-1), x.min(-1)
    sat = (mx - mn) / (mx + 1e-6)
    return x / s, sat, mx


def classify(img: np.ndarray, colors: dict = COLORS, min_sat: float = 0.45, max_dist: float = 0.09) -> np.ndarray:
    """Per-pixel colour index (-1 = background)."""
    ch, sat, val = _chroma(img)
    names = list(colors)
    ref = np.array([np.array(colors[c]) / sum(colors[c]) for c in names], np.float32)
    d = np.linalg.norm(ch[..., None, :] - ref[None, None], axis=-1)
    idx = d.argmin(-1)
    ok = (d.min(-1) < max_dist) & (sat > min_sat) & (val > 0.12)
    return np.where(ok, idx, -1)


def _components(mask: np.ndarray, min_pixels: int) -> list[np.ndarray]:
    """4-connected components of a boolean mask (iterative flood fill, NumPy only)."""
    h, w = mask.shape
    seen = np.zeros_like(mask, bool)
    out = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if seen[y0, x0]:
            continue
        stack = [(y0, x0)]
        seen[y0, x0] = True
        pts = []
        while stack:
            y, x = stack.pop()
            pts.append((y, x))
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True
                    stack.append((yy, xx))
        if len(pts) >= min_pixels:
            out.append(np.array(pts))
    return out


def detect(img: np.ndarray, cam: CameraModel, colors: dict = COLORS, min_pixels: int = 12,
           plane_z: float = OBJECT_TOP_Z, heights: dict | None = None) -> list[Detection]:
    """All coloured objects visible in `img` (H, W, 3 uint8), largest blob per colour first.
    heights: object height per colour (metres; default 4 cm). Pixels are intersected with a plane at
    3/4 of the object's height, and the pull of the side faces towards the camera is corrected in
    proportion to the height."""
    lab = classify(img, colors)
    names = list(colors)
    out = []
    for ci, name in enumerate(names):
        h = (heights or {}).get(name)
        pz = plane_z if h is None else 0.75 * h
        k = 1.0 if h is None else h / 0.04
        for blob in _components(lab == ci, min_pixels):
            v, u = blob[:, 0].astype(float), blob[:, 1].astype(float)
            pts = cam.to_plane(u, v, pz)[:, :2]
            c = pts.mean(0)
            # footprint orientation: the blob mixes top + side faces; its principal axes still follow
            # the object's edges well enough for a grasp (fingers tolerate ~15 degrees)
            yaw, area = _min_box_yaw(pts - c)
            c = c + k * CENTRE_BIAS(cam, c)
            out.append(Detection(name, np.array([c[0], c[1], 0.02 if h is None else h / 2]), yaw, len(pts), area))
    out.sort(key=lambda d: -d.pixels)
    return out


def detect_by_color(img: np.ndarray, cam: CameraModel, **kw) -> dict[str, Detection]:
    """One detection per colour (the largest blob): real-world self-training uses one object per colour."""
    res = {}
    for d in detect(img, cam, **kw):
        res.setdefault(d.color, d)
    return res


# ----------------------------------------------------------------------------- camera calibration
# Reference points on the work mat (world x, y, z = 0): its corners and the middle of its edges.
def mat_reference_points() -> dict[str, np.ndarray]:
    from ..sim.scene import MAT_X, MAT_Y
    x0, x1 = MAT_X
    y0, y1 = MAT_Y
    return {
        "near-left corner of the mat": np.array([x0, y1, 0.0]),
        "near-right corner of the mat": np.array([x0, y0, 0.0]),
        "far-left corner of the mat": np.array([x1, y1, 0.0]),
        "far-right corner of the mat": np.array([x1, y0, 0.0]),
        "middle of the near edge": np.array([x0, 0.0, 0.0]),
        "middle of the far edge": np.array([x1, 0.0, 0.0]),
    }


def _rotvec_to_R(w: np.ndarray) -> np.ndarray:
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _R_to_rotvec(R: np.ndarray) -> np.ndarray:
    th = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if th < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th


def fit_camera(world: np.ndarray, pixels: np.ndarray, width: int, height: int,
               init: CameraModel | None = None, iters: int = 60) -> tuple[CameraModel, float]:
    """Camera pose + focal length from >= 5 known table points clicked in the image
    (Levenberg-Marquardt on the reprojection error). Returns (camera, RMS error in pixels)."""
    from ..sim.scene import CAMERAS
    world, pixels = np.asarray(world, float), np.asarray(pixels, float)
    if init is None:  # start from where the overview camera is meant to be mounted
        pos, tgt, fovy = CAMERAS["global"]
        pos, tgt = np.array(pos, float), np.array(tgt, float)
        z = pos - tgt
        z /= np.linalg.norm(z)
        x = np.cross([0, 0, 1.0], z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        init = CameraModel.from_fovy(width, height, fovy, pos, np.stack([x, y, z], 1))
    p = np.r_[_R_to_rotvec(init.R), init.pos, np.log(init.fx)]

    def model(p):
        f = float(np.exp(p[6]))
        return CameraModel(f, f, (width - 1) / 2, (height - 1) / 2, _rotvec_to_R(p[:3]), p[3:6])

    def resid(p):
        return (model(p).project(world) - pixels).ravel()

    lam = 1e-2
    r = resid(p)
    for _ in range(iters):
        J = np.zeros((r.size, 7))
        for j in range(7):
            dp = np.zeros(7)
            dp[j] = 1e-6
            J[:, j] = (resid(p + dp) - r) / 1e-6
        A = J.T @ J
        step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -J.T @ r)
        r_new = resid(p + step)
        if r_new @ r_new < r @ r:
            p, r, lam = p + step, r_new, lam * 0.3
        else:
            lam *= 10
        if np.linalg.norm(step) < 1e-10:
            break
    return model(p), float(np.sqrt(np.mean(r.reshape(-1, 2) ** 2) * 2))
