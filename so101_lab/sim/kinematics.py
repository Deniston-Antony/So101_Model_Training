"""Kinematics for one SO-101 arm inside the bimanual model.

Forward kinematics runs MuJoCo on a private MjData so it never disturbs the simulation.

Inverse kinematics is closed-form. The SO-101 is a vertical pan joint followed by three
pitch joints with parallel axes (shoulder_lift, elbow_flex, wrist_flex) and a wrist roll.
With the approach pitch fixed (pitch below horizontal = lift + elbow + wrist) and the roll
given, the problem splits into:
  1. the pan angle, from the target azimuth and the (roll-dependent) sideways offset of the TCP,
  2. the wrist point = target minus the rotated wrist->TCP vector,
  3. a 2-link planar problem (law of cosines) for lift and elbow; wrist = pitch - lift - elbow.
`solve` evaluates every approach pitch from straight down (90 deg) to slightly upward
(-15 deg) in 1 deg steps at once (vectorised), keeps the solutions inside the joint limits with
every link above the table, and returns the most downward-pointing one, checked with MuJoCo.
It is ~50x faster than the damped-Newton search it replaces (kept as `solve_newton`).
All geometry is measured from the compiled MuJoCo model, so the model stays the only source.
"""
from __future__ import annotations

import mujoco
import numpy as np

from .scene import ARM_BASE, ARMS, Handles

SHOULDER_X = 0.0388         # pan axis offset from the base origin (from the model)
DOWN = np.array([0.0, 0.0, -1.0])
PITCH_GRID = np.radians(np.arange(90.0, -15.5, -1.0))  # candidate approach pitches, most downward first


def pointing_pitch(u: np.ndarray) -> float:
    """Angle of the pointing vector below the horizontal (pi/2 = straight down)."""
    return float(np.arctan2(-u[2], np.hypot(u[0], u[1])))


def _ry(theta, v):
    """Rotate (x, z) vectors about the +y axis (the pitch joints' axis). theta (..., ), v (..., 2)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([v[..., 0] * c + v[..., 1] * s, -v[..., 0] * s + v[..., 1] * c], -1)


def _rot_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


class _ArmGeometry:
    """The arm at q = 0 expressed in its pan frame: x forward, y left, z up (world z),
    origin on the pan axis. Measured once from MuJoCo."""

    def __init__(self, m: mujoco.MjModel, h: Handles, arm: str):
        d = mujoco.MjData(m)
        d.qpos[h.qpos_adr[arm]] = 0.0
        mujoco.mj_kinematics(m, d)
        jid = [m.joint(f"{arm}/{j}").id for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex",
                                                   "wrist_roll")]
        pan = d.xanchor[jid[0]].copy()
        self.origin = np.array([pan[0], pan[1], 0.0])     # world point on the pan axis (z kept as world z)
        for k in (1, 2, 3):
            ax = d.xaxis[jid[k]]
            assert abs(ax[1] - 1.0) < 1e-6, "pitch joints must be parallel to +y at q=0"
        loc = lambda p: np.asarray(p, float) - self.origin  # noqa: E731  (pan frame == world axes at q=0)
        self.A1 = loc(d.xanchor[jid[1]])
        A2 = loc(d.xanchor[jid[2]])
        self.A3 = loc(d.xanchor[jid[3]])
        assert abs(A2[1] - self.A1[1]) < 1e-6 and abs(self.A3[1] - A2[1]) < 1e-6, "pitch joints must share a plane"
        self.a = (A2 - self.A1)[[0, 2]]
        self.b = (self.A3 - A2)[[0, 2]]
        self.la, self.lb = np.linalg.norm(self.a), np.linalg.norm(self.b)
        self.gamma = np.arctan2(self.a[0] * self.b[1] - self.a[1] * self.b[0], self.a @ self.b)
        self.roll_pt = loc(d.xanchor[jid[4]]) - self.A3          # roll axis point, relative to the wrist anchor
        self.roll_axis = d.xaxis[jid[4]].copy()
        self.tcp0 = loc(d.site_xpos[h.tcp_site[arm]]) - self.A3   # wrist anchor -> TCP at q = 0
        self.grip0 = loc(d.xpos[m.body(f"{arm}/gripper").id]) - self.A3
        self.jaw0 = loc(d.xpos[m.body(f"{arm}/moving_jaw_so101_v1").id]) - self.A3
        self.lift_y = self.A1[1]                                  # sideways offset of the pitch plane

    def rolled(self, v0: np.ndarray, roll: float) -> np.ndarray:
        """Wrist-anchor-relative vector of a point on the gripper after rolling by `roll`."""
        if roll == 0.0:
            return v0
        return self.roll_pt + _rot_axis(self.roll_axis, roll) @ (v0 - self.roll_pt)


class ArmKinematics:
    def __init__(self, model: mujoco.MjModel, handles: Handles):
        self.m = model
        self.h = handles
        self.d = mujoco.MjData(model)
        self._jp = np.zeros((3, model.nv))
        self._jr = np.zeros((3, model.nv))
        self.geo = {a: _ArmGeometry(model, handles, a) for a in ARMS}

    # ------------------------------------------------------------------ forward
    def fk(self, arm: str, q_arm: np.ndarray):
        """TCP position (world) and pointing direction for the arm's joint vector (6,)."""
        self.d.qpos[self.h.qpos_adr[arm]] = q_arm
        mujoco.mj_kinematics(self.m, self.d)
        sid = self.h.tcp_site[arm]
        return self.d.site_xpos[sid].copy(), -self.d.site_xmat[sid].reshape(3, 3)[:, 2].copy()

    def min_link_height(self, arm: str) -> float:
        """Lowest body origin of the arm above the table after the last fk call (base excluded)."""
        ids = sorted(self.h.arm_body_ids[arm])[1:]
        return float(self.d.xpos[ids, 2].min())

    def pan_for(self, arm: str, target: np.ndarray) -> float:
        rel = target - ARM_BASE[arm]
        return float(-np.arctan2(rel[1], rel[0] - SHOULDER_X))

    # ------------------------------------------------------------------ inverse (closed form)
    def solve(self, arm: str, target: np.ndarray, q_seed: np.ndarray | None = None,
              tol: float = 2e-3, min_link_z: float = 0.015, roll: float | None = None):
        """Most downward-pointing exact solution for the TCP at `target`.

        roll: wrist roll to solve with (default: the seed's roll, 0 without a seed). The returned
        q carries that roll and the seed's gripper angle. Returns (q (6,), pos_err, pitch_deg) or
        (None, inf, nan) when unreachable.
        """
        g = self.geo[arm]
        seed = np.zeros(6) if q_seed is None else np.asarray(q_seed, float)
        rho = float(seed[4] if roll is None else roll)
        lo, hi = self.h.q_lo[arm], self.h.q_hi[arm]
        target = np.asarray(target, float)
        t = target - g.origin
        c = g.rolled(g.tcp0, rho)                       # wrist anchor -> TCP (pitch 0)
        e = g.lift_y + c[1]                             # sideways offset of the TCP from the pan axis
        R2 = t[0] ** 2 + t[1] ** 2
        if R2 <= e * e:
            return None, np.inf, float("nan")
        r = np.sqrt(R2 - e * e)
        q0 = np.arctan2(e, r) - np.arctan2(t[1], t[0])   # pan (positive turns towards -y)
        q0 = (q0 + np.pi) % (2 * np.pi) - np.pi
        if not (lo[0] - 1e-9 <= q0 <= hi[0] + 1e-9):
            return None, np.inf, float("nan")
        phi = PITCH_GRID
        v = _ry(phi, np.broadcast_to(c[[0, 2]], (len(phi), 2)))        # (K, 2) wrist -> TCP
        W = np.array([r, t[2]]) - v                                     # wrist anchor (x, z)
        D = W - g.A1[[0, 2]]
        kappa = (np.einsum("ki,ki->k", D, D) - g.la ** 2 - g.lb ** 2) / (2 * g.la * g.lb)
        ok = np.abs(kappa) <= 1.0
        acos = np.arccos(np.clip(kappa, -1.0, 1.0))
        cands = []
        for sgn in (1.0, -1.0):
            q2 = g.gamma + sgn * acos
            q2 = (q2 + np.pi) % (2 * np.pi) - np.pi
            vv = g.a + _ry(q2, np.broadcast_to(g.b, (len(phi), 2)))
            q1 = np.arctan2(vv[:, 1], vv[:, 0]) - np.arctan2(D[:, 1], D[:, 0])
            q1 = (q1 + np.pi) % (2 * np.pi) - np.pi
            q3 = phi - q1 - q2
            good = ok & (q1 >= lo[1] - 1e-9) & (q1 <= hi[1] + 1e-9) & (q2 >= lo[2] - 1e-9) & \
                (q2 <= hi[2] + 1e-9) & (q3 >= lo[3] - 1e-9) & (q3 <= hi[3] + 1e-9)
            if min_link_z > -0.5:
                # body origins of lower arm (elbow), wrist, gripper and moving jaw above the table
                z_elbow = g.A1[2] + _ry(q1, np.broadcast_to(g.a, (len(phi), 2)))[:, 1]
                z_wrist = W[:, 1]
                z_grip = W[:, 1] + _ry(phi, np.broadcast_to(g.grip0[[0, 2]], (len(phi), 2)))[:, 1]
                jaw = g.rolled(g.jaw0, rho)
                z_jaw = W[:, 1] + _ry(phi, np.broadcast_to(jaw[[0, 2]], (len(phi), 2)))[:, 1]
                zmin = np.minimum(np.minimum(z_elbow, z_wrist), np.minimum(z_grip, z_jaw))
                good &= zmin >= min_link_z
            cands.append((q1, q2, q3, good))
        ref = seed if q_seed is not None else None
        for k in range(len(phi)):
            opts = [(q1[k], q2[k], q3[k]) for q1, q2, q3, good in cands if good[k]]
            if not opts:
                continue
            if len(opts) == 2 and ref is not None:
                opts.sort(key=lambda o: abs(o[0] - ref[1]) + abs(o[1] - ref[2]) + abs(o[2] - ref[3]))
            for q1k, q2k, q3k in opts:
                q = np.array([q0, q1k, q2k, q3k, rho, seed[5]])
                pos, u = self.fk(arm, q)                 # exactness check with the real model
                err = float(np.linalg.norm(target - pos))
                if err < tol and (min_link_z <= -0.5 or self.min_link_height(arm) >= min_link_z):
                    return q, err, float(np.degrees(pointing_pitch(u)))
        return None, np.inf, float("nan")

    # ------------------------------------------------------------------ inverse (old numeric search)
    def _solve_pitch(self, arm, target, pitch, q, iters=30):
        lo, hi = self.h.q_lo[arm], self.h.q_hi[arm]
        dof = self.h.dof_adr[arm]
        sid = self.h.tcp_site[arm]
        q = q.copy()
        for it in range(iters):
            q[3] = pitch - q[1] - q[2]
            self.d.qpos[self.h.qpos_adr[arm]] = q
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            e_p = target - self.d.site_xpos[sid]
            e2 = e_p @ e_p
            if e2 < 1e-8:
                break
            if it == 12 and e2 > 2.5e-5:
                break
            mujoco.mj_jacSite(self.m, self.d, self._jp, self._jr, sid)
            jl, je, jw = self._jp[:, dof[1]], self._jp[:, dof[2]], self._jp[:, dof[3]]
            jac = np.stack([jl - jw, je - jw], axis=1)
            dq = np.linalg.solve(jac.T @ jac + 1e-6 * np.eye(2), jac.T @ e_p)
            n = np.abs(dq).max()
            if n > 0.3:
                dq *= 0.3 / n
            q[1] = np.clip(q[1] + dq[0], lo[1], hi[1])
            q[2] = np.clip(q[2] + dq[1], lo[2], hi[2])
        q[3] = pitch - q[1] - q[2]
        within = lo[3] - 1e-6 <= q[3] <= hi[3] + 1e-6
        pos, u = self.fk(arm, q)
        err = float(np.linalg.norm(target - pos)) if within else np.inf
        return q, err, pointing_pitch(u)

    def solve_newton(self, arm: str, target: np.ndarray, q_seed: np.ndarray | None = None,
                     tol: float = 2e-3, min_link_z: float = 0.015):
        """The previous damped-Newton pitch search (kept for regression tests)."""
        q0 = np.zeros(6) if q_seed is None else np.asarray(q_seed, float).copy()
        q0[0] = self.pan_for(arm, target)
        seeds = [np.array([q0[0], -1.0, 1.0, 1.3, q0[4], q0[5]]),
                 np.array([q0[0], 0.0, 0.5, 1.2, q0[4], q0[5]])]
        if q_seed is not None:
            seeds.insert(0, q0)

        def attempt(pdeg):
            for s in seeds:
                q, ep, pa = self._solve_pitch(arm, target, np.radians(pdeg), s)
                if ep < tol:
                    self.fk(arm, q)
                    if self.min_link_height(arm) >= min_link_z:
                        return q, ep, float(np.degrees(pa))
            return None

        best = attempt(90.0)
        if best is not None:
            return best
        lo_ok = attempt(0.0)
        if lo_ok is None:
            for pdeg in (30.0, 60.0, -15.0):
                lo_ok = attempt(pdeg)
                if lo_ok is not None:
                    break
            if lo_ok is None:
                return None, np.inf, float("nan")
        lo, hi = lo_ok[2], 90.0
        best = lo_ok
        for _ in range(4):
            mid = 0.5 * (lo + hi)
            r = attempt(mid)
            if r is not None:
                best, lo = r, mid
            else:
                hi = mid
        return best


__all__ = ["ArmKinematics", "ARMS", "DOWN", "pointing_pitch"]
