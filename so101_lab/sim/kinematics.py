"""Kinematics for one SO-101 arm inside the bimanual model.

Inverse kinematics is solved on a private MjData so it never disturbs the simulation.

The SO-101 is a pan joint followed by three pitch joints in one vertical plane
(shoulder_lift, elbow_flex, wrist_flex) and a wrist roll. So the solver:
  1. sets the pan angle analytically from the target azimuth,
  2. for a sweep of approach pitches (gripper pointing straight down first, then tilting
     towards horizontal), solves the 3-DOF problem (radial distance, height, pitch) with a
     damped Newton method,
  3. keeps the most downward-pointing solution that is exact and inside the joint limits.
Wrist roll and gripper are not used.
"""
from __future__ import annotations

import mujoco
import numpy as np

from .scene import ARM_BASE, ARMS, Handles

SHOULDER_X = 0.0388         # pan axis offset from the base origin (from the model)
DOWN = np.array([0.0, 0.0, -1.0])


def pointing_pitch(u: np.ndarray) -> float:
    """Angle of the pointing vector below the horizontal (pi/2 = straight down)."""
    return float(np.arctan2(-u[2], np.hypot(u[0], u[1])))


class ArmKinematics:
    def __init__(self, model: mujoco.MjModel, handles: Handles):
        self.m = model
        self.h = handles
        self.d = mujoco.MjData(model)
        self._jp = np.zeros((3, model.nv))
        self._jr = np.zeros((3, model.nv))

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

    # ------------------------------------------------------------------ inverse
    def _solve_pitch(self, arm, target, pitch, q, iters=30):
        """Newton on the TCP position with the pitch fixed.

        For the SO-101 the pointing pitch below horizontal equals lift + elbow + wrist
        (all three axes are parallel), so wrist = pitch - lift - elbow and only lift and
        elbow are free.
        """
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
            if it == 12 and e2 > 2.5e-5:  # still > 5 mm off: this pitch is not reachable
                break
            mujoco.mj_jacSite(self.m, self.d, self._jp, self._jr, sid)
            jl, je, jw = self._jp[:, dof[1]], self._jp[:, dof[2]], self._jp[:, dof[3]]
            jac = np.stack([jl - jw, je - jw], axis=1)  # (3, 2)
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

    def solve(self, arm: str, target: np.ndarray, q_seed: np.ndarray | None = None,
              tol: float = 2e-3, min_link_z: float = 0.015):
        """Most downward-pointing exact solution: try 90 deg, then binary-search the pitch.

        Returns (q (6,), pos_err, pitch_deg) or (None, inf, nan) when unreachable.
        """
        q0 = np.zeros(6) if q_seed is None else np.asarray(q_seed, float).copy()
        q0[0] = self.pan_for(arm, target)
        seeds = [np.array([q0[0], -1.0, 1.0, 1.3, q0[4], q0[5]]),
                 np.array([q0[0], 0.0, 0.5, 1.2, q0[4], q0[5]])]
        if q_seed is not None:
            seeds.insert(0, q0)

        def attempt(pdeg):
            for seed in seeds:
                q, ep, pa = self._solve_pitch(arm, target, np.radians(pdeg), seed)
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
        for _ in range(4):  # ~5 deg resolution
            mid = 0.5 * (lo + hi)
            r = attempt(mid)
            if r is not None:
                best, lo = r, mid
            else:
                hi = mid
        return best


__all__ = ["ArmKinematics", "ARMS", "DOWN", "pointing_pitch"]
