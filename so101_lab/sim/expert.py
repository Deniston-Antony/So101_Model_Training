"""Scripted expert (privileged teacher) for demonstrations and DAgger labels.

The expert is a state-feedback law: given the current joints it returns the next joint
targets, so it can label any state the learner visits (needed for DAgger).

Per arm, with d = q_goal - q (5 arm joints):
    step = d * min(0.5, v_step / max|d|)
i.e. a straight line in joint space at up to v_step rad per 100 ms, slowing down
exponentially in the last ~0.25 rad so the arm settles without overshoot.
The gripper moves on its own at up to g_step rad per step. Idle ("hold") arms keep still.
"""
from __future__ import annotations

import numpy as np

from ..lang.tasks import Task
from .scene import ARMS

V_STEP = 0.12   # rad per control step (1.2 rad/s)
G_STEP = 0.25
CHUNK = 10      # action-chunk length predicted by the policy (1 s)


def _arm_step(q: np.ndarray, goal: np.ndarray) -> np.ndarray:
    nxt = q.copy()
    d = goal[:5] - q[:5]
    m = np.abs(d).max()
    if m > 1e-9:
        nxt[:5] = q[:5] + d * min(0.5, V_STEP / m)
    nxt[5] = q[5] + np.clip(0.5 * (goal[5] - q[5]), -G_STEP, G_STEP)
    return nxt


class Expert:
    def __init__(self, task: Task):
        self.task = task

    def goals(self, q12: np.ndarray) -> np.ndarray:
        out = q12.copy()
        for i, a in enumerate(ARMS):
            g = self.task.goals[a]
            if g.mode in ("reach", "home"):
                out[6 * i:6 * i + 6] = g.q_goal
        return out

    def next_q(self, q12: np.ndarray) -> np.ndarray:
        goal = self.goals(q12)
        out = q12.copy()
        for i, a in enumerate(ARMS):
            if self.task.goals[a].mode == "hold":
                continue
            s = slice(6 * i, 6 * i + 6)
            out[s] = _arm_step(q12[s], goal[s])
        return out

    def chunk(self, q12: np.ndarray, horizon: int = CHUNK) -> np.ndarray:
        """(horizon, 12) absolute joint targets, assuming each target is reached."""
        out = np.zeros((horizon, 12))
        q = q12.copy()
        for k in range(horizon):
            q = self.next_q(q)
            out[k] = q
        return out

    def converged(self, q12: np.ndarray, tol: float = 0.01) -> bool:
        goal = self.goals(q12)
        return bool(np.abs(goal - q12).max() < tol)
