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


# ----------------------------------------------------------------------------- manipulation
# Per arm: p1 (object / reach target, 3), p2 (destination, 3), closing-direction features
# (sin 4psi, cos 4psi, sin 2psi, cos 2psi), half width across the grasp (push: footprint radius),
# half height. See objects.grasp_yaw_features.
N_AUX = 12


def yaw_feature(shape: str | None, yaw: float) -> np.ndarray:
    """Closing-direction features of an object of type `shape` lying at `yaw` (4 values)."""
    from .objects import TYPES, grasp_yaw_features
    return grasp_yaw_features(TYPES.get(shape) if shape else None, yaw)


def size_feature(shape: str, mode: str) -> np.ndarray:
    from .objects import TYPES
    t = TYPES[shape]
    return np.array([t.footprint if mode == "push" else t.half_w, t.half_h])


def handover_ready(env, goal) -> bool:
    """The receiving arm may start once the giver has set the object down and backed off."""
    from ..lang.tasks import HANDOVER_XY
    from .objects import type_of
    c = env.obj_pos(goal.obj)
    if np.hypot(*(c[:2] - HANDOVER_XY)) > 0.03 or c[2] > type_of(goal.obj).half_h + 0.02:
        return False
    if env.held(goal.receive_from, goal.obj):
        return False
    t = env.tcp(goal.receive_from)
    return bool(np.hypot(*(t[:2] - c[:2])) > 0.11)  # the giver has moved away (going home)


def skill_target(mode: str, c, dest, shape: str, yaw: float, wait: bool = False):
    """SkillTarget with the true geometry of an object (teacher side)."""
    from .objects import TYPES
    from .skills import SkillTarget
    t = TYPES[shape]
    w, h = size_feature(shape, mode)
    return SkillTarget(mode, np.asarray(c, float), yaw + t.grasp_axis, dest, t.symmetry == 0, wait,
                       sym=t.symmetry, half_w=float(w), half_h=float(h))


class TaskExpert(Expert):
    """Privileged teacher for every task type (reaching and manipulation).

    label(env) returns the training targets for the current state: a 10-step chunk of joint
    targets, each arm's current intent (mode) and the points the network must predict.
    """

    def __init__(self, task: Task, kin):
        super().__init__(task)
        from .skills import SkillController
        self.sk = SkillController(kin)
        self._anchor: dict = {}

    def arm_label(self, env, arm: str, q6: np.ndarray, tcp_start: dict):
        from ..lang.tasks import MODES
        from .skills import ArmState
        g = self.task.goals[arm]
        if g.mode in ("reach", "home", "hold"):
            if g.mode == "reach":
                p = g.target
                goal = g.q_goal
            elif g.mode == "home":
                p = env.home_tcp[arm]
                goal = g.q_goal
            else:
                p = tcp_start[arm]
                goal = self._anchor.setdefault(arm, q6.copy())  # hold the starting pose (no sag creep)
            return goal, MODES.index(g.mode), np.r_[p, p, np.zeros(N_AUX - 6)]
        name = g.obj
        c = env.obj_pos(name)
        shape = name.split("_", 1)[1]
        yaw = env.obj_yaw(name)
        aux = np.r_[c, g.dest, yaw_feature(shape, yaw), size_feature(shape, g.mode)]
        if g.receive_from is not None and not env.held(arm, name) and not handover_ready(env, g):
            return self._anchor.setdefault(arm, q6.copy()), MODES.index("hold"), aux
        st = ArmState(q6, env.tcp(arm), env.held(arm, name))
        goal = self.sk.goal(arm, st, skill_target(g.mode, c, g.dest, shape, yaw))
        return goal, MODES.index(g.mode), aux

    def label(self, env, q12: np.ndarray, tcp_start: dict, horizon: int = CHUNK):
        goals, modes, aux = [], [], []
        for i, a in enumerate(ARMS):
            gq, m, x = self.arm_label(env, a, q12[6 * i:6 * i + 6], tcp_start)
            goals.append(gq)
            modes.append(m)
            aux.append(x)
        chunk = np.zeros((horizon, 12))
        q = q12.copy()
        for k in range(horizon):
            nxt = q.copy()
            for i in range(2):
                s = slice(6 * i, 6 * i + 6)
                nxt[s] = goals[i] if modes[i] == 2 else _arm_step(q[s], goals[i])
            q = nxt
            chunk[k] = q
        return chunk, np.array(modes, np.int8), np.stack(aux).astype(np.float32)
