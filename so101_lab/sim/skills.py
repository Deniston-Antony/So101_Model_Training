"""Manipulation skills for one SO-101 arm: pick, place (incl. stack / hand-over) and push.

Each skill is a *state-feedback* law: from the arm's joints, the object's pose and size and
whether the object is held, it returns the joint goal to move towards next. Nothing is
remembered between steps, so the teacher can label any state the learner gets into (needed for
DAgger), and the network's goal read-out can run the very same law on its own predictions.

Gripper geometry (found by measurement, see README): the TCP site sits on the inner face of the
fixed finger; the moving finger closes along the gripper body's +x axis. A grasp therefore puts
the fixed finger *beside* the object, on the side opposite the moving finger. Objects come in
many sizes (objects.py): the law uses the object's half height (centre -> bottom) and its half
width across the closing direction, and closes across the narrow side of elongated objects.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .env import HOME_Q
from .objects import grasp_dz

OPEN = 1.4          # gripper wide open (rad)
CLOSE = -0.3        # commanded when grasping: the object stops the jaw, the servo keeps squeezing
EMPTY_GRIP = -0.08  # jaw closed further than this = nothing between the fingers
GRIP_RADIUS = 0.02  # default half width / half height (4 cm objects; old checkpoints)
FINGER_GAP = 0.012  # clearance between the fixed finger and the object before closing
PRE_ABOVE = 0.055   # pre-grasp: TCP this far above the object's top
LIFT_Z = 0.12       # object centre height after "pick up"
CARRY_CLEAR = 0.045 # carried object's bottom stays this far above its destination while moving
RETREAT_Z = 0.11
CART_STEP = 0.03    # max TCP waypoint distance per control step
PUSH_BACK = 0.032   # TCP starts this far behind the object's edge


def wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def push_height(half_h: float) -> float:
    """TCP height when pushing: low on the object, fingertips clear of the table."""
    return float(np.clip(half_h, 0.010, 0.018))


@dataclass
class ArmState:
    q: np.ndarray            # (6,) current joints
    tcp: np.ndarray          # (3,) current TCP
    held: bool               # object is between the fingers


@dataclass
class SkillTarget:
    mode: str                # pick | place | push
    obj: np.ndarray          # (3,) object centre (true or predicted)
    yaw: float               # closing-axis angle (symmetry 2/4), ignored for round objects
    dest: np.ndarray | None  # (3,) where the object centre must end (place/push)
    round_obj: bool = False  # kept for old callers: True = symmetry 0
    wait: bool = False       # hand-over receiver waiting for the giver
    sym: int | None = None   # 0 round, 2 close across the narrow side, 4 square (None: from round_obj)
    half_w: float = GRIP_RADIUS  # half width across the closing direction (push: footprint radius)
    half_h: float = GRIP_RADIUS  # centre -> bottom

    @property
    def symmetry(self) -> int:
        if self.sym is not None:
            return int(self.sym)
        return 0 if self.round_obj else 4


class SkillController:
    def __init__(self, kin):
        self.kin = kin

    # ------------------------------------------------------------------ geometry helpers
    def closing_angle(self, arm: str, q6: np.ndarray) -> float:
        self.kin.fk(arm, q6)
        x = self.kin.d.xmat[self.kin.h.gripper_body[arm]].reshape(3, 3)[:2, 0]
        return float(np.arctan2(x[1], x[0]))

    def _ik(self, arm: str, p: np.ndarray, seed: np.ndarray, roll: float | None = None) -> np.ndarray | None:
        """IK for the TCP with a given wrist roll (closed form, exact for any roll: the TCP sits
        ~8 mm off the roll axis and the solver accounts for it)."""
        q, _, _ = self.kin.solve(arm, np.asarray(p, float), seed, min_link_z=-1.0,
                                 roll=0.0 if roll is None else float(roll))
        return None if q is None else q.copy()

    def grasp_phi(self, arm: str, q_ref: np.ndarray, yaw: float, sym) -> tuple[float, float]:
        """Closing-direction angle for the grasp and the wrist roll that gives it (smallest |roll|).
        sym: 0 round (natural direction), 2 (yaw or yaw+180 deg), 4 (yaw + k*90 deg); a bool is
        read as the old round_obj flag."""
        if isinstance(sym, (bool, np.bool_)):
            sym = 0 if sym else 4
        q0 = q_ref.copy()
        q0[4] = 0.0
        base = self.closing_angle(arm, q0)
        if not sym:
            return base, 0.0
        best = None
        for k in range(int(sym)):
            phi = yaw + k * 2 * np.pi / int(sym)
            roll = wrap(phi - base)
            if best is None or abs(roll) < abs(best[1]):
                best = (phi, roll)
        return best

    # ------------------------------------------------------------------ main law
    def goal(self, arm: str, st: ArmState, tg: SkillTarget) -> np.ndarray:
        """Joint goal (6,) for the next step."""
        q = st.q
        if tg.wait:
            g = HOME_Q.copy()
            g[5] = OPEN
            return g
        if tg.mode == "push":
            return self._push(arm, st, tg)
        c = np.asarray(tg.obj, float)
        hh = float(tg.half_h)
        if tg.mode == "place" and not st.held and tg.dest is not None:
            if np.hypot(*(c[:2] - tg.dest[:2])) < 0.02 and abs(c[2] - tg.dest[2]) < 0.015:
                # placed: rise with the jaw open, then go home (clears the spot, e.g. for a hand-over)
                if st.tcp[2] < RETREAT_Z - 0.015 and np.hypot(*(st.tcp[:2] - c[:2])) < 0.08:
                    return self._move(arm, st, np.array([st.tcp[0], st.tcp[1], RETREAT_Z]), q[4], OPEN)
                g = HOME_Q.copy()
                g[5] = 0.0
                return g
        if not st.held:
            return self._grasp(arm, st, tg, c, c[2] - hh)
        # ---- holding the object
        offset = st.tcp - c  # keep the grasp offset while carrying
        if tg.mode == "pick" or tg.dest is None:
            return self._move(arm, st, np.array([st.tcp[0], st.tcp[1], LIFT_Z + offset[2]]), q[4], CLOSE)
        d = tg.dest
        err_xy = np.hypot(*(c[:2] - d[:2]))
        carry_z = d[2] + CARRY_CLEAR + hh  # object centre height while carrying
        if err_xy > 0.012:
            if c[2] < carry_z - 0.02 and err_xy > 0.03:  # lift before travelling
                return self._move(arm, st, np.array([st.tcp[0], st.tcp[1], carry_z + offset[2]]), q[4], CLOSE)
            return self._move(arm, st, np.array([d[0], d[1], carry_z]) + offset, q[4], CLOSE)
        if c[2] > d[2] + 0.009:
            return self._move(arm, st, np.array([d[0], d[1], d[2] + 0.002]) + offset, q[4], CLOSE)
        g = q.copy()
        g[5] = OPEN  # release
        return g

    def _grasp(self, arm, st: ArmState, tg: SkillTarget, c, bottom) -> np.ndarray:
        q = st.q
        hh, hw = float(tg.half_h), float(tg.half_w)
        top = c[2] + hh
        z_pre = top + PRE_ABOVE
        q_pre = self._ik(arm, np.array([c[0], c[1], z_pre]), q)
        if q_pre is None:
            return q.copy()
        phi, roll = self.grasp_phi(arm, q_pre, tg.yaw, tg.symmetry)
        u = np.array([np.cos(phi), np.sin(phi), 0.0])
        g_xy = c[:2] - u[:2] * (hw + FINGER_GAP)
        z_g = bottom + grasp_dz(hh)
        xy_err = np.hypot(*(st.tcp[:2] - g_xy))
        roll_err = abs(wrap(q[4] - roll))
        low = st.tcp[2] < z_pre - 0.01
        if (xy_err > (0.02 if low else 0.008)) or roll_err > 0.15:
            if low and xy_err > 0.02:  # rise first, never sweep through the object
                return self._move(arm, st, np.array([st.tcp[0], st.tcp[1], z_pre]), q[4], OPEN)
            return self._move(arm, st, np.array([g_xy[0], g_xy[1], z_pre]), roll, OPEN)
        # hysteresis: once the jaw has started closing down there, keep closing (at full reach the
        # TCP lifts a few mm when the fingers touch, which must not restart the descent)
        closing = q[5] < OPEN - 0.3 and st.tcp[2] <= z_g + 0.02 and xy_err < 0.012
        at_bottom = st.tcp[2] <= z_g + 0.008 or closing
        if not at_bottom:
            if q[5] < OPEN - 0.3:   # open fully before going down
                g = q.copy()
                g[5] = OPEN
                return g
            return self._move(arm, st, np.array([g_xy[0], g_xy[1], z_g]), roll, OPEN)
        if q[5] < EMPTY_GRIP - 0.02:  # closed on nothing: back up and try again
            return self._move(arm, st, np.array([st.tcp[0], st.tcp[1], z_pre]), q[4], OPEN)
        g = q.copy()
        g[5] = CLOSE
        return g

    def _push(self, arm, st: ArmState, tg: SkillTarget) -> np.ndarray:
        q = st.q
        c = np.asarray(tg.obj, float)
        d = np.asarray(tg.dest, float)
        R = float(tg.half_w)                 # footprint radius of the pushed object
        pz = push_height(float(tg.half_h))
        v = d[:2] - c[:2]
        dist = np.linalg.norm(v)
        if dist < 0.015:
            return self._move(arm, st, np.array([st.tcp[0], st.tcp[1], RETREAT_Z]), q[4], 0.0)
        u = v / dist
        rel = st.tcp[:2] - c[:2]
        along = rel @ u
        lateral = np.linalg.norm(rel - along * u)
        behind = c[:2] - u * (R + PUSH_BACK)
        # closed fingers face the push direction
        q_ref = self._ik(arm, np.array([behind[0], behind[1], 0.06]), q)
        if q_ref is None:
            return q.copy()
        base = self.closing_angle(arm, np.r_[q_ref[:4], 0.0, q_ref[5]])
        roll = wrap(np.arctan2(u[1], u[0]) + np.pi / 2 - base)
        roll = roll if abs(roll) <= np.pi / 2 else wrap(roll + np.pi)
        lined_up = along < -(R + 0.008) and lateral < 0.012
        pushing = along < 0 and lateral < 0.02 and st.tcp[2] < pz + 0.015
        if not (lined_up or pushing):
            if st.tcp[2] < 0.05 and np.linalg.norm(rel) < R + 0.06:
                return self._move(arm, st, np.array([st.tcp[0], st.tcp[1], 0.07]), q[4], 0.0)
            if np.hypot(*(st.tcp[:2] - behind)) > 0.01:
                return self._move(arm, st, np.array([behind[0], behind[1], 0.06]), roll, 0.0)
            return self._move(arm, st, np.array([behind[0], behind[1], pz]), roll, 0.0)
        if st.tcp[2] > pz + 0.01:
            return self._move(arm, st, np.array([behind[0], behind[1], pz]), roll, 0.0)
        # push along the line through the object towards the destination
        line_pt = c[:2] - u * (R + 0.006)
        tgt = line_pt + u * min(0.03, dist)
        return self._move(arm, st, np.array([tgt[0], tgt[1], pz]), roll, 0.0)

    def _move(self, arm, st: ArmState, p, roll, grip) -> np.ndarray:
        """Joint goal for a TCP waypoint at most CART_STEP away (straight-line Cartesian moves)."""
        q = st.q
        p = np.asarray(p, float)
        d = p - st.tcp
        n = np.linalg.norm(d)
        if n > CART_STEP:
            p = st.tcp + d * (CART_STEP / n)
        g = self._ik(arm, p, q, roll)
        if g is None:
            # no solution from here (folded against a joint limit / too close to the base):
            # unfold a little towards the home pose, then try again from there
            g = q.copy()
            g[:4] = q[:4] + np.clip(HOME_Q[:4] - q[:4], -0.08, 0.08)
            g[4] = q[4] + float(np.clip(wrap(roll - q[4]), -0.1, 0.1))
            g[5] = grip
            return g
        g[4] = roll
        g[5] = grip
        return g
