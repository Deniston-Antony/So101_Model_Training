"""Task sampling: a random scene + a random instruction + the goal each arm must reach.

Every sampled task is checked for feasibility with inverse kinematics, so the expert can
always demonstrate it and the policy is never trained on impossible commands.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..sim.env import (GRIPPER_CLOSED, GRIPPER_OPEN, HOME_Q, HOVER_ABOVE, TABLE_HOVER_Z, Layout,
                       SceneObject)
from ..sim.kinematics import ArmKinematics
from ..sim.scene import ARM_BASE, ARMS, MAT_X, MAT_Y
from . import grammar as G

MODES = ("reach", "home", "hold")

GROUP_WEIGHTS = {
    "obj_arm": 0.19, "obj_auto": 0.09, "rel": 0.11, "rel_auto": 0.05, "loc": 0.06, "loc_auto": 0.04,
    "home_arm": 0.05, "home_both": 0.03, "dual": 0.38,
}


@dataclass
class ArmGoal:
    mode: str                          # reach | home | hold
    target: np.ndarray | None = None   # TCP target (world) for reach
    q_goal: np.ndarray | None = None   # joint goal (6,) for reach / home
    desc: str = ""


@dataclass
class Task:
    text: str
    group: str
    template: str
    goals: dict[str, ArmGoal] = field(default_factory=dict)
    heldout: bool = False

    def summary(self) -> str:
        return "; ".join(f"{a}: {g.desc or g.mode}" for a, g in self.goals.items())


def object_target(o: SceneObject) -> np.ndarray:
    return np.array([o.pos[0], o.pos[1], o.top + HOVER_ABOVE])


def relation_target(o: SceneObject, rel: str) -> np.ndarray:
    (dx, dy), _ = G.RELATIONS[rel]
    return np.array([o.pos[0] + dx * G.RELATION_OFFSET, o.pos[1] + dy * G.RELATION_OFFSET, TABLE_HOVER_Z])


def location_target(loc: str) -> np.ndarray:
    (x, y), _, _ = G.LOCATIONS[loc]
    return np.array([x, y, TABLE_HOVER_Z])


def side_arm(y: float) -> str | None:
    """The arm that should serve a target when the instruction names no arm."""
    if abs(y) < 0.05:
        return None
    return "left" if y > 0 else "right"


class TaskSampler:
    def __init__(self, rng: np.random.Generator, kin: ArmKinematics | None = None, heldout: bool = False,
                 group_weights: dict | None = None, force_targets: set[str] | None = None,
                 all_data: bool = False):
        self.rng = rng
        self.kin = kin
        self.heldout = heldout
        self.force_targets = force_targets
        self.all_data = all_data  # deployment fine-tuning: every template and every object
        self.ph = G.Phraser(rng, None if all_data else heldout)
        w = group_weights or GROUP_WEIGHTS
        self.groups = list(w)
        p = np.array([w[g] for g in self.groups], float)
        self.p = p / p.sum()

    # ------------------------------------------------------------------ helpers
    def _ik(self, arm: str, target: np.ndarray, q_arm: np.ndarray) -> np.ndarray | None:
        if self.kin is None:
            return np.zeros(6)  # language-only use (examples) - no feasibility check
        q, err, _ = self.kin.solve(arm, target, q_arm)
        if q is None:
            return None
        q = q.copy()
        q[4] = 0.0
        q[5] = GRIPPER_OPEN
        return q

    def _targetable(self, layout: Layout) -> list[SceneObject]:
        """Objects that may be named as targets (held-out combos only in their own test suite)."""
        if self.force_targets:
            return [o for o in layout.objects if o.name in self.force_targets]
        if self.all_data:
            return list(layout.objects)
        return [o for o in layout.objects if o.name not in G.HELDOUT_COMBOS]

    def _ref(self, layout: Layout, o: SceneObject) -> str:
        uc = len(layout.find(o.color, None)) == 1
        us = len(layout.find(None, o.shape)) == 1
        return self.ph.obj_phrase(o.color, o.shape, uc, us)

    def _clear_of_objects(self, layout: Layout, p: np.ndarray, skip: SceneObject | None, r: float = 0.05) -> bool:
        return all(np.hypot(p[0] - o.pos[0], p[1] - o.pos[1]) >= r for o in layout.objects if o is not skip)

    @staticmethod
    def _in_bounds(p: np.ndarray) -> bool:
        return MAT_X[0] + 0.02 <= p[0] <= MAT_X[1] and MAT_Y[0] <= p[1] <= MAT_Y[1]

    # ------------------------------------------------------------------ goal makers
    def _goal_object(self, layout, arm, q_arm, used):
        objs = [o for o in self._targetable(layout) if o not in used]
        self.rng.shuffle(objs)
        for o in objs:
            if arm is not None and side_arm(o.pos[1]) not in (arm, None) and self.rng.random() < 0.7:
                continue  # mostly keep each arm on its own side (crossing is allowed but rarer)
            tgt = object_target(o)
            q = self._ik(arm, tgt, q_arm) if arm else None
            if arm and q is None:
                continue
            return o, tgt, q
        return None

    def _goal_relation(self, layout, arm, q_arm, used):
        objs = [o for o in self._targetable(layout) if o not in used]
        self.rng.shuffle(objs)
        rels = list(G.RELATIONS)
        for o in objs:
            rel = rels[int(self.rng.integers(len(rels)))]
            tgt = relation_target(o, rel)
            if not self._in_bounds(tgt) or not self._clear_of_objects(layout, tgt, o):
                continue
            a = arm or side_arm(tgt[1])
            if a is None:
                continue
            q = self._ik(a, tgt, q_arm[a] if isinstance(q_arm, dict) else q_arm)
            if q is None:
                continue
            return o, rel, tgt, q, a
        return None

    def _goal_location(self, layout, arm, q_arm, auto=False):
        locs = list(G.LOCATIONS)
        self.rng.shuffle(locs)
        for loc in locs:
            _, _, arms = G.LOCATIONS[loc]
            if auto and len(arms) != 1:
                continue
            a = arms[0] if auto else arm
            if a not in arms:
                continue
            tgt = location_target(loc)
            if not self._clear_of_objects(layout, tgt, None, 0.045):
                continue
            q = self._ik(a, tgt, q_arm[a] if isinstance(q_arm, dict) else q_arm)
            if q is None:
                continue
            return loc, tgt, q, a
        return None

    @staticmethod
    def _home_goal() -> ArmGoal:
        q = HOME_Q.copy()
        q[5] = GRIPPER_CLOSED
        return ArmGoal("home", None, q, "home")

    # ------------------------------------------------------------------ main entry
    def sample(self, layout: Layout, q12: np.ndarray | None, group: str | None = None) -> Task | None:
        q12 = np.concatenate([HOME_Q, HOME_Q]) if q12 is None else q12
        qa = {"left": q12[:6], "right": q12[6:]}
        for _ in range(12):
            g = group or self.groups[int(self.rng.choice(len(self.groups), p=self.p))]
            task = getattr(self, f"_t_{g}")(layout, qa)
            if task is not None:
                task.group = g
                task.heldout = self.heldout
                for a in ARMS:
                    task.goals.setdefault(a, ArmGoal("hold", None, None, "stay"))
                if self._other_arm_clear(task, qa):
                    return task
        return None

    def _other_arm_clear(self, task: Task, qa) -> bool:
        """Reject single-arm reaches that end too close to where the idle arm is parked."""
        if self.kin is None:
            return True
        tcps = {}
        for a in ARMS:
            g = task.goals[a]
            if g.mode == "reach":
                tcps[a] = g.target
            elif g.mode == "home":
                tcps[a] = self.kin.fk(a, HOME_Q)[0]
            else:
                tcps[a] = self.kin.fk(a, qa[a])[0]
        d = tcps["left"] - tcps["right"]
        return np.hypot(d[0], d[1]) >= 0.12 and tcps["left"][1] - tcps["right"][1] >= 0.06

    # one method per template group -------------------------------------------------
    def _pick_arm(self) -> str:
        return ARMS[int(self.rng.integers(2))]

    def _t_obj_arm(self, layout, qa):
        arm = self._pick_arm()
        r = self._goal_object(layout, arm, qa[arm], [])
        if r is None:
            return None
        o, tgt, q = r
        tpl = self.ph.template("obj_arm")
        text = self.ph.fill(tpl, arm=self.ph.arm_phrase(arm), obj=self._ref(layout, o))
        return Task(text, "", tpl, {arm: ArmGoal("reach", tgt, q, o.name.replace("_", " "))})

    def _t_obj_auto(self, layout, qa):
        objs = [o for o in self._targetable(layout) if side_arm(o.pos[1]) is not None]
        if not objs:
            return None
        o = objs[int(self.rng.integers(len(objs)))]
        arm = side_arm(o.pos[1])
        tgt = object_target(o)
        q = self._ik(arm, tgt, qa[arm])
        if q is None:
            return None
        tpl = self.ph.template("obj_auto")
        text = self.ph.fill(tpl, obj=self._ref(layout, o))
        return Task(text, "", tpl, {arm: ArmGoal("reach", tgt, q, o.name.replace("_", " "))})

    def _t_rel(self, layout, qa):
        arm = self._pick_arm()
        r = self._goal_relation(layout, arm, qa[arm], [])
        if r is None:
            return None
        o, rel, tgt, q, _ = r
        tpl = self.ph.template("rel")
        text = self.ph.fill(tpl, arm=self.ph.arm_phrase(arm), rel=self.ph.pick(G.RELATIONS[rel][1]),
                            obj=self._ref(layout, o))
        return Task(text, "", tpl, {arm: ArmGoal("reach", tgt, q, f"{rel.replace('_', ' ')} {o.name.replace('_', ' ')}")})

    def _t_rel_auto(self, layout, qa):
        r = self._goal_relation(layout, None, qa, [])
        if r is None:
            return None
        o, rel, tgt, q, arm = r
        tpl = self.ph.template("rel_auto")
        text = self.ph.fill(tpl, rel=self.ph.pick(G.RELATIONS[rel][1]), obj=self._ref(layout, o))
        return Task(text, "", tpl, {arm: ArmGoal("reach", tgt, q, f"{rel.replace('_', ' ')} {o.name.replace('_', ' ')}")})

    def _t_loc(self, layout, qa):
        arm = self._pick_arm()
        r = self._goal_location(layout, arm, qa)
        if r is None:
            return None
        loc, tgt, q, _ = r
        tpl = self.ph.template("loc")
        text = self.ph.fill(tpl, arm=self.ph.arm_phrase(arm), loc=self.ph.pick(G.LOCATIONS[loc][1]))
        return Task(text, "", tpl, {arm: ArmGoal("reach", tgt, q, loc.replace("_", " "))})

    def _t_loc_auto(self, layout, qa):
        r = self._goal_location(layout, None, qa, auto=True)
        if r is None:
            return None
        loc, tgt, q, arm = r
        tpl = self.ph.template("loc_auto")
        text = self.ph.fill(tpl, loc=self.ph.pick(G.LOCATIONS[loc][1]))
        return Task(text, "", tpl, {arm: ArmGoal("reach", tgt, q, loc.replace("_", " "))})

    def _t_home_arm(self, layout, qa):
        away = [a for a in ARMS if np.abs(qa[a][:4] - HOME_Q[:4]).max() > 0.2]
        if not away and self.rng.random() < 0.8:
            return None
        arm = away[int(self.rng.integers(len(away)))] if away else self._pick_arm()
        tpl = self.ph.template("home_arm")
        text = self.ph.fill(tpl, arm=self.ph.arm_phrase(arm))
        return Task(text, "", tpl, {arm: self._home_goal()})

    def _t_home_both(self, layout, qa):
        away = [a for a in ARMS if np.abs(qa[a][:4] - HOME_Q[:4]).max() > 0.2]
        if not away and self.rng.random() < 0.8:
            return None
        tpl = self.ph.template("home_both")
        text = self.ph.fill(tpl)
        return Task(text, "", tpl, {a: self._home_goal() for a in ARMS})

    def _dual_goal_phrase(self, layout, arm, qa, used, kind):
        if kind == "obj":
            r = self._goal_object(layout, arm, qa[arm], used)
            if r is None:
                return None
            o, tgt, q = r
            used.append(o)
            phrase = f"{self.ph.pick(G.PREP)} the {self._ref(layout, o)}"
            return phrase, ArmGoal("reach", tgt, q, o.name.replace("_", " "))
        if kind == "rel":
            r = self._goal_relation(layout, arm, qa[arm], used)
            if r is None:
                return None
            o, rel, tgt, q, _ = r
            used.append(o)
            phrase = f"{self.ph.pick(G.RELATIONS[rel][1])} the {self._ref(layout, o)}"
            return phrase, ArmGoal("reach", tgt, q, f"{rel.replace('_', ' ')} {o.name.replace('_', ' ')}")
        if kind == "loc":
            r = self._goal_location(layout, arm, qa)
            if r is None:
                return None
            loc, tgt, q, _ = r
            return f"to the {self.ph.pick(G.LOCATIONS[loc][1])}", ArmGoal("reach", tgt, q, loc.replace("_", " "))
        phrase = self.ph.pick(["home", "back home", "to its rest position", "to the start", "back to the ready pose"])
        return phrase, self._home_goal()

    def _t_dual(self, layout, qa):
        kinds = ["obj", "obj", "obj", "obj", "obj", "rel", "loc", "loc", "home", "home"]
        k = {a: kinds[int(self.rng.integers(len(kinds)))] for a in ARMS}
        if k["left"] == "home" and k["right"] == "home":
            k["right"] = "obj"
        used: list = []
        out = {}
        for a in ARMS:
            r = self._dual_goal_phrase(layout, a, qa, used, k[a])
            if r is None:
                return None
            out[a] = r
        g = {a: out[a][1] for a in ARMS}
        if g["left"].mode == "reach" and g["right"].mode == "reach":
            d = g["left"].target - g["right"].target
            if np.hypot(d[0], d[1]) < 0.12 or d[1] < 0.06:
                return None
        first, second = ("left", "right") if self.rng.random() < 0.6 else ("right", "left")
        tpl = self.ph.template("dual")
        text = self.ph.fill(tpl, a1=self.ph.arm_phrase(first), a2=self.ph.arm_phrase(second),
                            g1=out[first][0], g2=out[second][0])
        return Task(text, "", tpl, g)


_POSE_LIBRARY: dict = {}


def _pose_library(kin: ArmKinematics, n: int = 160) -> dict:
    """Reachable hover poses per arm (solved once per process, then sampled for free)."""
    key = id(kin)
    if key not in _POSE_LIBRARY:
        rng = np.random.default_rng(12345)
        lib = {}
        for arm in ARMS:
            side = 1.0 if arm == "left" else -1.0
            poses = []
            while len(poses) < n:
                p = np.array([rng.uniform(0.12, 0.36), side * rng.uniform(-0.12, 0.40), rng.uniform(0.06, 0.14)])
                q, _, _ = kin.solve(arm, p, HOME_Q)
                if q is not None:
                    poses.append(q)
            lib[arm] = np.array(poses)
        _POSE_LIBRARY[key] = lib
    return _POSE_LIBRARY[key]


def sample_start_q(rng: np.random.Generator, kin: ArmKinematics, p_home: float = 0.5) -> np.ndarray:
    """Start configuration: near home, or hovering somewhere (as after a previous command)."""
    lib = _pose_library(kin)
    out = []
    for arm in ARMS:
        if rng.random() < p_home:
            q = HOME_Q.copy()
            q[:5] += rng.normal(0, 0.03, 5)
            q[5] = GRIPPER_CLOSED if rng.random() < 0.7 else GRIPPER_OPEN
        else:
            q = lib[arm][int(rng.integers(len(lib[arm])))].copy()
            q[:4] += rng.normal(0, 0.02, 4)
            q[4] = rng.normal(0, 0.05)
            q[5] = GRIPPER_OPEN if rng.random() < 0.7 else GRIPPER_CLOSED
        out.append(q)
    return np.concatenate(out)
