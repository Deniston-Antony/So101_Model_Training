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

MODES = ("reach", "home", "hold", "pick", "place", "push")
MANIP_MODES = ("pick", "place", "push")

REACH_GROUPS = ("obj_arm", "obj_auto", "rel", "rel_auto", "loc", "loc_auto", "home_arm", "home_both", "dual")
MANIP_GROUPS = ("pick", "pick_auto", "place", "stack", "push", "give", "dual_pick")
GROUP_WEIGHTS = {
    # moving to places (fast kinematic demos) ...
    "obj_arm": 0.07, "obj_auto": 0.03, "rel": 0.04, "rel_auto": 0.02, "loc": 0.03, "loc_auto": 0.02,
    "home_arm": 0.02, "home_both": 0.01, "dual": 0.12,
    # ... and manipulating objects (physics demos)
    "pick": 0.12, "pick_auto": 0.05, "place": 0.15, "stack": 0.08, "push": 0.09, "give": 0.06, "dual_pick": 0.09,
}
MAX_STEPS = {"pick": 110, "pick_auto": 110, "place": 180, "stack": 180, "push": 150, "give": 270, "dual_pick": 130}
HANDOVER_XY = np.array([0.24, 0.0])


@dataclass
class ArmGoal:
    mode: str                          # reach | home | hold | pick | place | push
    target: np.ndarray | None = None   # TCP target (world) for reach
    q_goal: np.ndarray | None = None   # joint goal (6,) for reach / home
    desc: str = ""
    obj: str | None = None             # manipulated object (pick / place / push)
    dest: np.ndarray | None = None     # where the object's centre must end (place / push)
    base: str | None = None            # stack: the object underneath
    receive_from: str | None = None    # hand-over: wait until this arm has put the object down


@dataclass
class Task:
    text: str
    group: str
    template: str
    goals: dict[str, ArmGoal] = field(default_factory=dict)
    heldout: bool = False

    @property
    def manipulation(self) -> bool:
        return any(g.mode in MANIP_MODES for g in self.goals.values())

    @property
    def max_steps(self) -> int:
        return MAX_STEPS.get(self.group, 40)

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
    """The arm that should serve a target when the instruction names no arm. Within 7 cm of the
    centre line either arm could, so such targets need the arm named."""
    if abs(y) < 0.07:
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
        q, err, _ = self.kin.solve(arm, target, q_arm, roll=0.0)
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
                if task.manipulation or self._other_arm_clear(task, qa):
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


    # ------------------------------------------------------------------ manipulation
    def _reach(self, arm: str, p) -> bool:
        if self.kin is None:
            return True
        q, _, pitch = self.kin.solve(arm, np.asarray(p, float), None, min_link_z=-1.0, roll=0.0)
        return q is not None and pitch > 55.0

    def _skills(self):
        if getattr(self, "_sk", None) is None:
            from ..sim.skills import SkillController
            self._sk = SkillController(self.kin)
        return self._sk

    def _graspable(self, layout, arm, o, qa) -> bool:
        """`arm` can grasp `o` the way the skill will (closing direction, height), with the fingers
        clear of the neighbours."""
        t = o.kind
        if any(np.hypot(*(o.pos[:2] - x.pos[:2])) < t.footprint + x.kind.footprint + 0.035
               for x in layout.objects if x is not o):
            return False
        top = o.pos[2] + t.half_h
        pre = np.array([o.pos[0], o.pos[1], top + 0.055])
        if not self._reach(arm, pre):
            return False
        if self.kin is None:
            return True
        from ..sim.objects import grasp_dz
        from ..sim.skills import FINGER_GAP
        q_pre, _, _ = self.kin.solve(arm, pre, None, min_link_z=-1.0, roll=0.0)
        phi, _ = self._skills().grasp_phi(arm, q_pre, o.yaw + t.grasp_axis, t.symmetry)
        u = np.array([np.cos(phi), np.sin(phi)])
        g = o.pos[:2] - u * (t.half_w + FINGER_GAP)
        zg = o.pos[2] - t.half_h + grasp_dz(t.half_h)
        return self._reach(arm, [g[0], g[1], zg]) and self._reach(arm, [g[0], g[1], zg + 0.03])

    def _place_ok(self, layout, arm, o, dest, ignore=()) -> bool:
        m = 0.6 * o.kind.footprint
        if not (MAT_X[0] + max(0.03, m) <= dest[0] <= MAT_X[1] - max(0.02, m)
                and MAT_Y[0] + max(0.03, m) <= dest[1] <= MAT_Y[1] - max(0.03, m)):
            return False
        if np.hypot(*(dest[:2] - o.pos[:2])) < 0.06:
            return False
        if any(np.hypot(*(dest[:2] - x.pos[:2])) < o.kind.footprint + x.kind.footprint + 0.02
               for x in layout.objects if x is not o and x.name not in ignore):
            return False
        return self._reach_held(arm, o, dest)

    def _reach_held(self, arm, o, dest) -> bool:
        """While carrying, the TCP sits beside the object (on the fixed finger), up to half width +
        finger gap away in any horizontal direction: check carry and release heights around dest."""
        from ..sim.objects import grasp_dz
        from ..sim.skills import CARRY_CLEAR, FINGER_GAP
        r = o.kind.half_w + FINGER_GAP
        zr = dest[2] - o.half_h + grasp_dz(o.half_h)          # TCP height at release
        zc = zr + CARRY_CLEAR + 0.005                          # TCP height while carrying in
        for dx, dy in ((0.0, 0.0), (-r, 0.0), (r, 0.0), (0.0, r), (0.0, -r)):
            for z in (zr, zc):
                if not self._reach(arm, [dest[0] + dx, dest[1] + dy, z]):
                    return False
        return True

    def _manip_obj(self, layout, arm, qa, need: str | None = None, used=()):
        """An object `arm` (or the arm on its side) can grasp. need: 'pushable' / 'stackable'."""
        objs = [o for o in self._targetable(layout) if o not in used and (need is None or getattr(o.kind, need))]
        self.rng.shuffle(objs)
        for o in objs:
            a = arm or side_arm(o.pos[1])
            if a is None:
                continue
            if arm is not None and side_arm(o.pos[1]) not in (arm, None):
                continue
            if self._graspable(layout, a, o, qa):
                return o, a
        return None

    @staticmethod
    def _desc(o) -> str:
        return o.name.replace("_", " ")

    def _t_pick(self, layout, qa, auto=False):
        r = self._manip_obj(layout, None if auto else self._pick_arm(), qa)
        if r is None:
            return None
        o, arm = r
        tpl = self.ph.template("pick_auto" if auto else "pick")
        text = self.ph.fill(tpl, arm=self.ph.arm_phrase(arm), obj=self._ref(layout, o))
        dest = np.array([o.pos[0], o.pos[1], 0.12])
        return Task(text, "", tpl, {arm: ArmGoal("pick", None, None, f"pick up {self._desc(o)}", obj=o.name, dest=dest)})

    def _t_pick_auto(self, layout, qa):
        return self._t_pick(layout, qa, auto=True)

    def _t_place(self, layout, qa):
        explicit = self.rng.random() < 0.4
        r = self._manip_obj(layout, self._pick_arm() if explicit else None, qa)
        if r is None:
            return None
        o, arm = r
        z = o.pos[2]
        options = []
        for loc, ((x, y), phrases, arms) in G.LOCATIONS.items():
            if arm in arms:
                options.append(("loc", loc, np.array([x, y, z]), phrases))
        for x in layout.objects:
            if x is o:
                continue
            for rel, ((dx, dy), phrases) in G.RELATIONS.items():
                d = np.array([x.pos[0] + dx * G.RELATION_OFFSET, x.pos[1] + dy * G.RELATION_OFFSET, z])
                options.append(("rel", (rel, x), d, phrases))
        self.rng.shuffle(options)
        for kind, what, dest, phrases in options:
            if side_arm(dest[1]) not in (arm, None):
                continue
            if not self._place_ok(layout, arm, o, dest):
                continue
            if kind == "loc":
                phrase = f"{self.ph.pick(G.DEST_LOC_PREP)} {self.ph.pick(phrases)}"
                desc = f"{self._desc(o)} -> {what.replace('_', ' ')}"
            else:
                rel, x = what
                phrase = f"{self.ph.pick(phrases)} the {self._ref(layout, x)}"
                desc = f"{self._desc(o)} -> {rel.replace('_', ' ')} {self._desc(x)}"
            tpl = self.ph.template("place")
            if not explicit and "{arm}" in tpl:
                tpl = self.ph.template("place")
                if "{arm}" in tpl:
                    return None
            text = self.ph.fill(tpl, arm=self.ph.arm_phrase(arm), obj=self._ref(layout, o), dest=phrase)
            return Task(text, "", tpl, {arm: ArmGoal("place", None, None, desc, obj=o.name, dest=dest)})
        return None

    def _t_stack(self, layout, qa):
        r = self._manip_obj(layout, None, qa, need="stackable")
        if r is None:
            return None
        o, arm = r
        bases = [x for x in layout.objects if x is not o and x.kind.stack_base]
        self.rng.shuffle(bases)
        for b in bases:
            dest = np.array([b.pos[0], b.pos[1], b.pos[2] + b.half_h + o.half_h])
            if side_arm(dest[1]) not in (arm, None):
                continue
            if np.hypot(*(dest[:2] - o.pos[:2])) < 0.06:
                continue
            if any(np.hypot(*(dest[:2] - x.pos[:2])) < o.kind.footprint + x.kind.footprint + 0.02
                   for x in layout.objects if x not in (o, b)):
                continue
            if not self._reach_held(arm, o, dest):
                continue
            tpl = self.ph.template("stack")
            text = self.ph.fill(tpl, arm=self.ph.arm_phrase(arm), obj=self._ref(layout, o), obj2=self._ref(layout, b))
            return Task(text, "", tpl, {arm: ArmGoal("place", None, None, f"stack {self._desc(o)} on {self._desc(b)}",
                                                     obj=o.name, dest=dest, base=b.name)})
        return None

    def _t_push(self, layout, qa):
        r = self._manip_obj(layout, None, qa, need="pushable")
        if r is None:
            return None
        o, arm = r
        dirs = list(G.PUSH_DIRS)
        self.rng.shuffle(dirs)
        for dname in dirs:
            (dx, dy), phrases = G.PUSH_DIRS[dname]
            u = np.array([dx, dy])
            dest = np.array([o.pos[0] + dx * G.PUSH_DISTANCE, o.pos[1] + dy * G.PUSH_DISTANCE, o.pos[2]])
            if side_arm(dest[1]) not in (arm, None):
                continue
            if not self._place_ok(layout, arm, o, dest):
                continue
            behind = o.pos[:2] - u * (o.kind.footprint + 0.032)
            if any(np.hypot(*(behind - x.pos[:2])) < x.kind.footprint + 0.03 for x in layout.objects if x is not o):
                continue
            if not (self._reach(arm, [behind[0], behind[1], 0.02]) and self._reach(arm, [dest[0], dest[1], 0.02])):
                continue
            tpl = self.ph.template("push")
            text = self.ph.fill(tpl, arm=self.ph.arm_phrase(arm), obj=self._ref(layout, o), dir=self.ph.pick(phrases))
            return Task(text, "", tpl, {arm: ArmGoal("push", None, None, f"push {self._desc(o)} {dname}",
                                                     obj=o.name, dest=dest)})
        return None

    def _t_give(self, layout, qa):
        r = self._manip_obj(layout, None, qa)
        if r is None:
            return None
        o, giver = r
        recv = "right" if giver == "left" else "left"
        dest = np.array([HANDOVER_XY[0], HANDOVER_XY[1], o.half_h])
        if not self._place_ok(layout, giver, o, dest):
            return None
        reach_off = o.kind.half_w + 0.015
        if not (self._reach(recv, [dest[0], dest[1], dest[2] + o.half_h + 0.055]) and
                self._reach(recv, [dest[0] - reach_off, dest[1], 0.005]) and
                self._reach(recv, [dest[0], dest[1] + (reach_off if recv == "right" else -reach_off), 0.005])):
            return None
        tpl = self.ph.template("give")
        text = self.ph.fill(tpl, arm=self.ph.arm_phrase(giver), a2=self.ph.arm_phrase(recv), obj=self._ref(layout, o))
        lift = np.array([dest[0], dest[1], 0.12])
        return Task(text, "", tpl, {
            giver: ArmGoal("place", None, None, f"hand {self._desc(o)} over", obj=o.name, dest=dest),
            recv: ArmGoal("pick", None, None, f"receive {self._desc(o)}", obj=o.name, dest=lift, receive_from=giver)})

    def _t_dual_pick(self, layout, qa):
        r1 = self._manip_obj(layout, "left", qa)
        if r1 is None:
            return None
        r2 = self._manip_obj(layout, "right", qa, used=(r1[0],))
        if r2 is None:
            return None
        o1, o2 = r1[0], r2[0]
        if o1.pos[1] - o2.pos[1] < 0.12:
            return None
        first, second = ("left", "right") if self.rng.random() < 0.6 else ("right", "left")
        objs = {"left": o1, "right": o2}
        tpl = self.ph.template("dual_pick")
        text = self.ph.fill(tpl, a1=self.ph.arm_phrase(first), a2=self.ph.arm_phrase(second),
                            o1=self._ref(layout, objs[first]), o2=self._ref(layout, objs[second]))
        return Task(text, "", tpl, {a: ArmGoal("pick", None, None, f"pick up {self._desc(objs[a])}", obj=objs[a].name,
                                               dest=np.array([objs[a].pos[0], objs[a].pos[1], 0.12])) for a in ARMS})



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
