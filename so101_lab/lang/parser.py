"""Rule-based reading of an instruction, used ONLY by the web UI as a referee.

It finds the intended target of each arm so the UI can draw the expected target and judge
whether the learned model succeeded. The model itself never sees this parser.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..sim.env import GRIPPER_CLOSED, GRIPPER_OPEN, HOME_Q, Layout
from ..sim.scene import ARMS
from . import grammar as G
from .tasks import HANDOVER_XY, ArmGoal, Task, location_target, object_target, relation_target, side_arm

HOME_WORDS = {"home", "rest", "start", "ready", "retract", "reset"}


def _phrases(lst):
    return sorted({tuple(G.tokenize_words(p)) for p in lst if p.strip()}, key=len, reverse=True)


ARM_PHRASES = {a: _phrases(v) for a, v in G.ARM_WORDS.items()}
BOTH_PHRASES = _phrases(G.BOTH_WORDS)
REL_PHRASES = {r: _phrases(p) for r, (_, p) in G.RELATIONS.items()}
LOC_PHRASES = {l: _phrases(p) for l, (_, p, _) in G.LOCATIONS.items()}
COLOR_OF = {w: c for c, ws in G.COLOR_WORDS.items() for w in ws}
SHAPE_OF = {w.split()[-1]: s for s, ws in G.SHAPE_WORDS.items() for w in ws}  # head noun -> type


@dataclass
class Mention:
    kind: str      # arm | both | rel | loc
    value: str
    start: int
    end: int


def _find(words, used, phrases_by_key, kind, out):
    """Longest-first, non-overlapping phrase matching across all keys."""
    pairs = sorted(((ph, key) for key, plist in phrases_by_key.items() for ph in plist),
                   key=lambda x: len(x[0]), reverse=True)
    for ph, key in pairs:
        n = len(ph)
        for i in range(len(words) - n + 1):
            if tuple(words[i:i + n]) == ph and not any(used[i:i + n]):
                out.append(Mention(kind, key, i, i + n))
                for k in range(i, i + n):
                    used[k] = True


def _object_in(words, layout: Layout):
    colors = [COLOR_OF[w] for w in words if w in COLOR_OF]
    # "can" is also a shape word (a can); "can you ..." is not
    shapes = [SHAPE_OF[w] for i, w in enumerate(words) if w in SHAPE_OF
              and not (w == "can" and i + 1 < len(words) and words[i + 1] == "you")]
    c = colors[0] if colors else None
    s = shapes[0] if shapes else None
    if c is None and s is None:
        return None
    found = layout.find(c, s)
    return found[0] if len(found) == 1 else None


def _goal_from(words, layout, rels, locs) -> tuple[str, np.ndarray | None, str] | None:
    if HOME_WORDS & set(words):
        return "home", None, "home"
    if locs:
        loc = locs[0].value
        return "reach", location_target(loc), loc.replace("_", " ")
    if rels:
        rel = rels[0]
        obj = _object_in(words, layout)
        if obj is not None:
            return "reach", relation_target(obj, rel.value), f"{rel.value.replace('_', ' ')} {obj.name.replace('_', ' ')}"
        return None
    obj = _object_in(words, layout)
    if obj is not None:
        return "reach", object_target(obj), obj.name.replace("_", " ")
    return None


GRAB = {"pick", "grab", "grasp", "lift", "collect", "seize", "hold"}
CARRY = {"put", "place", "move", "bring", "carry", "set", "drop", "transfer", "relocate", "leave", "take"}
PUSH = set(G.PUSH_VERBS)
GIVE = {"hand", "pass", "give"}
STACK = {"stack", "pile", "tower"}
DIR_PHRASES = {d: _phrases(p) for d, (_, p) in G.PUSH_DIRS.items()}


def _object_mentions(words, layout: Layout):
    """Objects named in order: [(object or None if missing/ambiguous, word index)]."""
    out, i = [], 0
    while i < len(words):
        w = words[i]
        if w in COLOR_OF:
            shape, j = None, i + 1
            while j < min(len(words), i + 3):
                if words[j] in SHAPE_OF:
                    shape = SHAPE_OF[words[j]]
                    break
                if words[j] in G.GENERIC_OBJECT:
                    break
                j += 1
            found = layout.find(COLOR_OF[w], shape)
            out.append((found[0] if len(found) == 1 else None, i))
            i = j + 1 if shape else i + 1
            continue
        if w in SHAPE_OF and not (w == "can" and i + 1 < len(words) and words[i + 1] == "you"):
            found = layout.find(None, SHAPE_OF[w])
            out.append((found[0] if len(found) == 1 else None, i))
        i += 1
    return out


def _manip(words, layout, mentions, arms_named) -> Task | None:
    """Manipulation commands. Returns None when the words are not a manipulation command."""
    ws = set(words)
    objs = _object_mentions(words, layout)
    first_obj = objs[0][0] if objs else None
    carry_obj = any(w in CARRY and any(k > i and k <= i + 3 for _, k in objs) and
                    not any(m.kind in ("arm", "both") and i < m.start <= i + 3 for m in mentions)
                    for i, w in enumerate(words))
    grab = bool(ws & GRAB) or carry_obj
    if not (grab or ws & PUSH or ws & GIVE or ws & STACK):
        return None
    if not objs:
        return Task(" ".join(words), "unclear", "", {})  # a manipulation verb but no known object
    if first_obj is None:
        return Task(" ".join(words), "unclear", "", {})  # names a missing / ambiguous object
    o = first_obj
    lift = np.array([o.pos[0], o.pos[1], 0.12])

    def arm_for(default_y):
        return arms_named[0] if arms_named else side_arm(default_y)

    if ws & GIVE and arms_named:
        recv = arms_named[-1]
        giver = "right" if recv == "left" else "left"
        if len(arms_named) >= 2 and arms_named[0] != arms_named[-1]:
            giver = arms_named[0]
        dest = np.array([HANDOVER_XY[0], HANDOVER_XY[1], o.half_h])
        return Task("", "give", "", {
            giver: ArmGoal("place", None, None, f"hand {o.name.replace('_', ' ')} over", obj=o.name, dest=dest),
            recv: ArmGoal("pick", None, None, f"receive {o.name.replace('_', ' ')}", obj=o.name,
                          dest=np.array([dest[0], dest[1], 0.12]), receive_from=giver)})
    if (ws & STACK or ("top" in ws and "on" in ws) or "onto" in ws) and len(objs) >= 2 and objs[1][0] is not None:
        b = objs[1][0]
        if b.kind.stack_base and o.kind.stackable and b is not o:
            dest = np.array([b.pos[0], b.pos[1], b.pos[2] + b.half_h + o.half_h])
            arm = arm_for(o.pos[1])
            if arm:
                return Task("", "stack", "", {arm: ArmGoal("place", None, None, f"stack {o.name.replace('_', ' ')} on "
                                                           f"{b.name.replace('_', ' ')}", obj=o.name, dest=dest, base=b.name)})
    if ws & PUSH:
        used = [False] * len(words)
        dirs: list = []
        _find(words, used, DIR_PHRASES, "dir", dirs)
        if dirs:
            (dx, dy), _ = G.PUSH_DIRS[dirs[0].value]
            dest = np.array([o.pos[0] + dx * G.PUSH_DISTANCE, o.pos[1] + dy * G.PUSH_DISTANCE, o.half_h])
            arm = arm_for(o.pos[1])
            if arm:
                return Task("", "push", "", {arm: ArmGoal("push", None, None, f"push {o.name.replace('_', ' ')} {dirs[0].value}",
                                                          obj=o.name, dest=dest)})
    locs = [m for m in mentions if m.kind == "loc"]
    rels = [m for m in mentions if m.kind == "rel"]
    dest = None
    if locs:
        (x, y), _, _ = G.LOCATIONS[locs[0].value]
        dest, where = np.array([x, y, o.half_h]), locs[0].value.replace("_", " ")
    elif rels and len(objs) >= 2 and objs[1][0] is not None:
        r = objs[1][0]
        (dx, dy), _ = G.RELATIONS[rels[0].value]
        dest = np.array([r.pos[0] + dx * G.RELATION_OFFSET, r.pos[1] + dy * G.RELATION_OFFSET, o.half_h])
        where = f"{rels[0].value.replace('_', ' ')} {r.name.replace('_', ' ')}"
    if dest is not None:
        arm = arm_for(o.pos[1])
        if arm and side_arm(dest[1]) not in (arm, None):
            return Task(" ".join(words), "cross", "", {})  # needs the other arm: a hand-over first
        if arm:
            return Task("", "place", "", {arm: ArmGoal("place", None, None, f"{o.name.replace('_', ' ')} -> {where}",
                                                       obj=o.name, dest=dest)})
        return None
    if not (ws & GRAB):
        return None
    if len(set(arms_named)) == 2 and len(objs) >= 2 and objs[1][0] is not None:
        a1 = arms_named[0]
        a2 = "right" if a1 == "left" else "left"
        pair = {a1: o, a2: objs[1][0]}
        return Task("", "dual_pick", "", {a: ArmGoal("pick", None, None, f"pick up {x.name.replace('_', ' ')}", obj=x.name,
                                                     dest=np.array([x.pos[0], x.pos[1], 0.12])) for a, x in pair.items()})
    arm = arm_for(o.pos[1])
    if arm is None:
        return Task(" ".join(words), "middle:" + o.name, "", {})  # in the middle: which arm?
    return Task("", "pick", "", {arm: ArmGoal("pick", None, None, f"pick up {o.name.replace('_', ' ')}", obj=o.name, dest=lift)})


LAST_REASON = [""]  # why the last parse returned None (shown by the test console)


def parse(text: str, layout: Layout, tok: G.Tokenizer, kin=None, q12=None) -> Task | None:
    LAST_REASON[0] = ""
    words, _ = tok.normalize(text)
    if not words:
        return None
    used = [False] * len(words)
    mentions: list[Mention] = []
    _find(words, used, LOC_PHRASES, "loc", mentions)
    _find(words, used, REL_PHRASES, "rel", mentions)
    _find(words, used, {"both": BOTH_PHRASES}, "both", mentions)
    _find(words, used, ARM_PHRASES, "arm", mentions)
    mentions.sort(key=lambda m: m.start)
    arms = [m for m in mentions if m.kind == "arm"]
    goals: dict[str, ArmGoal] = {}
    named = []
    for m in arms:
        if m.value not in named:
            named.append(m.value)
    mt = _manip(words, layout, mentions, [m.value for m in arms])
    if mt is not None:
        if not mt.goals:
            LAST_REASON[0] = mt.group
            return None
        for a in ARMS:
            mt.goals.setdefault(a, ArmGoal("hold", None, None, "stay"))
        mt.text = text
        return mt

    def seg_goal(lo, hi):
        seg = words[lo:hi]
        rels = [m for m in mentions if m.kind == "rel" and lo <= m.start < hi]
        locs = [m for m in mentions if m.kind == "loc" and lo <= m.start < hi]
        return _goal_from(seg, layout, rels, locs)

    def make(mode, target, desc, arm):
        if mode == "home":
            q = HOME_Q.copy()
            q[5] = GRIPPER_CLOSED
            return ArmGoal("home", None, q, "home")
        q = None
        if kin is not None:
            seed = q12[:6] if arm == "left" else q12[6:]
            q, _, _ = kin.solve(arm, target, seed if q12 is not None else HOME_Q, roll=0.0)
            if q is not None:
                q = q.copy()
                q[4], q[5] = 0.0, GRIPPER_OPEN
        return ArmGoal("reach", target, q, desc)

    distinct = []
    for m in arms:
        if m.value not in [d.value for d in distinct]:
            distinct.append(m)
    if len(distinct) >= 2:
        bounds = [m.start for m in distinct] + [len(words)]
        for i, m in enumerate(distinct[:2]):
            g = seg_goal(bounds[i], bounds[i + 1])
            if g is None:
                return None
            goals[m.value] = make(*g, m.value)
    elif len(distinct) == 1:
        g = seg_goal(0, len(words))
        if g is None:
            return None
        goals[distinct[0].value] = make(*g, distinct[0].value)
    else:
        g = seg_goal(0, len(words))
        if g is None:
            return None
        mode, target, desc = g
        if mode == "home":
            for a in ARMS:
                goals[a] = make("home", None, "home", a)
        else:
            arm = side_arm(target[1])
            if arm is None:
                return None
            goals[arm] = make(mode, target, desc, arm)
    for a in ARMS:
        goals.setdefault(a, ArmGoal("hold", None, None, "stay"))
    if any(g.mode == "reach" and g.q_goal is None and kin is not None for g in goals.values()):
        pass  # target out of reach for the expert; still useful as a referee marker
    return Task(text, "user", "", goals)
