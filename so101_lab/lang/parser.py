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
from .tasks import ArmGoal, Task, location_target, object_target, relation_target, side_arm

HOME_WORDS = {"home", "rest", "start", "ready", "retract", "reset"}


def _phrases(lst):
    return sorted({tuple(G.tokenize_words(p)) for p in lst if p.strip()}, key=len, reverse=True)


ARM_PHRASES = {a: _phrases(v) for a, v in G.ARM_WORDS.items()}
BOTH_PHRASES = _phrases(G.BOTH_WORDS)
REL_PHRASES = {r: _phrases(p) for r, (_, p) in G.RELATIONS.items()}
LOC_PHRASES = {l: _phrases(p) for l, (_, p, _) in G.LOCATIONS.items()}
COLOR_OF = {w: c for c, ws in G.COLOR_WORDS.items() for w in ws}
SHAPE_OF = {w: s for s, ws in G.SHAPE_WORDS.items() for w in ws}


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


def parse(text: str, layout: Layout, tok: G.Tokenizer, kin=None, q12=None) -> Task | None:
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
            q, _, _ = kin.solve(arm, target, seed if q12 is not None else HOME_Q)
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
