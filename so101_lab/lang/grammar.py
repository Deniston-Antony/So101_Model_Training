"""Instruction language for the bimanual SO-101 workstation.

All words, phrases and sentence templates here were written for this project. The
generator combines them into a very large number of distinct instructions. A fixed subset
of templates and two colour/shape combinations are held out from training; they are only
used to measure how well the model generalises to phrasing and objects it never saw.

Spatial conventions (as seen from behind the robots, i.e. from the robots' point of view):
  left / right      +y / -y         ("the left arm" is the arm at +y)
  far / back        +x, away from the robots
  near / front      -x, towards the robots ("in front of the cube" = between robot and cube)
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

# --------------------------------------------------------------------------- words
COLOR_WORDS = {
    "red": ["red"],
    "green": ["green"],
    "blue": ["blue"],
    "yellow": ["yellow"],
    "purple": ["purple", "violet"],
    "orange": ["orange"],
}
SHAPE_WORDS = {
    "cube": ["cube", "block", "box", "brick"],
    "ball": ["ball", "sphere", "orb", "marble"],
    "cylinder": ["cylinder", "can", "tube", "drum", "pillar"],
}
GENERIC_OBJECT = ["one", "object", "thing", "item", "piece"]

ARM_WORDS = {
    "left": ["left arm", "left hand", "left gripper", "left robot", "left manipulator",
             "arm on the left", "robot on the left", "left side arm", "left"],
    "right": ["right arm", "right hand", "right gripper", "right robot", "right manipulator",
              "arm on the right", "robot on the right", "right side arm", "right"],
}
BOTH_WORDS = ["both arms", "both hands", "both robots", "both grippers", "the two arms", "each arm", "all arms"]

# Relations: name -> (unit offset direction in the table plane, phrases)
RELATIONS = {
    "left_of": ((0.0, 1.0), ["to the left of", "left of", "on the left side of", "just left of"]),
    "right_of": ((0.0, -1.0), ["to the right of", "right of", "on the right side of", "just right of"]),
    "front_of": ((-1.0, 0.0), ["in front of", "on the near side of", "just in front of", "before"]),
    "behind": ((1.0, 0.0), ["behind", "on the far side of", "beyond", "just behind", "past"]),
}
RELATION_OFFSET = 0.07

# Table locations: name -> ((x, y) of the TCP target, phrases, arms that can reach it)
LOCATIONS = {
    "far_left": ((0.31, 0.30), ["far left corner", "back left corner", "top left corner", "far left"], ("left",)),
    "far_center": ((0.32, 0.0), ["far side of the table", "back of the table", "far center", "back center", "far middle"], ("left", "right")),
    "far_right": ((0.31, -0.30), ["far right corner", "back right corner", "top right corner", "far right"], ("right",)),
    "mid_left": ((0.22, 0.33), ["left side of the table", "left edge of the table", "middle left", "left middle"], ("left",)),
    "center": ((0.22, 0.0), ["center of the table", "middle of the table", "table center", "centre of the table", "center"], ("left", "right")),
    "mid_right": ((0.22, -0.33), ["right side of the table", "right edge of the table", "middle right", "right middle"], ("right",)),
    "near_left": ((0.13, 0.31), ["near left corner", "front left corner", "bottom left corner", "near left"], ("left",)),
    "near_center": ((0.13, 0.0), ["near side of the table", "front of the table", "near center", "front center", "near middle"], ("left", "right")),
    "near_right": ((0.13, -0.31), ["near right corner", "front right corner", "bottom right corner", "near right"], ("right",)),
}

HOME_PHRASES = ["go home", "return home", "go back home", "return to the start", "go back to the start position",
                "return to the rest position", "go to the ready pose", "rest", "retract", "reset", "come back home"]

VERB_TRANSITIVE = ["move", "bring", "send", "take", "guide", "steer", "position", "put", "place", "drive"]
VERB_INTRANSITIVE = ["go", "move", "head", "travel", "navigate", "hover", "reach", "get", "come"]
PREP = ["to", "towards", "toward", "over", "above", "onto", "over to", "up to"]
PREFIX = ["", "", "", "please ", "now ", "robot, ", "okay ", "hey robot, ", "could you ", "can you ",
          "i need you to ", "go ahead and ", "would you ", "please can you "]
SUFFIX = ["", "", "", " please", " now", " thanks", " carefully", " for me", " straight away"]

# Colour/shape combinations never used as targets during training (generalisation test).
HELDOUT_COMBOS = {"purple_cylinder", "orange_cube"}

# --------------------------------------------------------------------------- templates
# {arm} arm phrase, {obj} object phrase, {rel} relation, {loc} location, {vt}/{vi} verbs, {p} prep.
# Templates whose id is in HELDOUT_TEMPLATES are used only for evaluation.
T_OBJ_ARM = [
    "{pre}move the {arm} {p} the {obj}{suf}",
    "{pre}{vt} the {arm} {p} the {obj}{suf}",
    "{arm}, {vi} {p} the {obj}{suf}",
    "{pre}use the {arm} to reach the {obj}{suf}",
    "{pre}reach the {obj} with the {arm}{suf}",
    "{pre}hover the {arm} above the {obj}{suf}",
    "{arm} {p} {obj}",
    "i want the {arm} above the {obj}{suf}",
    "the {arm} should go to the {obj}{suf}",
    "{pre}get the {arm} over the {obj}{suf}",
    "{obj}, {arm}{suf}",                                   # held out
    "let the {arm} visit the {obj}{suf}",                 # held out
    "with the {arm}, {vi} {p} the {obj}{suf}",            # held out
]
T_OBJ_AUTO = [
    "{pre}{vi} {p} the {obj}{suf}",
    "{pre}reach the {obj}{suf}",
    "{pre}hover over the {obj}{suf}",
    "{pre}find the {obj}{suf}",
    "the {obj}{suf}",
    "{pre}move to the {obj}{suf}",
    "{pre}send an arm to the {obj}{suf}",
    "{pre}use the closest arm to reach the {obj}{suf}",
    "whichever arm is closer, {vi} {p} the {obj}{suf}",  # held out
    "{pre}visit the {obj}{suf}",                          # held out
]
T_REL = [
    "{pre}move the {arm} {rel} the {obj}{suf}",
    "{arm}, {vi} {rel} the {obj}{suf}",
    "{pre}{vt} the {arm} {rel} the {obj}{suf}",
    "{pre}place the {arm} {rel} the {obj}{suf}",
    "{arm} {rel} {obj}",
    "{pre}hover {rel} the {obj} with the {arm}{suf}",    # held out
]
T_REL_AUTO = [
    "{pre}{vi} {rel} the {obj}{suf}",
    "{pre}move {rel} the {obj}{suf}",
    "{pre}hover {rel} the {obj}{suf}",                    # held out
]
T_LOC = [
    "{pre}move the {arm} to the {loc}{suf}",
    "{arm}, {vi} to the {loc}{suf}",
    "{pre}{vt} the {arm} to the {loc}{suf}",
    "{arm} to {loc}",
    "{pre}send the {arm} over to the {loc}{suf}",
    "{pre}hover the {arm} over the {loc}{suf}",           # held out
]
T_LOC_AUTO = [
    "{pre}{vi} to the {loc}{suf}",
    "{pre}move to the {loc}{suf}",
    "{pre}hover over the {loc}{suf}",                     # held out
]
T_HOME_ARM = [
    "{arm}, {home}{suf}",
    "{pre}send the {arm} home{suf}",
    "{pre}return the {arm} to its rest position{suf}",
    "{pre}move the {arm} back home{suf}",
    "{arm} {home}",
    "{pre}bring the {arm} back to the ready pose{suf}",  # held out
]
T_HOME_BOTH = [
    "{both}, {home}{suf}",
    "{pre}{home}{suf}",
    "{pre}send {both} home{suf}",
    "{pre}move {both} back home{suf}",
    "everyone {home}{suf}",                                # held out
]
# two-arm templates: {a1}/{a2} arm phrases, {g1}/{g2} goal phrases ("to the red cube", "home", ...)
T_DUAL = [
    "{pre}move the {a1} {g1} and the {a2} {g2}{suf}",
    "{a1} {g1} and {a2} {g2}",
    "{pre}send the {a1} {g1} while the {a2} goes {g2}{suf}",
    "{a1}: {g1}, {a2}: {g2}",
    "{pre}move the {a1} {g1}, then the {a2} {g2}{suf}",
    "{pre}{vt} the {a1} {g1} and {vt2} the {a2} {g2}{suf}",
    "the {a1} goes {g1} and the {a2} goes {g2}{suf}",     # held out
    "{a1} {g1} plus {a2} {g2}",                           # held out
]

TEMPLATE_GROUPS = {
    "obj_arm": (T_OBJ_ARM, 3), "obj_auto": (T_OBJ_AUTO, 2), "rel": (T_REL, 1), "rel_auto": (T_REL_AUTO, 1),
    "loc": (T_LOC, 1), "loc_auto": (T_LOC_AUTO, 1), "home_arm": (T_HOME_ARM, 1), "home_both": (T_HOME_BOTH, 1),
    "dual": (T_DUAL, 2),
}  # value: (templates, number of held-out templates at the end of the list)


def _split_templates(group: str, heldout: bool | None) -> list[str]:
    """heldout=False: training templates, True: held-out templates, None: all of them."""
    tmpl, n_hold = TEMPLATE_GROUPS[group]
    if heldout is None:
        return list(tmpl)
    return tmpl[len(tmpl) - n_hold:] if heldout else tmpl[:len(tmpl) - n_hold]


# --------------------------------------------------------------------------- vocabulary
SPECIAL = ["<pad>", "<unk>"]
MAX_TOKENS = 32


def _all_text() -> list[str]:
    pieces = []
    for d in (COLOR_WORDS, SHAPE_WORDS, ARM_WORDS):
        for v in d.values():
            pieces += v
    pieces += GENERIC_OBJECT + BOTH_WORDS + HOME_PHRASES + VERB_TRANSITIVE + VERB_INTRANSITIVE + PREP + PREFIX + SUFFIX
    for _, phrases in RELATIONS.values():
        pieces += phrases
    for _, phrases, _ in LOCATIONS.values():
        pieces += phrases
    for group in TEMPLATE_GROUPS.values():
        pieces += group[0]
    return pieces


def tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def build_vocab() -> list[str]:
    words = set()
    for p in _all_text():
        words.update(w for w in tokenize_words(re.sub(r"\{[a-z0-9]+\}", " ", p)))
    return SPECIAL + sorted(words)


def _edit_distance(a: str, b: str, limit: int) -> int:
    """Damerau (optimal string alignment) distance: swapped neighbours ("rigth") count as one edit."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


class Tokenizer:
    """Word-level tokenizer with typo correction for words typed by people."""

    def __init__(self, vocab: list[str] | None = None):
        self.vocab = vocab or build_vocab()
        self.index = {w: i for i, w in enumerate(self.vocab)}
        self._cache: dict[str, str | None] = {}

    def __len__(self) -> int:
        return len(self.vocab)

    def correct(self, word: str) -> str | None:
        if word in self.index:
            return word
        if word in self._cache:
            return self._cache[word]
        best, best_d = None, 99
        limit = 1 if len(word) <= 5 else 2
        if len(word) >= 3:
            for v in self.vocab[len(SPECIAL):]:
                d = _edit_distance(word, v, limit)
                if d < best_d:
                    best, best_d = v, d
        out = best if best_d <= limit else None
        self._cache[word] = out
        return out

    def normalize(self, text: str) -> tuple[list[str], list[str]]:
        """Returns (normalized words, notes about corrections / unknown words)."""
        out, notes = [], []
        for w in tokenize_words(text):
            c = self.correct(w)
            if c is None:
                notes.append(f"unknown word '{w}' ignored")
                continue
            if c != w:
                notes.append(f"'{w}' read as '{c}'")
            out.append(c)
        return out, notes

    def encode(self, text: str) -> np.ndarray:
        words, _ = self.normalize(text)
        ids = [self.index.get(w, 1) for w in words][:MAX_TOKENS]
        arr = np.zeros(MAX_TOKENS, dtype=np.int16)
        arr[:len(ids)] = ids
        return arr


# --------------------------------------------------------------------------- phrase builders
@dataclass
class Phrase:
    text: str
    template: str


class Phraser:
    def __init__(self, rng: np.random.Generator, heldout: bool = False):
        self.rng = rng
        self.heldout = heldout

    def pick(self, items):
        return items[int(self.rng.integers(len(items)))]

    def obj_phrase(self, color: str, shape: str, unique_color: bool, unique_shape: bool) -> str:
        options = [f"{self.pick(COLOR_WORDS[color])} {self.pick(SHAPE_WORDS[shape])}"] * 4
        if unique_color:
            options.append(f"{self.pick(COLOR_WORDS[color])} {self.pick(GENERIC_OBJECT)}")
        if unique_shape:
            options.append(self.pick(SHAPE_WORDS[shape]))
        return self.pick(options)

    def arm_phrase(self, arm: str) -> str:
        return self.pick(ARM_WORDS[arm])

    def fill(self, template: str, **slots) -> str:
        slots.setdefault("pre", self.pick(PREFIX))
        slots.setdefault("suf", self.pick(SUFFIX))
        slots.setdefault("vt", self.pick(VERB_TRANSITIVE))
        slots.setdefault("vt2", self.pick(VERB_TRANSITIVE))
        slots.setdefault("vi", self.pick(VERB_INTRANSITIVE))
        slots.setdefault("p", self.pick(PREP))
        slots.setdefault("home", self.pick(HOME_PHRASES))
        slots.setdefault("both", self.pick(BOTH_WORDS))
        text = template.format(**slots)
        text = re.sub(r"\s+", " ", text).strip()
        # light surface variation: capitalisation and final punctuation
        r = self.rng.random()
        if r < 0.25:
            text = text[0].upper() + text[1:]
        if self.rng.random() < 0.2:
            text += self.pick([".", "!", "."])
        return text

    def template(self, group: str) -> str:
        return self.pick(_split_templates(group, self.heldout))


def example_sentences(n: int = 30, seed: int = 0) -> list[str]:
    """A quick sample of generated instructions (shown in the web UI)."""
    from ..sim.env import sample_layout  # local import to avoid a cycle
    from .tasks import TaskSampler
    rng = np.random.default_rng(seed)
    sampler = TaskSampler(rng)
    out = []
    while len(out) < n:
        layout = sample_layout(rng)
        task = sampler.sample(layout, None)
        if task is not None:
            out.append(task.text)
    return out
