"""Episode runner shared by data workers, the evaluator and the web server."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .lang.grammar import HELDOUT_COMBOS, Tokenizer
from .lang.tasks import MANIP_GROUPS, MODES, Task, TaskSampler, sample_start_q
from .sim.env import HOME_Q, SUCCESS_RADIUS, BimanualEnv, sample_layout
from .sim.expert import CHUNK, N_AUX, Expert, TaskExpert
from .sim.scene import ARMS

MAX_STEPS = 40          # 4 s at 10 Hz
SETTLE_STEPS = 4        # expert demos keep recording this many steps after converging


@dataclass
class EpisodeRecord:
    text: str
    group: str
    heldout: bool
    images: dict = field(default_factory=lambda: {"global": [], "left": [], "right": []})
    q: list = field(default_factory=list)
    chunk: list = field(default_factory=list)      # expert chunk relative to q  (CHUNK, 12)
    aux_target: list = field(default_factory=list)  # per arm (2, N_AUX): p1, p2, grasp direction, size
    modes: list = field(default_factory=list)       # per-step, per-arm mode index (2,)
    success: bool = False
    arm_ok: dict = field(default_factory=dict)
    final_dist: dict = field(default_factory=dict)
    contact: bool = False
    policy_driven: bool = False
    invalid: bool = False

    def __len__(self):
        return len(self.q)

    def arrays(self, tokens: np.ndarray) -> dict:
        n = len(self.q)
        return {
            "global": np.stack(self.images["global"]).astype(np.uint8),
            "left": np.stack(self.images["left"]).astype(np.uint8),
            "right": np.stack(self.images["right"]).astype(np.uint8),
            "q": np.stack(self.q).astype(np.float32),
            "chunk": np.stack(self.chunk).astype(np.float32),
            "aux": np.stack(self.aux_target).astype(np.float32),
            "modes": np.stack(self.modes).astype(np.int8),
            "tokens": np.tile(tokens, (n, 1)).astype(np.int16),
        }


def goal_tcp(env: BimanualEnv, task: Task, arm: str, tcp_start: dict) -> np.ndarray:
    g = task.goals[arm]
    if g.mode == "reach":
        return g.target
    if g.mode == "home":
        return env.home_tcp[arm]
    return tcp_start[arm]


def judge(env: BimanualEnv, task: Task, tcp_start: dict, obj_start: dict | None = None) -> tuple[bool, dict, dict]:
    """Success per arm. Distances are in metres (object error for manipulation)."""
    ok, dist = {}, {}
    for a in ARMS:
        g = task.goals[a]
        tcp = env.tcp(a)
        if g.mode == "reach":
            dist[a] = float(np.linalg.norm(tcp - g.target))
            ok[a] = dist[a] < SUCCESS_RADIUS
        elif g.mode == "home":
            dist[a] = float(np.linalg.norm(tcp - env.home_tcp[a]))
            ok[a] = dist[a] < SUCCESS_RADIUS
        elif g.mode == "hold":
            dist[a] = float(np.linalg.norm(tcp - tcp_start[a]))
            ok[a] = dist[a] < SUCCESS_RADIUS
        else:
            c = env.obj_pos(g.obj)
            half = c[2] if obj_start is None else obj_start[g.obj][2]
            if g.mode == "pick":
                dist[a] = float(max(0.0, (half + 0.05) - c[2]))
                ok[a] = env.held(a, g.obj) and c[2] > half + 0.05
            elif g.mode == "place":
                dist[a] = float(np.linalg.norm(c - g.dest))
                ok[a] = (np.hypot(*(c[:2] - g.dest[:2])) < SUCCESS_RADIUS and abs(c[2] - g.dest[2]) < 0.015
                         and env.holder(g.obj) is None)
                if g.base is not None and obj_start is not None:
                    ok[a] = ok[a] and np.hypot(*(env.obj_pos(g.base)[:2] - obj_start[g.base][:2])) < 0.02
            else:  # push
                dist[a] = float(np.hypot(*(c[:2] - g.dest[:2])))
                ok[a] = dist[a] < SUCCESS_RADIUS and c[2] < half + 0.01
    if task.group == "give":  # success = the receiver ends up holding it, lifted
        recv = [a for a in ARMS if task.goals[a].receive_from][0]
        giver = task.goals[recv].receive_from
        ok[giver] = ok[recv]
    ok = {a: bool(v) for a, v in ok.items()}
    return bool(all(ok.values())), ok, dist


# Evaluation suites. Every episode of a suite is generated from its own seed, so all
# checkpoints are measured on exactly the same scenes and instructions.
SUITES = {
    "seen": dict(heldout=False, force=None, groups=None),
    "unseen_phrasing": dict(heldout=True, force=None, groups=None),
    "unseen_objects": dict(heldout=False, force=sorted(HELDOUT_COMBOS),
                           groups={"obj_arm": 0.2, "obj_auto": 0.1, "rel": 0.1, "pick": 0.2, "pick_auto": 0.1,
                                   "place": 0.2, "push": 0.1}),
    "new_looks": dict(heldout=False, force=None, groups=None),  # randomised lighting/colours/camera pose
}
SUITE_SEED = {"seen": 1_000_000, "unseen_phrasing": 2_000_000, "unseen_objects": 3_000_000, "new_looks": 4_000_000}


def eval_episode(env: BimanualEnv, suite: str, index: int):
    spec = SUITES[suite]
    rng = np.random.default_rng(SUITE_SEED[suite] + index)
    force = spec["force"]
    sampler = TaskSampler(rng, env.kin, heldout=spec["heldout"], group_weights=spec["groups"],
                          force_targets=set(force) if force else None)
    for _ in range(100):
        include = [force[int(rng.integers(len(force)))]] if force else None
        layout = sample_layout(rng, include=include)
        env.reset(layout, sample_start_q(rng, env.kin))
        if env.table_contact():
            continue
        task = sampler.sample(layout, env.q())
        if task is not None:
            return task
    raise RuntimeError("could not sample an evaluation task")


def new_episode(env: BimanualEnv, sampler: TaskSampler, rng: np.random.Generator, group: str | None = None,
                types: tuple | None = None):
    """Random layout + start pose + feasible task (of `group` if given). Returns (task, q_start)."""
    for _ in range(80):
        layout = sample_layout(rng, types=types)
        q0 = sample_start_q(rng, env.kin)
        env.reset(layout, q0)
        if env.table_contact():
            continue
        task = sampler.sample(layout, env.q(), group=group)
        if task is not None:
            return task, env.q()
    raise RuntimeError(f"could not sample a feasible task (group {group})")


def invalid_scene(env: BimanualEnv, task: Task) -> bool:
    """An object of the task fell off the table or an upright object was knocked over: the
    teacher's grasp assumes objects lying the way they were put down, so labels stop being valid."""
    from .sim.objects import type_of
    for g in task.goals.values():
        if g.obj is None:
            continue
        t = type_of(g.obj)
        if env.obj_pos(g.obj)[2] < t.half_h - 0.03:
            return True
        if not t.rolls and env.obj_tilt(g.obj) > 0.6:
            return True
    return False


def run_episode(env: BimanualEnv, task: Task, tokens: np.ndarray, policy=None, beta: float = 1.0,
                rng: np.random.Generator | None = None, record: bool = True, max_steps: int | None = None,
                on_step=None, noise: float = 0.0, record_every: int = 1, cut_invalid: bool = False) -> EpisodeRecord:
    """Roll out one episode (physics).

    policy: callable(obs, tokens) -> (1, 12) next absolute joint targets, or None for the expert.
    beta: probability that the expert (instead of the policy) drives the whole episode
          (DAgger mixing). The expert's labels are always recorded.
    noise: std of joint noise added to the expert's executed actions (DART); labels stay clean.
    """
    rng = rng or np.random.default_rng()
    max_steps = max_steps or task.max_steps
    expert = TaskExpert(task, env.kin)
    rec = EpisodeRecord(task.text, task.group, task.heldout)
    tcp_start = {a: env.tcp(a) for a in ARMS}
    obj_start = {o.name: env.obj_pos(o.name) for o in env.layout.objects}
    settle = 0
    use_policy_episode = policy is not None and rng.random() >= beta
    if use_policy_episode and hasattr(policy, "reset"):
        policy.reset()
    rec.policy_driven = use_policy_episode
    for t in range(max_steps):
        rec_now = record and t % record_every == 0
        obs = env.observe() if (rec_now or use_policy_episode) else {"q": env.q()}  # render only when needed
        q = obs["q"]
        label, modes, aux = expert.label(env, q, tcp_start)
        if rec_now:
            for k in ("global", "left", "right"):
                rec.images[k].append(obs[k])
            rec.q.append(q)
            rec.chunk.append(label - q[None, :])
            rec.aux_target.append(aux)
            rec.modes.append(modes)
        if use_policy_episode:
            action = policy(obs, tokens)[0]
        else:
            action = label[0].copy()
            if noise > 0:
                for j in range(2):
                    action[6 * j:6 * j + 5] += rng.normal(0, noise, 5)
        env.step(action)
        if env.table_contact():
            rec.contact = True
        if cut_invalid and task.manipulation and invalid_scene(env, task):
            rec.invalid = True
            break
        if on_step is not None:
            on_step(t, env, task)
        done, _, _ = judge(env, task, tcp_start, obj_start)
        if done:
            settle += 1
            if settle > SETTLE_STEPS:
                break
        else:
            settle = 0
    rec.success, rec.arm_ok, rec.final_dist = judge(env, task, tcp_start, obj_start)
    return rec


def kinematic_samples(env: BimanualEnv, task: Task, tokens: np.ndarray, rng: np.random.Generator,
                      n_samples: int = 8, noise: float = 0.05, p_noise: float = 0.5,
                      max_path: int = 60) -> EpisodeRecord:
    """Fast expert data: the teacher's joint path is computed without physics and only a few
    states along it are rendered. Some states are perturbed (DART-style noise injection) and
    labelled by the teacher from there, which teaches the policy to recover from small errors.

    Valid because the teacher is a state-feedback law and the policy sees only images + joints:
    a sample is (render at q, q, teacher chunk from q), identical to what a physics rollout
    passing through q would record.
    """
    from .lang.tasks import MODES
    expert = Expert(task)
    q = env.q()
    path = [q]
    for _ in range(max_path):
        q = expert.next_q(q)
        path.append(q)
        if expert.converged(q):
            break
    path += [path[-1]] * 3
    k = min(n_samples, len(path))
    # spread samples over the path; the last third (fine positioning) gets extra weight
    w = np.ones(len(path))
    w[2 * len(path) // 3:] = 2.0
    idx = np.sort(rng.choice(len(path), size=k, replace=False, p=w / w.sum()))
    rec = EpisodeRecord(task.text, task.group, task.heldout)
    modes = np.array([MODES.index(task.goals[a].mode) for a in ARMS], dtype=np.int8)
    for i in idx:
        qs = path[i].copy()
        if rng.random() < p_noise:
            for j in range(2):
                qs[6 * j:6 * j + 5] += rng.normal(0, noise, 5)
                qs[6 * j + 5] += rng.normal(0, 2 * noise)
        qs = env.clip_q(qs)
        env.set_q(qs)
        if env.table_contact():
            continue
        obs = env.observe()
        q_now = obs["q"]
        label = expert.chunk(q_now)
        for c in ("global", "left", "right"):
            rec.images[c].append(obs[c])
        rec.q.append(q_now)
        rec.chunk.append(label - q_now[None, :])
        pts = [goal_tcp(env, task, a, {b: env.tcp(b) for b in ARMS}) for a in ARMS]
        rec.aux_target.append(np.stack([np.r_[p, p, np.zeros(N_AUX - 6)] for p in pts]).astype(np.float32))
        rec.modes.append(modes)
    rec.success = True
    return rec


def _arm_touches_object(env: BimanualEnv) -> bool:
    """Any arm geom in contact with any object (after mj_forward)."""
    objs = {env.h.slot_body[k] for k in range(len(env.layout.objects))}
    arms = env.h.arm_body_ids["left"] | env.h.arm_body_ids["right"]
    for i in range(env.data.ncon):
        c = env.data.contact[i]
        b1, b2 = env.model.geom_bodyid[c.geom1], env.model.geom_bodyid[c.geom2]
        if (b1 in arms and b2 in objs) or (b2 in arms and b1 in objs):
            return True
    return False


def manip_approach_samples(env: BimanualEnv, task: Task, tokens: np.ndarray, rng: np.random.Generator,
                           n_samples: int = 8, noise: float = 0.04, p_noise: float = 0.5,
                           max_path: int = 70) -> EpisodeRecord:
    """Fast manipulation data for the approach phase: until a finger touches the object, nothing
    moves but the arms, so the teacher's path can be computed without physics (each state set
    directly) and only a few states per scene are rendered - many more scenes per second than
    physics episodes. The path stops before any contact or before the jaw starts to close; some
    states are perturbed (DART) and relabelled by the teacher. Valid for the same reason as
    kinematic_samples: the teacher is a state-feedback law and objects are at rest."""
    expert = TaskExpert(task, env.kin)
    tcp_start = {a: env.tcp(a) for a in ARMS}
    q = env.q()
    path = []
    manip_idx = [i for i, a in enumerate(ARMS) if task.goals[a].mode in ("pick", "place", "push")]
    for _ in range(max_path):
        env.set_q(q)
        if env.table_contact() or _arm_touches_object(env):
            break
        label, modes, aux = expert.label(env, q, tcp_start)
        path.append(q.copy())
        nxt = label[0]
        if any(nxt[6 * i + 5] < q[6 * i + 5] - 0.05 and q[6 * i + 5] > 1.0 for i in manip_idx):
            break  # the jaw starts closing on the object: contact physics from here on
        if np.abs(nxt - q).max() < 1e-3:
            break
        q = nxt
    rec = EpisodeRecord(task.text, task.group, task.heldout)
    if len(path) < 2:
        return rec
    k = min(n_samples, len(path))
    w = np.ones(len(path))
    w[2 * len(path) // 3:] = 2.0  # fine positioning near the object gets more samples
    idx = np.sort(rng.choice(len(path), size=k, replace=False, p=w / w.sum()))
    for i in idx:
        qs = path[i].copy()
        if rng.random() < p_noise:
            for j in range(2):
                qs[6 * j:6 * j + 5] += rng.normal(0, noise, 5)
        qs = env.clip_q(qs)
        env.set_q(qs)
        if env.table_contact() or _arm_touches_object(env):
            continue
        obs = env.observe()
        q_now = obs["q"]
        label, modes, aux = expert.label(env, q_now, tcp_start)
        for c in ("global", "left", "right"):
            rec.images[c].append(obs[c])
        rec.q.append(q_now)
        rec.chunk.append(label - q_now[None, :])
        rec.aux_target.append(aux)
        rec.modes.append(modes)
    rec.success = True
    return rec
