"""Episode runner shared by data workers, the evaluator and the web server."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .lang.grammar import HELDOUT_COMBOS, Tokenizer
from .lang.tasks import MODES, Task, TaskSampler, sample_start_q
from .sim.env import HOME_Q, SUCCESS_RADIUS, BimanualEnv, sample_layout
from .sim.expert import CHUNK, Expert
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
    aux_target: list = field(default_factory=list)  # per-arm goal TCP (2, 3)
    modes: np.ndarray | None = None                  # per-arm mode index (2,)
    success: bool = False
    arm_ok: dict = field(default_factory=dict)
    final_dist: dict = field(default_factory=dict)
    contact: bool = False
    policy_driven: bool = False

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
            "modes": np.tile(self.modes, (n, 1)).astype(np.int8),
            "tokens": np.tile(tokens, (n, 1)).astype(np.int16),
        }


def goal_tcp(env: BimanualEnv, task: Task, arm: str, tcp_start: dict) -> np.ndarray:
    g = task.goals[arm]
    if g.mode == "reach":
        return g.target
    if g.mode == "home":
        return env.home_tcp[arm]
    return tcp_start[arm]


def judge(env: BimanualEnv, task: Task, tcp_start: dict) -> tuple[bool, dict, dict]:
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
        else:
            dist[a] = float(np.linalg.norm(tcp - tcp_start[a]))
            ok[a] = dist[a] < SUCCESS_RADIUS
    return all(ok.values()), ok, dist


# Evaluation suites. Every episode of a suite is generated from its own seed, so all
# checkpoints are measured on exactly the same scenes and instructions.
SUITES = {
    "seen": dict(heldout=False, force=None, groups=None),
    "unseen_phrasing": dict(heldout=True, force=None, groups=None),
    "unseen_objects": dict(heldout=False, force=sorted(HELDOUT_COMBOS),
                           groups={"obj_arm": 0.5, "obj_auto": 0.25, "rel": 0.25}),
}
SUITE_SEED = {"seen": 1_000_000, "unseen_phrasing": 2_000_000, "unseen_objects": 3_000_000}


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


def new_episode(env: BimanualEnv, sampler: TaskSampler, rng: np.random.Generator):
    """Random layout + start pose + feasible task. Returns (task, q_start)."""
    for _ in range(50):
        layout = sample_layout(rng)
        q0 = sample_start_q(rng, env.kin)
        env.reset(layout, q0)
        if env.table_contact():
            continue
        task = sampler.sample(layout, env.q())
        if task is not None:
            return task, env.q()
    raise RuntimeError("could not sample a feasible task")


def run_episode(env: BimanualEnv, task: Task, tokens: np.ndarray, policy=None, beta: float = 1.0,
                rng: np.random.Generator | None = None, record: bool = True, max_steps: int = MAX_STEPS,
                on_step=None) -> EpisodeRecord:
    """Roll out one episode.

    policy: callable(obs, tokens) -> (1, 12) next absolute joint targets, or None for the expert.
    beta: probability that the expert (instead of the policy) drives the whole episode
          (DAgger mixing). The expert's chunk is always recorded as the label.
    """
    rng = rng or np.random.default_rng()
    expert = Expert(task)
    rec = EpisodeRecord(task.text, task.group, task.heldout)
    rec.modes = np.array([MODES.index(task.goals[a].mode) for a in ARMS], dtype=np.int8)
    tcp_start = {a: env.tcp(a) for a in ARMS}
    settle = 0
    use_policy_episode = policy is not None and rng.random() >= beta
    if use_policy_episode and hasattr(policy, "reset"):
        policy.reset()
    rec.policy_driven = use_policy_episode
    for t in range(max_steps):
        obs = env.observe()
        q = obs["q"]
        label = expert.chunk(q)
        if record:
            for k in ("global", "left", "right"):
                rec.images[k].append(obs[k])
            rec.q.append(q)
            rec.chunk.append(label - q[None, :])
            rec.aux_target.append(np.stack([goal_tcp(env, task, a, tcp_start) for a in ARMS]))
        if use_policy_episode:
            action = policy(obs, tokens)[0]
        else:
            action = label[0]
        env.step(action)
        if env.table_contact():
            rec.contact = True
        if on_step is not None:
            on_step(t, env, task)
        if not use_policy_episode:
            if expert.converged(env.q()):
                settle += 1
                if settle > SETTLE_STEPS:
                    break
    rec.success, rec.arm_ok, rec.final_dist = judge(env, task, tcp_start)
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
    rec.modes = np.array([MODES.index(task.goals[a].mode) for a in ARMS], dtype=np.int8)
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
        rec.aux_target.append(np.stack([goal_tcp(env, task, a, {b: env.tcp(b) for b in ARMS}) for a in ARMS]))
    rec.success = True
    return rec
