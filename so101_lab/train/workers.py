"""Worker processes: simulation data generation, DAgger rollouts, evaluation and live view.

All workers render with MuJoCo's EGL backend on the GPU and run the (tiny) policy on CPU
with one thread, so the four allotted CPU cores are shared without oversubscription.
"""
from __future__ import annotations

import json
import os
import queue
import time
import traceback
from pathlib import Path

import numpy as np

MODE_EXPERT, MODE_DAGGER, MODE_EVAL, MODE_PAUSE = 0, 1, 2, 3
MODE_NAMES = {MODE_EXPERT: "expert demos", MODE_DAGGER: "DAgger rollouts", MODE_EVAL: "final evaluation",
              MODE_PAUSE: "paused"}


class Control:
    """Shared control block between the pipeline and its workers."""

    def __init__(self, ctx):
        self.mode = ctx.Value("i", MODE_EXPERT)
        self.beta = ctx.Value("d", 1.0)
        self.version = ctx.Value("i", -1)
        self.iteration = ctx.Value("i", 0)
        self.stop = ctx.Event()


_TERM = [False]


def _on_term(signum, frame):
    """SIGTERM (app / computer stopping) reaches every process at once. A worker must not die in
    the middle of sending an episode (the trainer would block on the half-written message and never
    save): it finishes the current episode and exits at the next loop check."""
    _TERM[0] = True


def _stopping(ctl) -> bool:
    return _TERM[0] or ctl.stop.is_set()


def _init_process(threads: int = 1, nice: int = 0):
    import signal
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.environ.setdefault("MUJOCO_GL", "egl")
    if nice:
        try:
            os.nice(nice)
        except OSError:
            pass
    import torch
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


def _load_runner(policy_path: Path, kin=None, control: str = "goal", decay=0.35):
    from ..model.runner import PolicyRunner, load_policy
    model, extra = load_policy(policy_path, "cpu")
    return PolicyRunner(model, "cpu", ensemble_decay=decay, control=control, kin=kin), extra


def prepare_eval_appearance(env, suite: str, index: int) -> None:
    """Evaluation scenes look canonical, except the 'new_looks' suite (randomised, but fixed per episode)."""
    if suite == "new_looks":
        env.randomize_appearance(np.random.default_rng(9_000_000 + index), strength=1.0)
    else:
        env.restore_appearance()


# ----------------------------------------------------------------------------- data worker
def _pick_group(rng, groups: tuple) -> str:
    from ..lang.tasks import GROUP_WEIGHTS
    w = np.array([GROUP_WEIGHTS[g] for g in groups], float)
    return groups[int(rng.choice(len(groups), p=w / w.sum()))]


def run_eval_job(env, runner, job, rng, tok, policy_wrapper=None, on_step=None) -> dict:
    """One evaluation episode: job = (suite, index, control[, tag])."""
    from ..rollout import eval_episode, run_episode
    suite, index, control = job[:3]
    tag = job[3] if len(job) > 3 else "final"
    runner.control = control
    prepare_eval_appearance(env, suite, index)
    task = eval_episode(env, suite, index)
    pol = policy_wrapper(runner) if policy_wrapper else runner
    rec = run_episode(env, task, tok.encode(task.text), policy=pol, beta=0.0, rng=rng, record=False, on_step=on_step)
    return dict(suite=suite, index=index, control=control, tag=tag, text=task.text, group=task.group,
                template=task.template, success=rec.success, arm_ok=rec.arm_ok, dist=rec.final_dist,
                contact=rec.contact)


def data_worker(wid: int, seed: int, out_q, job_q, ctl: Control, policy_path: str, all_data: bool = False,
                randomize: float = 0.8, reach_share: float = 0.3, record_every: int = 2,
                approach_share: float = 0.25, friction_range=None):
    try:
        _init_process(1, nice=5)
        from ..lang.grammar import Tokenizer
        from ..lang.tasks import MANIP_GROUPS, REACH_GROUPS, TaskSampler
        from ..rollout import kinematic_samples, manip_approach_samples, new_episode, run_episode
        from ..sim.env import BimanualEnv

        rng = np.random.default_rng(seed)
        env = BimanualEnv(render_policy=True, seed=seed)
        tok = Tokenizer()
        sampler = TaskSampler(rng, env.kin, all_data=all_data)
        runner, version = None, -1
        policy_path = Path(policy_path)
        t_demo, t_dagger = 0.0, 0.0
        n_reach, n_manip, n_appr = 0, 0, 0   # samples produced per category (keeps the data mix balanced)
        APPROACH_GROUPS = ("pick", "pick_auto", "place", "stack", "push", "dual_pick")
        out_q.put(("hello", wid, os.getpid()))
        while not _stopping(ctl):
            mode = ctl.mode.value
            if mode == MODE_PAUSE:
                time.sleep(0.2)
                continue
            if mode in (MODE_DAGGER, MODE_EVAL) and ctl.version.value != version and policy_path.exists():
                runner, extra = _load_runner(policy_path, env.kin)
                version = ctl.version.value
            if mode == MODE_EVAL:
                try:
                    job = job_q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if runner is None:
                    job_q.put(job)
                    time.sleep(0.5)
                    continue
                env.set_friction_scale(1.0)   # evaluation always at nominal friction
                out_q.put(("eval_result", wid, run_eval_job(env, runner, job, rng, tok)))
                continue
            if rng.random() < randomize:
                env.randomize_appearance(rng)
            else:
                env.restore_appearance()
            # random grip/sliding friction per episode (sim-to-real: real pads and objects vary)
            if friction_range:
                env.set_friction_scale(rng.uniform(*friction_range))
            # the share of reach samples is kept near `reach_share` (manipulation episodes give ~10x
            # more samples per episode than reach ones; without this, reaching would be forgotten)
            tot = n_reach + n_manip + n_appr + 1
            reach = n_reach < reach_share * tot
            approach = not reach and n_appr < approach_share * tot
            group = _pick_group(rng, REACH_GROUPS if reach else APPROACH_GROUPS if approach else MANIP_GROUPS)
            try:
                task, _ = new_episode(env, sampler, rng, group=group)
            except RuntimeError:
                continue  # no feasible task of this kind in 80 random scenes: draw another kind
            tokens = tok.encode(task.text)
            t0 = time.time()
            # DAgger: ~20 % of the worker's time rolls out the learner (physics); the rest makes fresh
            # expert demos (keeps scene diversity high, prevents overfitting).
            if mode == MODE_DAGGER and runner is not None and not approach and t_dagger <= 0.25 * t_demo:
                runner.control = "goal" if rng.random() < 0.5 else "chunk"
                rec = run_episode(env, task, tokens, policy=runner, beta=ctl.beta.value, rng=rng,
                                  record_every=record_every, cut_invalid=True)
                t_dagger += time.time() - t0
                if rec.contact and not rec.policy_driven:
                    continue
                if len(rec) == 0:
                    continue
                kind = ("dagger_" + runner.control) if rec.policy_driven else "expert"
            elif approach:
                # approach phase without physics (objects at rest): many scenes per second
                rec = manip_approach_samples(env, task, tokens, rng)
                t_demo += time.time() - t0
                kind = "approach"
                if len(rec) == 0:
                    continue
            elif task.manipulation:
                # physics demo (contacts matter); half of them with small joint noise so the
                # data also shows how the teacher recovers from errors (DART). Failed demos are dropped.
                rec = run_episode(env, task, tokens, rng=rng, noise=0.02 if rng.random() < 0.5 else 0.0,
                                  record_every=record_every)
                t_demo += time.time() - t0
                kind = "demo"
                if not rec.success or len(rec) == 0:
                    continue
            else:
                rec = kinematic_samples(env, task, tokens, rng)
                t_demo += time.time() - t0
                kind = "kinematic"
                if len(rec) == 0:
                    continue
            if kind == "approach":
                n_appr += len(rec)
            elif task.manipulation:
                n_manip += len(rec)
            else:
                n_reach += len(rec)
            meta = dict(group=task.group, n=len(rec), success=rec.success, policy=rec.policy_driven, kind=kind,
                        contact=rec.contact, version=version, manip=task.manipulation)
            out_q.put(("episode", wid, rec.arrays(tokens), meta))
        env.close()
    except Exception:
        out_q.put(("error", wid, traceback.format_exc()))


# ----------------------------------------------------------------------------- evaluator
def evaluator(seed: int, out_q, job_q, ctl: Control, policy_path: str, live_dir: str,
              suite_sizes: dict, step_period: float = 0.05):
    """Scores every published checkpoint on fixed episodes and streams the live view."""
    try:
        _init_process(1, nice=2)
        from ..lang.grammar import Tokenizer
        from ..rollout import eval_episode, judge, run_episode
        from ..sim.env import BimanualEnv
        from ..sim.scene import ARMS
        from ..viz import atomic_write, camera_strip, write_live

        env = BimanualEnv(render_policy=True, render_display=True, seed=seed)
        tok = Tokenizer()
        policy_path, live_dir = Path(policy_path), Path(live_dir)
        runner, version, extra = None, -1, {}
        out_q.put(("hello", "eval", os.getpid()))
        history: list[dict] = []
        last_write = [0.0]

        def make_step_cb(task, suite, idx, n_eps, period):
            def cb(t, env_, task_):
                now = time.time()
                last = runner.last if runner is not None else {}
                preds = None
                if "aux" in last:
                    modes_ = [int(np.argmax(last["mode_prob"][i])) for i in range(2)]
                    preds = {a: (last["aux"][i][3:6] if modes_[i] in (4, 5) else last["aux"][i][:3])
                             for i, a in enumerate(ARMS)}
                targets = {a: (g.target if g.mode == "reach" else env_.home_tcp[a] if g.mode == "home"
                               else g.dest if g.dest is not None else None)
                           for a, g in task_.goals.items()}
                env_.set_markers(targets, preds)
                if now - last_write[0] >= 0.09:
                    last_write[0] = now
                    obs = env_.observe()
                    strip = camera_strip(obs, last.get("maps"))
                    meta = dict(source="training-eval", text=task_.text, group=task_.group, step=t + 1,
                                control=runner.control if runner is not None else None,
                                suite=suite, episode=idx + 1, episodes=n_eps, version=version,
                                iteration=extra.get("iteration"), goals=task_.summary(),
                                modes={a: [round(float(x), 3) for x in last["mode_prob"][i]] for i, a in enumerate(ARMS)}
                                if "mode_prob" in last else None,
                                word_attn=last["word_attn"].round(3).tolist() if "word_attn" in last else None,
                                words=tok.normalize(task_.text)[0], history=history[-12:], time=now)
                    write_live(live_dir, env_.render_display(), strip, meta)
                    # full simulation state for the native MuJoCo viewer (mirrors this episode in 3-D)
                    atomic_write(live_dir / "sim.json", json.dumps(dict(
                        time=now, text=task_.text, group=task_.group, suite=suite, episode=idx + 1,
                        iteration=extra.get("iteration"), step=t + 1,
                        objects=[[o.name, o.color, o.shape] for o in env_.layout.objects],
                        slots=[env_.slot_of.get(o.name) for o in env_.layout.objects],
                        qpos=env_.data.qpos.tolist(), mocap_pos=env_.data.mocap_pos.tolist(),
                        history=history[-6:])))
                if period > 0:
                    time.sleep(max(0.0, period - (time.time() - now)))
            return cb

        class MapRunner:
            """Ask the policy for attention maps too (only the evaluator visualises them)."""
            def __init__(self, r):
                self.r = r
            def reset(self):
                self.r.reset()
            def __call__(self, obs, tokens):
                return self.r.act(obs, tokens, want_maps=True)[None, :]

        while not _stopping(ctl):
            mode = ctl.mode.value
            if mode == MODE_EVAL:
                # help with the final evaluation, still streaming the live view
                if ctl.version.value != version and policy_path.exists():
                    runner, extra = _load_runner(policy_path, env.kin)
                    version = ctl.version.value
                try:
                    job = job_q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if runner is None:
                    job_q.put(job)
                    time.sleep(0.5)
                    continue
                suite, index = job[0], job[1]
                holder = {}

                def cb(t, env_, task_, _s=suite, _i=index):
                    if "cb" not in holder:
                        holder["cb"] = make_step_cb(task_, _s, _i, 0, 0.0)
                    holder["cb"](t, env_, task_)
                res = run_eval_job(env, runner, job, np.random.default_rng(index), tok, MapRunner, cb)
                out_q.put(("eval_result", "eval", res))
                history.append(dict(text=res["text"], success=res["success"]))
                continue
            if not policy_path.exists() or ctl.version.value < 0:
                time.sleep(0.5)
                continue
            if ctl.version.value != version:
                runner, extra = _load_runner(policy_path, env.kin)
                version = ctl.version.value
            results = {"goal": [], "chunk": []}
            n_seen = suite_sizes.get("seen", 24)
            n_total = 2 * n_seen
            k = 0
            aborted = False
            for i in range(n_seen):
                for control in ("goal", "chunk"):
                    if _stopping(ctl) or ctl.mode.value == MODE_EVAL or \
                            (ctl.mode.value == MODE_PAUSE and ctl.version.value != version):
                        aborted = True  # stop, final evaluation, or newer final weights to score first
                        break
                    runner.control = control
                    env.restore_appearance()
                    task = eval_episode(env, "seen", i)
                    tokens = tok.encode(task.text)
                    period = 0.0 if ctl.mode.value == MODE_PAUSE else step_period
                    rec = run_episode(env, task, tokens, policy=MapRunner(runner), beta=0.0, record=False,
                                      on_step=make_step_cb(task, "seen", k, n_total, period))
                    k += 1
                    results[control].append(rec.success)
                    history.append(dict(text=task.text, success=rec.success, control=control))
                if aborted:
                    break
            if not aborted:
                out_q.put(("eval", "eval", dict(version=version, iteration=extra.get("iteration"),
                                                stage=extra.get("stage"),
                                                success_seen_goal=float(np.mean(results["goal"])),
                                                success_seen_chunk=float(np.mean(results["chunk"])),
                                                success_seen=float(max(np.mean(results["goal"]), np.mean(results["chunk"]))),
                                                episodes=n_seen, version_evaluated=version)))
        env.close()
    except Exception:
        out_q.put(("error", "eval", traceback.format_exc()))
