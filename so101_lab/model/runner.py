"""Preprocessing, normalisation, checkpoint I/O and closed-loop execution of TinyVLA."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from ..sim.env import HOME_Q
from ..sim.expert import CHUNK, G_STEP, V_STEP
from .policy import PolicyConfig, TinyVLA

Q_CENTER = np.concatenate([HOME_Q, HOME_Q]).astype(np.float32)
Q_SCALE = np.array([0.8, 0.8, 0.8, 0.8, 0.5, 0.5] * 2, dtype=np.float32)
# per-arm aux targets (sim/expert.py): p1 (3), p2 (3), grasp-direction features (4), half width, half height
AUX_CENTER = np.array([0.22, 0.0, 0.07, 0.22, 0.0, 0.07, 0.0, 0.0, 0.0, 0.0, 0.025, 0.02], dtype=np.float32)
AUX_SCALE = np.array([0.12, 0.25, 0.05, 0.12, 0.25, 0.05, 0.7, 0.7, 0.7, 0.7, 0.02, 0.015], dtype=np.float32)
V8_AUX_CENTER = np.array([0.22, 0.0, 0.07, 0.22, 0.0, 0.07, 0.0, 0.0], dtype=np.float32)  # cube-world checkpoints
V8_AUX_SCALE = np.array([0.12, 0.25, 0.05, 0.12, 0.25, 0.05, 0.7, 0.7], dtype=np.float32)
OLD_AUX_CENTER = np.array([0.22, 0.0, 0.09], dtype=np.float32)   # reach-only checkpoints
OLD_AUX_SCALE = np.array([0.12, 0.25, 0.04], dtype=np.float32)


def chunk_scale(horizon: int = CHUNK) -> np.ndarray:
    """(horizon, 12) scale that maps expert chunk deltas into roughly [-1, 1]."""
    k = np.arange(1, horizon + 1, dtype=np.float32)[:, None]
    arm = V_STEP * k * np.ones((1, 5), np.float32)
    grip = np.minimum(G_STEP * k, 0.9) * np.ones((1, 1), np.float32)
    one = np.concatenate([arm, grip], 1)
    return np.concatenate([one, one], 1)


CHUNK_SCALE = chunk_scale()


def images_to_tensor(batch: dict, device, augment: bool = False) -> dict:
    """uint8 HWC images -> normalised float CHW, optional random shift + brightness/contrast."""
    out = {}
    for cam in ("global", "left", "right"):
        x = batch[cam]
        if not torch.is_tensor(x):
            x = torch.from_numpy(np.ascontiguousarray(x))
        x = x.to(device, non_blocking=True)
        if x.dim() == 3:
            x = x.unsqueeze(0)
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        if augment:
            # photometric jitter only: the cameras are fixed, so the absolute image position
            # of an object is exactly the cue the model needs (no random shifts/crops)
            b = x.shape[0]
            gain = 1.0 + 0.12 * (torch.rand(b, 1, 1, 1, device=x.device) * 2 - 1)
            bias = 0.06 * (torch.rand(b, 1, 1, 1, device=x.device) * 2 - 1)
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            x = ((x - mean) * gain + mean + bias).clamp_(0, 1)
        out[cam] = (x - 0.5) / 0.25
    return out


def q_to_tensor(q, device) -> torch.Tensor:
    q = torch.as_tensor(q, dtype=torch.float32, device=device)
    if q.dim() == 1:
        q = q.unsqueeze(0)
    return (q - torch.as_tensor(Q_CENTER, device=device)) / torch.as_tensor(Q_SCALE, device=device)


# ------------------------------------------------------------------------- checkpoints
def save_policy(path: Path, model: TinyVLA, extra: dict | None = None) -> None:
    """Atomic save of weights + config (fp32 .pt), used to hand weights to other processes."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"config": model.cfg.to_dict(), "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "extra": extra or {}}, tmp)
    os.replace(tmp, path)


def load_policy(path: Path, device="cpu") -> tuple[TinyVLA, dict]:
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        meta = json.loads(path.with_suffix(".json").read_text())
        cfg = PolicyConfig.from_dict(meta["config"])
        model = TinyVLA(cfg)
        sd = {k: v.float() for k, v in load_file(str(path)).items()}
        model.load_state_dict(sd)
        extra = meta
    else:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = TinyVLA(PolicyConfig.from_dict(ck["config"]))
        model.load_state_dict(ck["state_dict"])
        extra = ck.get("extra", {})
    return model.to(device).eval(), extra


def export_safetensors(model: TinyVLA, path: Path, meta: dict) -> int:
    from safetensors.torch import save_file
    path = Path(path)
    sd = {k: v.detach().cpu().half().contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(path))
    full = dict(meta)
    full["config"] = model.cfg.to_dict()
    path.with_suffix(".json").write_text(json.dumps(full, indent=2))
    return path.stat().st_size


# ------------------------------------------------------------------------- closed loop
class PolicyRunner:
    """Runs TinyVLA in closed loop.

    control="chunk": end-to-end - execute the predicted joint chunks (temporal ensembling).
    control="goal" : the network's intent head (reach / home / hold) and 3-D target head pick
                     each arm's goal from the cameras + text; inverse kinematics turns the
                     target into joint angles and the same smooth controller as the teacher
                     drives the arm there. Re-estimated every step (closed loop).
    """

    def __init__(self, model: TinyVLA, device="cpu", ensemble_decay: float = 0.35, control: str = "chunk",
                 kin=None, target_smoothing: float = 0.5):
        self.model = model.eval()
        self.device = torch.device(device)
        self.decay = ensemble_decay
        self.scale = torch.as_tensor(CHUNK_SCALE, device=self.device)
        self.history: list[tuple[int, np.ndarray]] = []
        self.t = 0
        self.last = {}
        self.control = control
        self.kin = kin
        self.smooth = target_smoothing
        self._tgt = {}
        self._skills = None
        self._squeeze: dict = {}
        self._prev_grip: dict = {}
        self._latched: dict = {}
        self._grasp_off: dict = {}
        self._dest: dict = {}
        self.lock_dest = True
        self._hold_q: dict = {}

    def reset(self):
        self.history.clear()
        self.t = 0
        self.last = {}
        self._tgt = {}
        self._squeeze = {}
        self._prev_grip = {}
        self._latched = {}
        self._grasp_off = {}
        self._dest = {}
        self._hold_q = {}

    def _goal_action(self, obs: dict, res: dict) -> np.ndarray:
        """Goal read-out: the network says *what* (intent) and *where* (points); the arm's own
        geometry and the shared skill controller decide *how*."""
        from ..sim.env import GRIPPER_CLOSED, GRIPPER_OPEN
        from ..sim.expert import _arm_step
        from ..sim.skills import ArmState, SkillController, SkillTarget
        if self._skills is None:
            self._skills = SkillController(self.kin)
        q = obs["q"]
        out = q.copy()
        for i, arm in enumerate(("left", "right")):
            s = slice(6 * i, 6 * i + 6)
            mode = int(np.argmax(res["mode_prob"][i]))
            aux = res["aux"][i].astype(np.float64)
            grip = q[6 * i + 5]
            prev_grip = self._prev_grip.get(arm, grip)
            self._prev_grip[arm] = grip
            if mode == 2:          # hold: keep still (at the pose where holding began: no gravity creep)
                self._tgt.pop(arm, None)
                anchor = self._hold_q.setdefault(arm, q[s].copy())
                out[s] = anchor
                continue
            self._hold_q.pop(arm, None)
            if mode == 1:          # home
                goal = HOME_Q.copy()
                goal[5] = GRIPPER_CLOSED
                self._tgt.pop(arm, None)
            elif mode == 0:        # reach the predicted 3-D target
                p = aux[:3]
                prev = self._tgt.get(arm)
                p = p if prev is None or len(prev) != 3 else self.smooth * prev + (1 - self.smooth) * p
                self._tgt[arm] = p
                qg, err, _ = self.kin.solve(arm, p, q[s], roll=0.0)
                if qg is None:
                    continue
                goal = qg.copy()
                goal[4], goal[5] = 0.0, GRIPPER_OPEN
            else:                  # pick / place / push with the predicted object + destination
                from ..sim.objects import decode_grasp_yaw
                from ..sim.skills import EMPTY_GRIP
                prev = self._tgt.get(arm)
                pts = aux[:6] if prev is None or len(prev) != 6 else self.smooth * prev + (1 - self.smooth) * aux[:6]
                if prev is not None and len(prev) == 6 and self._squeeze.get(arm) and not self._latched.get(arm):
                    pts = np.r_[prev[:3], pts[3:6]]  # fingers closing: hold the object estimate steady
                # The destination is fixed for the whole task but may stop being visible (the network has
                # no memory): "push it 8 cm left" means from where it WAS - so a push keeps the average of
                # its first 8 predictions; a place freezes its (smoothed) destination once the object is
                # in the hand (the carried object and the arm then cover the view).
                d_mode, d_buf, d_fix = self._dest.get(arm, (None, [], None)) if self.lock_dest else (mode, [], None)
                if d_mode != mode:
                    d_mode, d_buf, d_fix = mode, [], None
                if self.lock_dest and d_fix is None:
                    if mode == 5:
                        d_buf.append(aux[3:6].copy())
                        pts = np.r_[pts[:3], np.mean(d_buf, 0)]
                        if len(d_buf) >= 8:
                            d_fix = np.mean(d_buf, 0)
                    elif self._latched.get(arm):
                        d_fix = pts[3:6].copy()
                elif self.lock_dest:
                    pts = np.r_[pts[:3], d_fix]
                self._dest[arm] = (d_mode, d_buf, d_fix)
                self._tgt[arm] = pts
                sym, psi = decode_grasp_yaw(aux[6:10])
                half_w = float(np.clip(aux[10], 0.006, 0.06))
                half_h = float(np.clip(aux[11], 0.006, 0.045))
                # holding = the jaw stopped part-way while squeezing (with nothing between the fingers it
                # closes past EMPTY_GRIP); latched until the jaw is opened on purpose or closes on nothing
                squeezing = self._squeeze.get(arm, False)
                if squeezing and EMPTY_GRIP < grip < 1.0 and abs(grip - prev_grip) < 0.03:
                    if not self._latched.get(arm):
                        self._grasp_off[arm] = self._tcp(arm, q[s]) - pts[:3]  # where the object sits in the hand
                    self._latched[arm] = True
                if not squeezing or grip <= EMPTY_GRIP or grip >= 1.0:
                    self._latched[arm] = False
                    self._grasp_off.pop(arm, None)
                held = self._latched.get(arm, False)
                tcp = self._tcp(arm, q[s])
                obj = pts[:3]
                if held and arm in self._grasp_off:
                    obj = tcp - self._grasp_off[arm]  # carried: the object moves with the hand (proprioception)
                st = ArmState(q[s], tcp, held)
                tg = SkillTarget(("pick", "place", "push")[mode - 3], obj, psi, pts[3:6], sym == 0,
                                 sym=sym, half_w=half_w, half_h=half_h)
                goal = self._skills.goal(arm, st, tg)
                self._squeeze[arm] = goal[5] < 0.0
            out[s] = _arm_step(q[s], goal)
        return out

    def _tcp(self, arm: str, q6: np.ndarray) -> np.ndarray:
        tcp, _ = self.kin.fk(arm, q6)
        return tcp

    @torch.inference_mode()
    def predict(self, obs: dict, tokens: np.ndarray, want_maps: bool = False) -> dict:
        imgs = images_to_tensor({k: obs[k] for k in ("global", "left", "right")}, self.device)
        qn = q_to_tensor(obs["q"], self.device)
        tok = torch.as_tensor(np.asarray(tokens, dtype=np.int64), device=self.device).unsqueeze(0)
        out = self.model(imgs, qn, tok, return_maps=want_maps)
        rel = (out["chunk"][0].float() * self.scale).cpu().numpy()
        aux = out["aux"][0].float().cpu().numpy()
        mode_prob = torch.softmax(out["mode"][0].float(), -1).cpu().numpy()
        if aux.shape[-1] == 3:  # reach-only checkpoint (before manipulation): old normalisation
            p = aux * OLD_AUX_SCALE + OLD_AUX_CENTER
            aux = np.concatenate([p, p, np.zeros((2, 4), np.float32), np.full((2, 2), 0.02, np.float32)], -1)
            mode_prob = np.concatenate([mode_prob, np.zeros((2, 3), np.float32)], -1)
        elif aux.shape[-1] == 8:  # cube-world manipulation checkpoint: 4-fold yaw only, 4 cm objects
            a8 = aux * V8_AUX_SCALE + V8_AUX_CENTER
            aux = np.concatenate([a8, np.zeros((2, 2), np.float32), np.full((2, 2), 0.02, np.float32)], -1)
        else:
            aux = aux * AUX_SCALE + AUX_CENTER
        res = {"chunk": obs["q"][None, :] + rel, "aux": aux, "mode_prob": mode_prob}
        if want_maps:
            res["maps"] = {k: v[0].float().cpu().numpy() for k, v in out["maps"].items()}
            res["word_attn"] = out["word_attn"][0].float().cpu().numpy()
        return res

    def act(self, obs: dict, tokens: np.ndarray, want_maps: bool = False) -> np.ndarray:
        """Next 12 joint targets (temporal ensemble over chunks predicted in past steps)."""
        res = self.predict(obs, tokens, want_maps)
        self.last = res
        if self.control == "goal" and self.kin is not None:
            self.t += 1
            return self._goal_action(obs, res)
        self.history.append((self.t, res["chunk"]))
        self.history = [(t0, c) for t0, c in self.history if self.t - t0 < len(c)]
        acts, ws = [], []
        for t0, c in self.history:
            age = self.t - t0
            acts.append(c[age])
            ws.append(np.exp(-self.decay * age))
        ws = np.array(ws)[:, None]
        self.t += 1
        return (np.stack(acts) * ws).sum(0) / ws.sum()

    def __call__(self, obs, tokens):
        """Interface used by rollout.run_episode: returns a (1, 12) array."""
        return self.act(obs, tokens)[None, :]
