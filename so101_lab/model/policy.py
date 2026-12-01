"""TinyVLA: a very small vision-language-action policy for the bimanual SO-101.

Inputs  : global camera (3x96x128), left & right wrist cameras (3x64x64),
          12 joint positions, instruction tokens.
Outputs : for each arm, a 1-second chunk of 10 future joint targets (relative to now),
          plus auxiliary predictions: the arm's intent (reach / home / hold / pick / place / push),
          the object or target point, the destination point and the object's orientation.

Design (all parts are small):
  * Text encoder  - word embeddings + 2-layer transformer; two learned "arm queries"
                    cross-attend over the words to extract what the left and the right arm
                    are asked to do (this is what makes two-arm commands work).
  * Vision        - one shared CNN for all three cameras, FiLM-modulated by the instruction
                    so the features focus on the colours/shapes mentioned.
  * Grounding     - per arm and camera, a language-conditioned spatial attention map
                    (soft-argmax) gives image coordinates of "my target" + attended features.
                    These maps are shown live in the web UI.
  * Action head   - shared MLP for both arms (with an arm embedding).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

CAMS = ("global", "left", "right")
ARMS = ("left", "right")


@dataclass
class PolicyConfig:
    vocab_size: int = 131
    max_tokens: int = 32
    chunk: int = 10
    d_text: int = 64
    text_layers: int = 2
    widths: tuple = (32, 64, 128)
    heads: int = 2            # attention heads per arm and camera
    d_key: int = 32
    d_val: int = 32
    d_hidden: int = 768
    n_modes: int = 6
    n_aux: int = 12

    def to_dict(self):
        d = asdict(self)
        d["widths"] = list(self.widths)
        return d

    @staticmethod
    def from_dict(d):
        d = dict(d)
        d.setdefault("n_aux", 3)  # checkpoints from before manipulation
        d["widths"] = tuple(d["widths"])
        return PolicyConfig(**d)


class FiLMBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int, cond_dim: int):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.norm = nn.GroupNorm(8, cout)
        self.film = nn.Linear(cond_dim, 2 * cout)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.residual = cin == cout and stride == 1

    def forward(self, x, cond):
        h = self.norm(self.conv(x))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = h * (1 + gamma[..., None, None]) + beta[..., None, None]
        h = F.silu(h)
        return x + h if self.residual else h


class VisionEncoder(nn.Module):
    def __init__(self, cfg: PolicyConfig, cond_dim: int):
        super().__init__()
        c1, c2, c3 = cfg.widths
        self.stem = nn.Sequential(nn.Conv2d(5, c1, 5, 2, 2, bias=False), nn.GroupNorm(8, c1), nn.SiLU())
        self.blocks = nn.ModuleList([
            FiLMBlock(c1, c2, 2, cond_dim),
            FiLMBlock(c2, c3, 1, cond_dim),
            FiLMBlock(c3, c3, 1, cond_dim),
            FiLMBlock(c3, c3, 1, cond_dim),
        ])
        self.out_dim = c3

    def forward(self, img, cond):
        b, _, h, w = img.shape
        ys = torch.linspace(-1, 1, h, device=img.device, dtype=img.dtype)
        xs = torch.linspace(-1, 1, w, device=img.device, dtype=img.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([gx, gy]).expand(b, 2, h, w)
        x = self.stem(torch.cat([img, coords], 1))
        for blk in self.blocks:
            x = blk(x, cond)
        return x


class TextEncoder(nn.Module):
    def __init__(self, cfg: PolicyConfig):
        super().__init__()
        d = cfg.d_text
        self.emb = nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(cfg.max_tokens, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.enc = nn.TransformerEncoder(layer, cfg.text_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.arm_q = nn.Parameter(torch.randn(2, d) * 0.02)
        self.xattn = nn.MultiheadAttention(d, 4, batch_first=True)

    def forward(self, tokens):
        pad = tokens == 0
        pad_all = pad.all(dim=1)
        pad = pad.clone()
        pad[pad_all, 0] = False  # an empty instruction still attends to one slot
        x = self.emb(tokens) + self.pos[: tokens.shape[1]]
        x = self.norm(self.enc(x, src_key_padding_mask=pad))
        q = self.arm_q.unsqueeze(0).expand(tokens.shape[0], -1, -1)
        arm, word_attn = self.xattn(q, x, x, key_padding_mask=pad, need_weights=True)
        keep = (~pad).unsqueeze(-1).to(x.dtype)
        sent = (x * keep).sum(1) / keep.sum(1).clamp(min=1)
        return arm[:, 0], arm[:, 1], sent, word_attn  # word_attn: (B, 2, L)


class TinyVLA(nn.Module):
    def __init__(self, cfg: PolicyConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_text
        self.text = TextEncoder(cfg)
        self.cam_emb = nn.Embedding(3, 16)
        self.arm_emb = nn.Embedding(2, 16)
        cond_dim = 3 * d + 16
        self.vision = VisionEncoder(cfg, cond_dim)
        c = self.vision.out_dim
        nh, dk, dv = cfg.heads, cfg.d_key, cfg.d_val
        self.key = nn.Conv2d(c, nh * dk, 1)
        self.val = nn.Conv2d(c, nh * dv, 1)
        self.query = nn.Linear(2 * d + 32, nh * dk)
        read_dim = 3 * nh * (2 + dv + 1)
        self.q_in = nn.Sequential(nn.Linear(12, 64), nn.SiLU())
        in_dim = 2 * d + read_dim + 64 + 16
        h = cfg.d_hidden
        self.head = nn.Sequential(nn.Linear(in_dim, h), nn.SiLU(), nn.LayerNorm(h),
                                  nn.Linear(h, h), nn.SiLU(),
                                  nn.Linear(h, cfg.chunk * 6 + cfg.n_aux + cfg.n_modes))

    def forward(self, images: dict, q_norm: torch.Tensor, tokens: torch.Tensor, return_maps: bool = False):
        cfg = self.cfg
        b = q_norm.shape[0]
        e_l, e_r, sent, word_attn = self.text(tokens.long())
        arm_txt = torch.stack([e_l, e_r], 1)  # (B, 2, d)
        nh, dk, dv = cfg.heads, cfg.d_key, cfg.d_val
        reads = {0: [], 1: []}
        maps = {}
        cam_w = self.cam_emb.weight
        # global camera alone, both wrist cameras batched together (same resolution)
        cond_g = torch.cat([e_l, e_r, sent, cam_w[0].expand(b, -1)], -1)
        feats = {"global": self.vision(images["global"], cond_g)}
        cond_w = torch.cat([torch.cat([e_l, e_r, sent, cam_w[1].expand(b, -1)], -1),
                            torch.cat([e_l, e_r, sent, cam_w[2].expand(b, -1)], -1)], 0)
        fw = self.vision(torch.cat([images["left"], images["right"]], 0), cond_w)
        feats["left"], feats["right"] = fw[:b], fw[b:]
        for ci, cam in enumerate(CAMS):
            cam_e = cam_w[ci].expand(b, -1)
            feat = feats[cam]
            _, _, hh, ww = feat.shape
            k = self.key(feat).flatten(2).view(b, nh, dk, hh * ww)
            v = self.val(feat).flatten(2).view(b, nh, dv, hh * ww)
            ys = torch.linspace(-1, 1, hh, device=feat.device, dtype=feat.dtype)
            xs = torch.linspace(-1, 1, ww, device=feat.device, dtype=feat.dtype)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            grid = torch.stack([gx.flatten(), gy.flatten()], -1)  # (HW, 2)
            qv = self.query(torch.cat([arm_txt, sent.unsqueeze(1).expand(-1, 2, -1),
                                       self.arm_emb.weight.unsqueeze(0).expand(b, -1, -1),
                                       cam_e.unsqueeze(1).expand(-1, 2, -1)], -1))  # (B, 2, nh*dk)
            qv = qv.view(b, 2, nh, dk)
            logits = torch.einsum("bahk,bhkn->bahn", qv, k) / dk ** 0.5      # (B, 2, nh, HW)
            attn = logits.float().softmax(-1).to(feat.dtype)
            xy = attn @ grid                                                  # (B, 2, nh, 2)
            val = torch.einsum("bahn,bhvn->bahv", attn, v)                    # (B, 2, nh, dv)
            peak = attn.max(-1).values.unsqueeze(-1) * (hh * ww) ** 0.5
            r = torch.cat([xy, val, peak], -1).flatten(2)                     # (B, 2, nh*(dv+3))
            for ai in range(2):
                reads[ai].append(r[:, ai])
                if return_maps:
                    maps[(ARMS[ai], cam)] = attn[:, ai].mean(1).view(b, hh, ww)
        qf = self.q_in(q_norm)
        outs = []
        for ai in range(2):
            x = torch.cat([arm_txt[:, ai], sent, torch.cat(reads[ai], -1), qf,
                           self.arm_emb.weight[ai].expand(b, -1)], -1)
            outs.append(self.head(x))
        out = torch.stack(outs, 1)  # (B, 2, ...)
        n = cfg.chunk * 6
        chunk = out[..., :n].view(b, 2, cfg.chunk, 6).permute(0, 2, 1, 3).reshape(b, cfg.chunk, 12)
        na = cfg.n_aux
        res = {"chunk": chunk, "aux": out[..., n:n + na], "mode": out[..., n + na:]}
        if return_maps:
            res["maps"] = maps
            res["word_attn"] = word_attn
        return res


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
