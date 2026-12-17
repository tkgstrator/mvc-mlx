"""Bounded-lookahead causal ContentVec student ``ContentStudent-L20`` for streaming MVC.

Why: zero-retrain streaming of the offline 94.4 M ContentVec collapses at L <= 20 ms (-0.9..-1.1 UTMOS) and still loses
0.22 UTMOS at 40 ms, so the offline layer-12 features are distilled into a causal ~10.4 M Transformer.

Architecture (10.4 M parameters, every op is MLX friendly: Linear / LayerNorm / depthwise Conv1d / softmax attention / GELU)::

    16 kHz mono [B, N]
      -> trailing 128-bin Slaney log-mel (CausalLogMel of the RMVPE student; frame t sees samples < (t+1)*160 only)
      -> Linear(128, 320) + LayerNorm
      -> 8 x pre-LN causal Transformer block (d=320, 5 heads x 64, ffn 1280):
             x += dwconv_k7(LN(x))                      causal positional conv (left pad 6, no RoPE)
             x += g_a * SlidingWindowAttn(LN(x))        band-causal mask (i >= j) & (i - j < 60)  -> 600 ms of past
             x += g_f * FFN(LN(x))                      Linear -> GELU -> Linear, LayerScale gamma init 0.1
      -> per-lookahead head (20 / 40 ms = 2 / 4 frames):  LN(320) -> Linear(320, 768)  = 100 Hz offline ContentVec

Frame ``t`` of the head with delay ``d`` is predicted from backbone state ``min(t + d, T - 1)`` so it depends on samples
``< (t + 1 + d) * 160`` and on nothing later. ``step`` / ``flush`` is a stateful streaming implementation (per-layer
ring-buffer K/V cache of 60 frames + 6-frame conv cache + 480-sample trailing STFT PCM + ``d``-frame pending buffer) that
matches ``forward`` numerically.

The head regresses the RAW offline feature (no normalisation of the output) so the kNN bank / ``MVCBaseNet`` conditioning
see the exact Stage-1 feature scale.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from neon_vc.mvc_rmvpe_student import CausalLogMel

HOP = 160
FRAME_MS = 10
CONTENT_DIM = 768


@lru_cache(maxsize=32)
def _band_mask(t: int, window: int, device_str: str) -> torch.Tensor:
    i = torch.arange(t, device=device_str).unsqueeze(1)
    j = torch.arange(t, device=device_str).unsqueeze(0)
    return (i >= j) & ((i - j) < window)


class SlidingWindowAttention(nn.Module):
    """Causal multi-head self-attention restricted to the last ``window`` frames (itself included)."""

    def __init__(self, dim: int, heads: int, window: int):
        super().__init__()
        assert dim % heads == 0
        self.heads, self.hd, self.window = heads, dim // heads, window
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def _split(self, x: torch.Tensor):
        B, n, _ = x.shape
        q, k, v = self.qkv(x).view(B, n, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)  # each [B, H, n, hd]
        return q, k, v

    def _merge(self, o: torch.Tensor) -> torch.Tensor:
        B, H, n, hd = o.shape
        return self.proj(o.transpose(1, 2).reshape(B, n, H * hd))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, T, C]
        q, k, v = self._split(x)
        mask = _band_mask(x.size(1), self.window, str(x.device))
        return self._merge(F.scaled_dot_product_attention(q, k, v, attn_mask=mask))

    def step(self, x: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor):
        """``x`` [B, n, C] new frames; ``kc``/``vc`` [B, H, c, hd] last (<= window) cached keys / values."""
        q, k, v = self._split(x)
        n, c = x.size(1), kc.size(2)
        K, V = torch.cat((kc, k), dim=2), torch.cat((vc, v), dim=2)
        qpos = torch.arange(c, c + n, device=x.device).unsqueeze(1)
        kpos = torch.arange(c + n, device=x.device).unsqueeze(0)
        mask = (qpos >= kpos) & ((qpos - kpos) < self.window)
        o = F.scaled_dot_product_attention(q, K, V, attn_mask=mask)
        return self._merge(o), K[:, :, -self.window:], V[:, :, -self.window:]


class CausalTransformerBlock(nn.Module):
    def __init__(self, dim: int = 320, heads: int = 5, ffn: int = 1280, window: int = 60, pos_kernel: int = 7,
                 layer_scale: float = 0.1):
        super().__init__()
        self.pos_pad = pos_kernel - 1
        self.norm_pos = nn.LayerNorm(dim)
        self.pos = nn.Conv1d(dim, dim, pos_kernel, groups=dim)  # left padding applied manually
        self.norm_attn = nn.LayerNorm(dim)
        self.attn = SlidingWindowAttention(dim, heads, window)
        self.norm_ffn = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, ffn)
        self.fc2 = nn.Linear(ffn, dim)
        self.gamma_attn = nn.Parameter(layer_scale * torch.ones(dim))
        self.gamma_ffn = nn.Parameter(layer_scale * torch.ones(dim))

    def _ffn(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.gamma_ffn * self.fc2(F.gelu(self.fc1(self.norm_ffn(x))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, T, C]
        y = self.norm_pos(x)
        x = x + self.pos(F.pad(y.transpose(1, 2), (self.pos_pad, 0))).transpose(1, 2)
        x = x + self.gamma_attn * self.attn(self.norm_attn(x))
        return self._ffn(x)

    def step(self, x: torch.Tensor, st: dict):
        y = self.norm_pos(x)
        yc = torch.cat((st["conv"], y), dim=1)
        st["conv"] = yc[:, -self.pos_pad:]
        x = x + self.pos(yc.transpose(1, 2)).transpose(1, 2)
        a, st["k"], st["v"] = self.attn.step(self.norm_attn(x), st["k"], st["v"])
        x = x + self.gamma_attn * a
        return self._ffn(x)


class _Head(nn.Module):
    def __init__(self, dim: int, out: int = CONTENT_DIM):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, out)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc(self.norm(h))


class FrameGroupNorm2d(nn.Module):
    """Per-frame GroupNorm over (C, F) ONLY — zero temporal mixing, exact batch/streaming parity."""

    def __init__(self, groups: int, channels: int, eps: float = 1e-5):
        super().__init__()
        self.groups = groups
        self.channels = channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, C, T, F]
        B, C, T, Fdim = x.shape
        y = x.permute(0, 2, 1, 3).contiguous().view(B * T, C, Fdim)
        y = F.group_norm(y, self.groups, self.weight, self.bias, self.eps)
        return y.view(B, T, C, Fdim).permute(0, 2, 1, 3).contiguous()


class CausalConv2dMelStem(nn.Module):
    """Frequency-equivariant causal 2D-Conv mel stem (100% MLX Conv2d native, zero future leakage).

    Maps [B, T, n_mels] -> [B, T, dim] via 3 causal-time / stride-2-freq 2D conv stages + Linear projection.
    """

    def __init__(self, n_mels: int, dim: int):
        super().__init__()
        assert n_mels % 8 == 0, f"n_mels={n_mels} must be divisible by 8 for conv2d stem"
        self.n_mels = n_mels
        self.c1 = nn.Conv2d(1, 32, kernel_size=(3, 5), stride=(1, 2), padding=(0, 2))
        self.n1 = FrameGroupNorm2d(8, 32)
        self.c2 = nn.Conv2d(32, 64, kernel_size=(3, 5), stride=(1, 2), padding=(0, 2))
        self.n2 = FrameGroupNorm2d(8, 64)
        self.c3 = nn.Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 2), padding=(0, 1))
        self.n3 = FrameGroupNorm2d(8, 64)
        self.proj = nn.Linear(64 * (n_mels // 8), dim)
        self.norm = nn.LayerNorm(dim)

    def init_state(self, batch: int, device, dtype) -> list:
        z = lambda *s: torch.zeros(*s, device=device, dtype=dtype)  # noqa: E731
        return [
            z(batch, 1, 2, self.n_mels),
            z(batch, 32, 2, self.n_mels // 2),
            z(batch, 64, 2, self.n_mels // 4),
        ]

    def forward(self, feats: torch.Tensor) -> torch.Tensor:  # [B, T, n_mels]
        x = feats.unsqueeze(1)  # [B, 1, T, F]
        for conv, norm in ((self.c1, self.n1), (self.c2, self.n2), (self.c3, self.n3)):
            x = F.silu(norm(conv(F.pad(x, (0, 0, 2, 0)))))
        B, C, T, Fdim = x.shape
        x = x.permute(0, 2, 1, 3).contiguous().view(B, T, C * Fdim)
        return self.norm(self.proj(x))

    def step(self, feats: torch.Tensor, caches: list) -> torch.Tensor:  # [B, nf, n_mels]
        x = feats.unsqueeze(1)
        for i, (conv, norm) in enumerate(((self.c1, self.n1), (self.c2, self.n2), (self.c3, self.n3))):
            xc = torch.cat((caches[i], x), dim=2)
            caches[i] = xc[:, :, -2:, :]
            x = F.silu(norm(conv(xc)))
        B, C, T, Fdim = x.shape
        x = x.permute(0, 2, 1, 3).contiguous().view(B, T, C * Fdim)
        return self.norm(self.proj(x))


class ContentStudent(nn.Module):
    def __init__(self, dim: int = 320, blocks: int = 8, heads: int = 5, ffn: int = 1280, window_frames: int = 60,
                 pos_kernel: int = 7, lookaheads_ms: Sequence[int] = (20, 40), n_mels: int = 128,
                 layer_scale: float = 0.1, stem_type: str = "linear", aux_block_idx: Optional[int] = None):
        super().__init__()
        self.cfg = dict(dim=dim, blocks=blocks, heads=heads, ffn=ffn, window_frames=window_frames, pos_kernel=pos_kernel,
                        lookaheads_ms=tuple(int(m) for m in lookaheads_ms), n_mels=n_mels, layer_scale=layer_scale,
                        stem_type=str(stem_type), aux_block_idx=(None if aux_block_idx is None else int(aux_block_idx)))
        self.dim, self.window = dim, window_frames
        self.heads_n, self.head_dim = heads, dim // heads
        self.lookaheads_ms = tuple(int(m) for m in lookaheads_ms)
        self.stem_type = str(stem_type)
        self.aux_block_idx = None if aux_block_idx is None else int(aux_block_idx)
        for m in self.lookaheads_ms:
            if m % FRAME_MS:
                raise ValueError(f"lookahead {m} ms is not a multiple of {FRAME_MS} ms")
        self.mel = CausalLogMel(n_mels=n_mels)
        if self.stem_type == "linear":
            self.stem = nn.Linear(n_mels, dim)
            self.stem_norm = nn.LayerNorm(dim)
        elif self.stem_type == "conv2d":
            self.stem = CausalConv2dMelStem(n_mels, dim)
            self.stem_norm = nn.Identity()
        else:
            raise ValueError(f"Unknown stem_type={self.stem_type!r} (expected 'linear' or 'conv2d')")
        self.blocks = nn.ModuleList([CausalTransformerBlock(dim, heads, ffn, window_frames, pos_kernel, layer_scale)
                                     for _ in range(blocks)])
        self.heads = nn.ModuleList([_Head(dim) for _ in self.lookaheads_ms])
        self.aux_heads = (
            nn.ModuleList([_Head(dim) for _ in self.lookaheads_ms])
            if self.aux_block_idx is not None else None
        )

    # ----------------------------------------------------------------------------- helpers
    def delay_frames(self, lookahead_ms: int) -> int:
        return int(lookahead_ms) // FRAME_MS

    def head_index(self, lookahead_ms: int) -> int:
        try:
            return self.lookaheads_ms.index(int(lookahead_ms))
        except ValueError:
            raise ValueError(f"lookahead_ms={lookahead_ms} not in configured heads {self.lookaheads_ms}") from None

    def best_head_ms(self, budget_ms: int) -> int:
        """Largest configured head whose delay fits in ``budget_ms`` (falls back to the smallest head)."""
        ok = [m for m in self.lookaheads_ms if m <= budget_ms]
        return max(ok) if ok else min(self.lookaheads_ms)

    @staticmethod
    def _shift(h: torch.Tensor, d: int) -> torch.Tensor:
        """State used for frame t is ``min(t + d, T - 1)``."""
        if d <= 0:
            return h
        return torch.cat((h[:, d:], h[:, -1:].expand(-1, min(d, h.size(1)), -1)), dim=1)[:, :h.size(1)]

    def backbone(self, feats: torch.Tensor, return_aux: bool = False):
        x = self.stem_norm(self.stem(feats))
        h_aux = None
        for idx, blk in enumerate(self.blocks):
            x = blk(x)
            if return_aux and self.aux_block_idx is not None and (idx + 1) == self.aux_block_idx:
                h_aux = x
        return (x, h_aux) if return_aux else x

    # ----------------------------------------------------------------------------- batch API
    def forward_all(self, w16: torch.Tensor, return_aux: bool = False):
        """All heads from ONE shared causal backbone pass -> ``{ms: [B, T, 768]}`` with ``T = N // 160``."""
        if w16.dim() == 1:
            w16 = w16.unsqueeze(0)
        mel = self.mel(w16)
        if return_aux and self.aux_heads is not None:
            h, h_aux = self.backbone(mel, return_aux=True)
            out = {ms: head(self._shift(h, self.delay_frames(ms))) for ms, head in zip(self.lookaheads_ms, self.heads)}
            aux = {ms: head(self._shift(h_aux, self.delay_frames(ms))) for ms, head in zip(self.lookaheads_ms, self.aux_heads)}
            return out, aux
        h = self.backbone(mel)
        return {ms: head(self._shift(h, self.delay_frames(ms))) for ms, head in zip(self.lookaheads_ms, self.heads)}

    def forward(self, w16: torch.Tensor, lookahead_ms: int = 20) -> torch.Tensor:
        if w16.dim() == 1:
            w16 = w16.unsqueeze(0)
        h = self.backbone(self.mel(w16))
        return self.heads[self.head_index(lookahead_ms)](self._shift(h, self.delay_frames(lookahead_ms)))

    # ----------------------------------------------------------------------------- streaming API
    def init_state(self, batch: int = 1, device=None, dtype=torch.float32) -> dict:
        device = device or next(self.parameters()).device
        z = lambda *s: torch.zeros(*s, device=device, dtype=dtype)  # noqa: E731
        st = {
            "pcm": torch.zeros(batch, self.mel.history, device=device, dtype=torch.float32),
            "layers": [{"conv": z(batch, blk.pos_pad, self.dim),
                        "k": z(batch, self.heads_n, 0, self.head_dim), "v": z(batch, self.heads_n, 0, self.head_dim)}
                       for blk in self.blocks],
            "pend": z(batch, 0, self.dim),
            "n_states": 0, "n_emitted": 0,
        }
        if self.stem_type == "conv2d":
            st["stem"] = self.stem.init_state(batch, device, dtype)
        return st

    def _emit(self, h_sel: torch.Tensor, lookahead_ms: int) -> torch.Tensor:
        return self.heads[self.head_index(lookahead_ms)](h_sel)

    @torch.no_grad()
    def step(self, w16_chunk: torch.Tensor, state: dict, lookahead_ms: int = 20) -> torch.Tensor:
        """Feed any number of new samples; returns ``[B, m, 768]`` for the ``m`` frames that became final (``m == 0`` while
        the lookahead is filling). Emitted frames are frozen and match :meth:`forward` numerically."""
        if w16_chunk.dim() == 1:
            w16_chunk = w16_chunk.unsqueeze(0)
        d = self.delay_frames(lookahead_ms)
        x = torch.cat((state["pcm"], w16_chunk.float()), dim=1)
        B = x.size(0)
        nf = max(0, (x.size(1) - self.mel.history) // HOP)
        if nf == 0:
            state["pcm"] = x
            return x.new_zeros(B, 0, CONTENT_DIM)
        feats = self.mel.from_padded(x[:, : nf * HOP + self.mel.history])
        state["pcm"] = x[:, nf * HOP:]
        h = self.stem.step(feats, state["stem"]) if self.stem_type == "conv2d" else self.stem_norm(self.stem(feats))
        for blk, st in zip(self.blocks, state["layers"]):
            h = blk.step(h, st)
        pend = torch.cat((state["pend"], h), dim=1)
        state["n_states"] += nf
        m = max(0, pend.size(1) - d)
        if m == 0:
            state["pend"] = pend
            return x.new_zeros(B, 0, CONTENT_DIM)
        out = self._emit(pend[:, d:d + m], lookahead_ms)
        state["pend"] = pend[:, m:]
        state["n_emitted"] += m
        return out

    @torch.no_grad()
    def flush(self, state: dict, lookahead_ms: int = 20) -> torch.Tensor:
        """End of stream: emit the last ``d`` frames, deterministically clamping to the final backbone state."""
        pend = state["pend"]
        n, B = pend.size(1), pend.size(0)
        if n == 0:
            return pend.new_zeros(B, 0, CONTENT_DIM)
        d = self.delay_frames(lookahead_ms)
        idx = (torch.arange(n, device=pend.device) + d).clamp(max=n - 1)
        out = self._emit(pend[:, idx], lookahead_ms)
        state["pend"] = pend[:, :0]
        state["n_emitted"] += n
        return out

    # ----------------------------------------------------------------------------- io
    @classmethod
    def from_checkpoint(cls, path: str, device="cpu", key: str = "model") -> "ContentStudent":
        ck = torch.load(path, map_location="cpu", weights_only=True)
        cfg = dict(ck["config"])
        cfg["lookaheads_ms"] = tuple(cfg["lookaheads_ms"])
        model = cls(**cfg)
        model.load_state_dict(ck[key], strict=True)
        return model.to(device).eval().requires_grad_(False)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# --------------------------------------------------------------------------------------------- distillation loss
def content_loss_single(pred: torch.Tensor, target: torch.Tensor, delta_cos_w: float = 0.0) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Distillation loss for one head: ``L1 + 1.0 * (1 - cos) + 0.25 * L1(d/dt) [+ delta_cos_w * (1 - cos(d/dt))]``."""
    T = min(pred.size(1), target.size(1))
    pred, target = pred[:, :T].float(), target[:, :T].float()
    l1 = F.l1_loss(pred, target)
    cos = (1.0 - F.cosine_similarity(pred, target, dim=-1)).mean()
    dp, dt = pred[:, 1:] - pred[:, :-1], target[:, 1:] - target[:, :-1]
    dl1 = F.l1_loss(dp, dt)
    total = l1 + 1.0 * cos + 0.25 * dl1
    parts = {"l1": l1.detach(), "cos_loss": cos.detach(), "dl1": dl1.detach()}
    if delta_cos_w > 0.0 and dp.size(1) > 0:
        dcos = (1.0 - F.cosine_similarity(dp, dt, dim=-1)).mean()
        total = total + delta_cos_w * dcos
        parts["dcos"] = dcos.detach()
    return total, parts


def content_distill_loss(outputs: Dict[int, torch.Tensor], target: torch.Tensor, delta_cos_w: float = 0.0):
    """Mean over lookahead heads of :func:`content_loss_single`; returns ``(loss, parts)`` with per-head and mean parts."""
    total, parts = 0.0, {}
    agg: Dict[str, float] = {}
    for ms, pred in outputs.items():
        l, p = content_loss_single(pred, target, delta_cos_w=delta_cos_w)
        total = total + l
        parts[f"loss_{ms}"] = l.detach()
        for k, v in p.items():
            agg[k] = agg.get(k, 0.0) + v / len(outputs)
    parts.update(agg)
    return total / len(outputs), parts
