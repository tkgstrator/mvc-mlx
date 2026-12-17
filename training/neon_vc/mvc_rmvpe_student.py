"""Bounded-lookahead causal RMVPE-distilled pitch student for streaming MVC.

Architecture (3.1 M parameters)::

    16 kHz mono [B, N]
      -> trailing 128-bin Slaney log-mel (win 640 / n_fft 1024 / hop 160; frame t sees samples < (t+1)*160 only)
      -> Linear(128, 256) + LayerNorm
      -> 10 x causal depthwise ConvNeXt block (k=5, left-only padding 4*d, dilations 1,2,4,8,16,1,2,4,8,16)
      -> per-delay heads (delay 0/2/4 frames = 0/20/40 ms): salience logits [B, T, 360] + UV logit [B, T]

Frame ``t`` of the head with delay ``d`` is predicted from backbone state ``min(t + d, T - 1)``, i.e. it depends on
samples ``< (t + 1 + d) * 160`` and never on anything later (edge frames deterministically clamp to the last state).

The 360-bin / 9-bin weighted-cent decode is bit-for-bit the one of :class:`neon_vc.mvc_rmvpe.BatchedRMVPE`.
``step`` / ``flush`` give a stateful streaming implementation (ring-buffer conv caches + trailing PCM buffer) that
matches ``forward`` numerically.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torchaudio.functional import melscale_fbanks

HOP = 160                       # 16 kHz samples per 100 Hz frame
FRAME_MS = 10
N_BINS = 360
CENTS_BASE = 1997.3794084376191  # cents of bin 0 (RMVPE convention)
DEFAULT_DILATIONS = (1, 2, 4, 8, 16, 1, 2, 4, 8, 16)


# --------------------------------------------------------------------------------------------- decode helpers
def _cents_pad(device) -> torch.Tensor:
    cents = 20.0 * torch.arange(N_BINS, dtype=torch.float32, device=device) + CENTS_BASE
    return F.pad(cents, (4, 4), value=0.0)


def decode_cents_from_probs(prob: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
    """Exact RMVPE 9-bin local weighted average (cents) around ``center`` [B, T] of ``prob`` [B, T, 360].

    Differentiable w.r.t. ``prob`` (``center`` is an integer index tensor)."""
    p = prob.float()
    p_pad = F.pad(p, (4, 4), value=0.0)
    offsets = torch.arange(-4, 5, device=p.device, dtype=torch.long)
    idx = (center.long() + 4).unsqueeze(-1) + offsets          # [B, T, 9]
    w = torch.gather(p_pad, -1, idx)
    c = _cents_pad(p.device)[idx]
    return (w * c).sum(-1) / w.sum(-1).clamp_min(1e-8)


def cents_to_hz(cents: torch.Tensor) -> torch.Tensor:
    return 10.0 * torch.pow(2.0, cents / 1200.0)


def decode_local_cents(salience_logits: torch.Tensor, teacher_peak_idx: torch.Tensor) -> torch.Tensor:
    """Differentiable student cents decoded in the 9-bin window around the *teacher* peak (training loss helper)."""
    return decode_cents_from_probs(torch.sigmoid(salience_logits.float()), teacher_peak_idx)


def fill_unvoiced_linear(hz: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """Same linear unvoiced-gap fill as ``BatchedRMVPE._fill_unvoiced_linear``."""
    B, T = hz.shape
    v = uv > 0.5
    if bool(v.all()):
        return hz
    t_idx = torch.arange(T, device=hz.device).unsqueeze(0).expand(B, T)
    left_i = torch.where(v, t_idx, torch.full_like(t_idx, -1)).cummax(dim=1).values
    right_rev = torch.where(v.flip(1), t_idx.flip(1), torch.full_like(t_idx, T))
    right_i = (T - 1) - (T - 1 - right_rev).cummax(dim=1).values.flip(1)
    has_l, has_r = left_i >= 0, right_i < T
    li, ri = left_i.clamp(0, T - 1), right_i.clamp(0, T - 1)
    hl, hr = torch.gather(hz, 1, li), torch.gather(hz, 1, ri)
    span = (ri - li).clamp_min(1).float()
    alpha = ((t_idx - li).float() / span).clamp(0.0, 1.0)
    interp = hl * (1.0 - alpha) + hr * alpha
    out = torch.where(has_l & has_r, interp, torch.where(has_l, hl, torch.where(has_r, hr, hz)))
    return torch.where(v, hz, out)


# --------------------------------------------------------------------------------------------- frontend
class CausalLogMel(nn.Module):
    """Trailing (zero-lookahead) 128-bin Slaney log-mel.

    Frame ``t`` = Hann(640) window over padded samples ``[160 t, 160 t + 640)`` where the signal is left-padded with
    ``win - hop = 480`` zeros, i.e. original samples ``[160 t - 480, 160 (t + 1))``. ``T = N // 160`` frames.
    """

    def __init__(self, sr: int = 16000, n_fft: int = 1024, win_length: int = 640, hop_length: int = HOP,
                 n_mels: int = 128, fmin: float = 30.0, fmax: float = 8000.0):
        super().__init__()
        self.n_fft, self.win, self.hop = n_fft, win_length, hop_length
        self.history = win_length - hop_length  # 480 samples of left context carried across stream chunks
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)
        fb = melscale_fbanks(n_freqs=n_fft // 2 + 1, f_min=fmin, f_max=fmax, n_mels=n_mels, sample_rate=sr,
                             norm="slaney", mel_scale="slaney")  # [F, M]
        self.register_buffer("fb", fb, persistent=False)

    @torch.no_grad()
    def from_padded(self, xp: torch.Tensor) -> torch.Tensor:
        """``xp`` [B, history + k*hop (+rem)] already carrying its 480-sample left context -> [B, T, 128]."""
        with torch.autocast(device_type=xp.device.type, enabled=False):
            frames = xp.float().unfold(1, self.win, self.hop) * self.window          # [B, T, 640]
            mag = torch.fft.rfft(frames, n=self.n_fft, dim=-1).abs()                    # [B, T, 513]
            mel = torch.matmul(mag, self.fb)                                            # [B, T, 128]
            return (torch.log(mel.clamp_min(1e-5)) + 5.0) / 5.0

    def forward(self, w16: torch.Tensor) -> torch.Tensor:
        return self.from_padded(F.pad(w16.float(), (self.history, 0)))


# --------------------------------------------------------------------------------------------- backbone
class CausalConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, hidden: int, dilation: int, kernel: int = 5, layer_scale: float = 0.1):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.dw = nn.Conv1d(dim, dim, kernel, dilation=dilation, groups=dim)  # left padding applied manually
        self.norm = nn.LayerNorm(dim)  # per-frame; NO batch / temporal normalisation (stream-safe)
        self.pw1 = nn.Linear(dim, hidden)
        self.pw2 = nn.Linear(hidden, dim)
        self.gamma = nn.Parameter(layer_scale * torch.ones(dim))

    def _mix(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        y = self.norm(y.transpose(1, 2))
        y = self.pw2(F.silu(self.pw1(y)))
        return x + self.gamma * y

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, T, C]
        y = self.dw(F.pad(x.transpose(1, 2), (self.pad, 0)))
        return self._mix(x, y)

    def step(self, x: torch.Tensor, cache: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """``x`` [B, n, C] new frames, ``cache`` [B, pad, C] previous block inputs (zeros at stream start)."""
        xc = torch.cat((cache, x), dim=1)
        y = self.dw(xc.transpose(1, 2))
        return self._mix(x, y), xc[:, -self.pad:]


class _Head(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, N_BINS + 1)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        o = self.fc2(F.silu(self.fc1(self.norm(h))))
        return o[..., :N_BINS], o[..., N_BINS]


class RMVPEStudent(nn.Module):
    def __init__(self, width: int = 256, blocks: int = 10, lookaheads_ms: Sequence[int] = (0, 20, 40),
                 hidden_mult: int = 2, kernel: int = 5, dilations: Optional[Sequence[int]] = None,
                 n_mels: int = 128, layer_scale: float = 0.1):
        super().__init__()
        self.cfg = dict(width=width, blocks=blocks, lookaheads_ms=tuple(int(m) for m in lookaheads_ms),
                        hidden_mult=hidden_mult, kernel=kernel, n_mels=n_mels, layer_scale=layer_scale)
        self.width = width
        self.lookaheads_ms = tuple(int(m) for m in lookaheads_ms)
        for m in self.lookaheads_ms:
            if m % FRAME_MS:
                raise ValueError(f"lookahead {m} ms is not a multiple of {FRAME_MS} ms")
        dil = list(dilations) if dilations is not None else [DEFAULT_DILATIONS[i % len(DEFAULT_DILATIONS)] for i in range(blocks)]
        self.mel = CausalLogMel(n_mels=n_mels)
        self.stem = nn.Linear(n_mels, width)
        self.stem_norm = nn.LayerNorm(width)
        self.blocks = nn.ModuleList([CausalConvNeXtBlock(width, width * hidden_mult, d, kernel, layer_scale) for d in dil])
        self.heads = nn.ModuleList([_Head(width) for _ in self.lookaheads_ms])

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

    def backbone(self, feats: torch.Tensor) -> torch.Tensor:
        x = self.stem_norm(self.stem(feats))
        for blk in self.blocks:
            x = blk(x)
        return x

    # ----------------------------------------------------------------------------- batch API
    def forward_all(self, w16: torch.Tensor) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
        """All configured heads from ONE shared causal backbone pass (training path)."""
        if w16.dim() == 1:
            w16 = w16.unsqueeze(0)
        h = self.backbone(self.mel(w16))
        out = {}
        for ms, head in zip(self.lookaheads_ms, self.heads):
            out[ms] = head(self._shift(h, self.delay_frames(ms)))
        return out

    def forward(self, w16: torch.Tensor, lookahead_ms: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(salience_logits [B, T, 360], uv_logits [B, T])`` with ``T = N // 160``."""
        if w16.dim() == 1:
            w16 = w16.unsqueeze(0)
        h = self.backbone(self.mel(w16))
        i = self.head_index(lookahead_ms)
        return self.heads[i](self._shift(h, self.delay_frames(lookahead_ms)))

    @torch.no_grad()
    def analyze(self, w16: torch.Tensor, lookahead_ms: int = 0, thred: float = 0.03, use_uv_head: bool = True,
                fill_unvoiced: bool = True):
        """``BatchedRMVPE.forward`` tensor contract: ``(None, hz [B, T], uv [B, T] float 0/1, conf [B, T])``.

        ``hz`` is the 9-bin weighted-cent decode at the argmax (150 Hz in unvoiced frames, clamped 50..1100) and,
        with ``fill_unvoiced`` (BatchedRMVPE parity), linearly filled across unvoiced gaps. ``conf`` is the peak
        salience probability. NOTE ``T = N // 160`` (no trailing centred frame like the non-causal teacher)."""
        sal, uvl = self(w16, lookahead_ms)
        p = torch.sigmoid(sal.float())
        conf, center = p.max(-1)
        hz = cents_to_hz(decode_cents_from_probs(p, center))
        uv = (torch.sigmoid(uvl.float()) >= 0.5).float() if use_uv_head else (conf >= thred).float()
        hz = torch.where(uv > 0.5, hz, torch.full_like(hz, 150.0)).clamp(50.0, 1100.0)
        if fill_unvoiced:
            hz = fill_unvoiced_linear(hz, uv)
        return None, hz, uv, conf

    # ----------------------------------------------------------------------------- streaming API
    def init_state(self, batch: int = 1, device=None, dtype=torch.float32) -> dict:
        device = device or next(self.parameters()).device
        return {
            "pcm": torch.zeros(batch, self.mel.history, device=device, dtype=torch.float32),
            "conv": [torch.zeros(batch, blk.pad, self.width, device=device, dtype=dtype) for blk in self.blocks],
            "pend": torch.zeros(batch, 0, self.width, device=device, dtype=dtype),
            "n_states": 0, "n_emitted": 0,
        }

    def _emit(self, h_sel: torch.Tensor, lookahead_ms: int):
        return self.heads[self.head_index(lookahead_ms)](h_sel)

    @torch.no_grad()
    def step(self, w16_chunk: torch.Tensor, state: dict, lookahead_ms: int = 20):
        """Feed an arbitrary number of new samples; returns ``(salience [B, m, 360], uv [B, m])`` for the ``m`` frames
        that became final (``m == 0`` while the lookahead is still filling). Frame ``t`` is emitted only once
        backbone state ``t + d`` exists, so emitted frames are frozen and match :meth:`forward` numerically."""
        if w16_chunk.dim() == 1:
            w16_chunk = w16_chunk.unsqueeze(0)
        d = self.delay_frames(lookahead_ms)
        x = torch.cat((state["pcm"], w16_chunk.float()), dim=1)
        nf = max(0, (x.size(1) - self.mel.history) // HOP)
        B = x.size(0)
        if nf == 0:
            state["pcm"] = x
            return (x.new_zeros(B, 0, N_BINS), x.new_zeros(B, 0))
        feats = self.mel.from_padded(x[:, : nf * HOP + self.mel.history])
        state["pcm"] = x[:, nf * HOP:]
        h = self.stem_norm(self.stem(feats))
        for i, blk in enumerate(self.blocks):
            h, state["conv"][i] = blk.step(h, state["conv"][i])
        pend = torch.cat((state["pend"], h), dim=1)
        state["n_states"] += nf
        m = max(0, pend.size(1) - d)
        if m == 0:
            state["pend"] = pend
            return (x.new_zeros(B, 0, N_BINS), x.new_zeros(B, 0))
        sal, uvl = self._emit(pend[:, d:d + m], lookahead_ms)
        state["pend"] = pend[:, m:]
        state["n_emitted"] += m
        return sal, uvl

    @torch.no_grad()
    def flush(self, state: dict, lookahead_ms: int = 20):
        """End of stream: emit the last ``d`` frames, deterministically clamping to the final backbone state."""
        pend = state["pend"]
        n = pend.size(1)
        B = pend.size(0)
        if n == 0:
            return (pend.new_zeros(B, 0, N_BINS), pend.new_zeros(B, 0))
        d = self.delay_frames(lookahead_ms)
        idx = (torch.arange(n, device=pend.device) + d).clamp(max=n - 1)
        sal, uvl = self._emit(pend[:, idx], lookahead_ms)
        state["pend"] = pend[:, :0]
        state["n_emitted"] += n
        return sal, uvl

    # ----------------------------------------------------------------------------- io
    @classmethod
    def from_checkpoint(cls, path: str, device="cpu", key: str = "model") -> "RMVPEStudent":
        ck = torch.load(path, map_location="cpu", weights_only=True)
        cfg = dict(ck["config"])
        cfg["lookaheads_ms"] = tuple(cfg["lookaheads_ms"])
        model = cls(**cfg)
        model.load_state_dict(ck[key], strict=True)
        return model.to(device).eval().requires_grad_(False)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# --------------------------------------------------------------------------------------------- distillation loss
def distill_loss(outputs: Dict[int, Tuple[torch.Tensor, torch.Tensor]], q: torch.Tensor, v: torch.Tensor,
                 weights: Tuple[float, float, float, float] = (4.0, 1.0, 0.5, 0.1)):
    """Multi-head loss averaged over all lookahead heads::

        4.0 * BCEWithLogits(salience_logits, q) + 1.0 * BCEWithLogits(uv_logits, v)
      + 0.5 * voiced_local_cents_SmoothL1(err / 50) + 0.1 * voiced_temporal_diff_SmoothL1(d_err / 50)

    ``q`` [B, T, 360] teacher salience probabilities, ``v`` [B, T] teacher voicing (0/1)."""
    w_sal, w_uv, w_c, w_d = weights
    q = q.float()
    v = v.float()
    peak = q.argmax(-1)
    t_cents = decode_cents_from_probs(q, peak).detach()
    m = v > 0.5
    pair = m[:, 1:] & m[:, :-1]
    total = q.new_zeros(())
    parts: Dict[str, torch.Tensor] = {}
    for ms, (sal, uvl) in outputs.items():
        sal = sal.float()
        uvl = uvl.float()
        l_sal = F.binary_cross_entropy_with_logits(sal, q)
        l_uv = F.binary_cross_entropy_with_logits(uvl, v)
        err = decode_local_cents(sal, peak) - t_cents
        l_c = (F.smooth_l1_loss(err / 50.0, torch.zeros_like(err), reduction="none") * m).sum() / m.sum().clamp_min(1)
        d_err = err[:, 1:] - err[:, :-1]
        l_d = (F.smooth_l1_loss(d_err / 50.0, torch.zeros_like(d_err), reduction="none") * pair).sum() / pair.sum().clamp_min(1)
        l = w_sal * l_sal + w_uv * l_uv + w_c * l_c + w_d * l_d
        total = total + l
        parts[f"loss_{ms}"] = l.detach()      # tensors: callers convert when logging (no per-step GPU sync)
        parts[f"sal_{ms}"] = l_sal.detach()
        parts[f"cents_{ms}"] = l_c.detach()
    return total / max(1, len(outputs)), parts


# --------------------------------------------------------------------------------------------- teacher helper
@torch.no_grad()
def extract_rmvpe_teacher_salience(batched_rmvpe, w16: torch.Tensor):
    """Teacher salience from a :class:`BatchedRMVPE`'s underlying network.

    Returns ``q [B, T, 360]`` (probabilities), ``v [B, T]`` (``(q.max >= thred)`` float) and ``hz_teacher [B, T]``
    (9-bin decode, 150 Hz when unvoiced, clamped 50..1100, NOT gap-filled). ``T = N // 160 + 1`` (centred STFT)."""
    x = w16.float()
    if x.dim() == 1:
        x = x.unsqueeze(0)
    dev = getattr(batched_rmvpe, "dev", x.device)
    mel = batched_rmvpe.mel_extractor(x, center=True)  # [B, 128, T]
    T = mel.size(-1)
    pad = (-T) % 32
    if pad:
        mel = F.pad(mel, (0, pad), mode="reflect")
    if torch.device(dev).type == "cuda":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = batched_rmvpe.model(mel)[:, :T]
    else:
        hidden = batched_rmvpe.model(mel)[:, :T]
    q = hidden.float()
    thred = float(getattr(batched_rmvpe, "thred", 0.03))
    mx, center = q.max(-1)
    v = (mx >= thred).float()
    hz = cents_to_hz(decode_cents_from_probs(q, center))
    hz = torch.where(v > 0.5, hz, torch.full_like(hz, 150.0)).clamp(50.0, 1100.0)
    return q, v, hz
