"""GPU fast path for MVC v4 Large (48 kHz) — ``scripts/train_mvc_large48.py``.

Checkpoint-neutral by construction: nothing here registers new parameters, buffers or submodules.
``MVCBaseNet48k.state_dict()`` / ``BalancedCritics48k.state_dict()`` keep exactly the same keys
(``*.act.log_alpha``, ``*.up_filt``, ``*.dn_filt``, ``*.log_alpha``, ``mpd.*``, ``mbstft.*``), the same
parameter objects and the same parameter order, so MLX / oQ4e exporters and old checkpoints are unaffected.

Contents
--------
* :class:`FusedAntiAliasedSnake1d` — subclass of :class:`AntiAliasedSnake1d` (``apply_large48_optimizations``
  swaps ``__class__`` in place). On CUDA + Triton it runs one fused kernel: polyphase 2x 6-tap upsample ->
  FP32 Snake -> 12-tap stride-2 decimation, without writing the ``2*T`` signal to HBM; the backward kernel
  recomputes the local taps and emits ``dx`` plus per-(row, tile) FP32 ``d_log_alpha`` partials.
  CPU / no Triton / ``kernel_size != 12`` falls back to the literal eager ops.
* :class:`CompiledSnake1d` — ``Snake1d`` routed through ``torch.compile(dynamic=False, fullgraph=True)`` of an
  unregistered helper (train mode + CUDA only).
* :class:`FastBalancedCritics48k` / :func:`wrap_fast_critics48k` — shares ``mpd`` / ``mbstft`` with the wrapped
  :class:`BalancedCritics48k` (identical ``state_dict`` keys). D pass: MPD on ``cat(real, fake)``; MB-STFT with
  exact spectral-norm power-iteration order (two weight evaluations per conv, run as one ``groups=2`` conv);
  no feature-map lists. STFTs are computed once per step and reused by the G pass. Compiled loss reductions.
* :class:`ForeachEMA` — ``torch._foreach_lerp_`` EMA (``update(decay)``: ``ema = decay*ema + (1-decay)*src``).
* :class:`MVCGANStepGraph48k` — CUDA graph of the mature GAN step that NEVER zeroes G gradients inside the
  capture (main G grads accumulate on top of the caller's streaming-edge grads). v4.1: optional
  ``comb_weight`` (``conv_transpose_phase_balance_loss``) and ``lin_stft_loss_fn`` / ``lin_stft_weight``
  (``HighResLinearSTFTLoss48k``) are captured inside the same graph; with the defaults (0.0 / None) the update
  is called exactly as before and returns the v4.0 4-tuple.

Polyphase index math (``K = 12``, ``pad = 5``; checked against the eager module in the tests)
------------------------------------------------------------------------------------------
``x~[i] = x[clamp(i, 0, T-1)]`` for ``-1 <= i <= T`` (replicate pad (1, 1)), ``0`` otherwise.
Upsample (``conv_transpose1d(stride=2, padding=5)`` then trim ``[2 : 2+2T]``), for ``h in [0, T)``::

    E(h) = x2[2h]   = sum_{q=0..5} up[2q+1] * x~[h + 2 - q]
    O(h) = x2[2h+1] = sum_{q=0..5} up[2q]   * x~[h + 3 - q]

Snake: ``s(v) = v + sin(a v)^2 / a``, ``a = exp(log_alpha).clamp(0.05, 50)`` (FP32). Decimation with
replicate pad (5, 5)::

    out[t] = sum_{k=0..11} dn[k] * y2[clamp(2t + k - 5, 0, 2T - 1)]
           = sum_{d=-2..3} dn[2d+5] * Ye[t+d]  +  sum_{d=-3..2} dn[2d+6] * Yo[t+d]
    Ye[h] = s(O(T-1)) if h >= T else s(E(clamp(h, 0)))       # y2[clamp(2h)]
    Yo[h] = s(E(0))   if h <  0 else s(O(min(h, T-1)))       # y2[clamp(2h+1)]

Backward (gather form, ``g = dL/dout``)::

    GE(h) = sum_q dn[2q+1] g[h+2-q] + [h == 0]   * sum_{2t+k-5 < 0}      dn[k] g[t]
    GO(h) = sum_q dn[2q]   g[h+3-q] + [h == T-1] * sum_{2t+k-5 > 2T-1}   dn[k] g[t]
    dE = GE (1 + 2 sin cos),  dO likewise;   dL/da = sum GE (v 2 sin cos / a - sin^2 / a^2) + (O terms)
    dx~[i] = sum_q up[2q+1] dE[i-2+q] + sum_q up[2q] dO[i-3+q]
    dx[s]  = dx~[s] + [s == 0] dx~[-1] + [s == T-1] dx~[T]
    d_log_alpha = dL/da * exp(log_alpha) * [0.05 <= exp(log_alpha) <= 50]
"""
from __future__ import annotations

from contextlib import nullcontext
from typing import Callable, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .mvc_large48 import (
    AntiAliasedSnake1d,
    BalancedCritics48k,
    MultiBandSTFTSubDisc,
    MVCBaseNet48k,
    PeriodDiscriminator,
    Snake1d,
    SnakeResBlockWN48k,
    conv_transpose_phase_balance_loss,
)

try:  # Triton is optional (absent on macOS); every caller falls back to eager math.
    import triton
    import triton.language as tl

    try:
        from triton.language.extra import libdevice as _libdevice
    except Exception:  # pragma: no cover - older Triton layout
        from triton.language.extra.cuda import libdevice as _libdevice  # type: ignore
    _HAS_TRITON = hasattr(tl, "gather")
except Exception:  # pragma: no cover - CPU-only installs
    triton = None  # type: ignore
    tl = None  # type: ignore
    _libdevice = None  # type: ignore
    _HAS_TRITON = False

AA_KERNEL = 12
_A_MIN, _A_MAX = 0.05, 50.0

__all__ = [
    "apply_large48_optimizations",
    "revert_large48_optimizations",
    "FusedAntiAliasedSnake1d",
    "CompiledSnake1d",
    "CompiledResBlock48k",
    "FastBalancedCritics48k",
    "wrap_fast_critics48k",
    "ForeachEMA",
    "MVCGANStepGraph48k",
    "make_large48_gan_update",
    "aa_snake_eager",
    "aa_snake_polyphase_reference",
    "aa_snake_manual_backward_reference",
    "aa_snake_fused",
    "triton_available",
]


def triton_available() -> bool:
    return bool(_HAS_TRITON)


def _raise_dynamo_limits(limit: int = 256) -> None:
    try:
        import torch._dynamo as dynamo

        for name in ("cache_size_limit", "recompile_limit", "accumulated_cache_size_limit",
                     "accumulated_recompile_limit"):
            if hasattr(dynamo.config, name):
                setattr(dynamo.config, name, max(int(getattr(dynamo.config, name)), limit))
    except Exception:  # pragma: no cover
        pass


def _autocast_out_dtype(x: torch.Tensor) -> torch.dtype:
    """dtype the eager module returns: the autocast dtype inside autocast (its final conv1d autocasts), else x.dtype."""
    dev = x.device.type
    try:
        enabled = torch.is_autocast_enabled(dev)
    except TypeError:  # pragma: no cover - torch < 2.4
        enabled = torch.is_autocast_enabled() if dev == "cuda" else False
    if not enabled:
        return x.dtype
    try:
        return torch.get_autocast_dtype(dev)
    except Exception:  # pragma: no cover
        return torch.get_autocast_gpu_dtype()


# ============================================================================ anti-aliased Snake: references


def aa_snake_eager(x: torch.Tensor, log_alpha: torch.Tensor, up_filt: torch.Tensor, dn_filt: torch.Tensor,
                   kernel_size: int = AA_KERNEL) -> torch.Tensor:
    """Literal ops of ``AntiAliasedSnake1d.forward`` as a function (eager fallback)."""
    c, t_in = x.size(1), x.size(-1)
    up_w = up_filt.to(dtype=x.dtype)
    dn_w = dn_filt.to(dtype=x.dtype)
    xp = F.pad(x, (1, 1), mode="replicate")
    x2 = F.conv_transpose1d(xp, up_w, stride=2, padding=kernel_size // 2 - 1, groups=c)
    x2 = x2[..., 2: 2 + 2 * t_in]
    a = log_alpha.exp().clamp(_A_MIN, _A_MAX)
    x2 = x2 + (torch.sin(a * x2) ** 2) / a
    pad_l = (kernel_size - 2) // 2
    pad_r = kernel_size - 2 - pad_l
    x2p = F.pad(x2, (pad_l, pad_r), mode="replicate")
    out = F.conv1d(x2p, dn_w, stride=2, groups=c)
    return out[..., :t_in]


def _taps(filt: torch.Tensor, c: int, dtype: torch.dtype) -> torch.Tensor:
    return filt.reshape(c, AA_KERNEL).to(dtype).view(1, c, AA_KERNEL)


def _xtilde_ext(xf: torch.Tensor) -> torch.Tensor:
    """``[..., T+6]`` with element ``k`` = ``x~[k-3]`` (replicate within [-1, T], zero outside)."""
    t = xf.size(-1)
    i = torch.arange(-3, t + 3, device=xf.device)
    valid = ((i >= -1) & (i <= t)).to(xf.dtype)
    return xf[..., i.clamp(0, t - 1)] * valid


def _polyphase_EO(xf: torch.Tensor, up: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    t = xf.size(-1)
    xt = _xtilde_ext(xf)
    E = sum(up[..., 2 * q + 1: 2 * q + 2] * xt[..., 5 - q: 5 - q + t] for q in range(6))
    O = sum(up[..., 2 * q: 2 * q + 1] * xt[..., 6 - q: 6 - q + t] for q in range(6))
    return E, O


def aa_snake_polyphase_reference(x: torch.Tensor, log_alpha: torch.Tensor, up_filt: torch.Tensor,
                                 dn_filt: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch polyphase form of ``AntiAliasedSnake1d`` (the exact index math the Triton kernel uses).

    Differentiable (autograd). Computes in ``float64`` if ``x`` is float64, else FP32; returns ``x.dtype``.
    """
    b, c, t = x.shape
    cdt = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.to(cdt)
    up, dn = _taps(up_filt, c, cdt), _taps(dn_filt, c, cdt)
    E, O = _polyphase_EO(xf, up)
    a = log_alpha.to(cdt).exp().clamp(_A_MIN, _A_MAX).view(1, c, 1)
    sE = E + torch.sin(a * E) ** 2 / a
    sO = O + torch.sin(a * O) ** 2 / a
    h = torch.arange(-3, t + 3, device=x.device)
    hc = h.clamp(0, t - 1)
    ye = torch.where(h >= t, sO[..., hc], sE[..., hc])  # index k <-> h = k - 3
    yo = torch.where(h < 0, sE[..., hc], sO[..., hc])
    out = sum(dn[..., 2 * d + 5: 2 * d + 6] * ye[..., d + 3: d + 3 + t] for d in range(-2, 4))
    out = out + sum(dn[..., 2 * d + 6: 2 * d + 7] * yo[..., d + 3: d + 3 + t] for d in range(-3, 3))
    return out.to(x.dtype)


def aa_snake_manual_backward_reference(g: torch.Tensor, x: torch.Tensor, log_alpha: torch.Tensor,
                                       up_filt: torch.Tensor, dn_filt: torch.Tensor
                                       ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Hand-derived backward (``dx``, ``d_log_alpha``) in PyTorch — the same formulas as the Triton kernel."""
    b, c, t = x.shape
    cdt = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf, gf = x.to(cdt), g.to(cdt)
    up, dn = _taps(up_filt, c, cdt), _taps(dn_filt, c, cdt)
    E, O = _polyphase_EO(xf, up)
    # g_ext[k] = g[k - 3], zero outside [0, T)
    gi = torch.arange(-3, t + 3, device=x.device)
    g_ext = gf[..., gi.clamp(0, t - 1)] * ((gi >= 0) & (gi < t)).to(cdt)
    # GE(h) = sum_q dn[2q+1] g[h+2-q]  (g index h+2-q <-> ext index h+5-q)
    GE = sum(dn[..., 2 * q + 1: 2 * q + 2] * g_ext[..., 5 - q: 5 - q + t] for q in range(6))
    # GO(h) = sum_q dn[2q] g[h+3-q]                (ext index h+6-q)
    GO = sum(dn[..., 2 * q: 2 * q + 1] * g_ext[..., 6 - q: 6 - q + t] for q in range(6))
    left = torch.zeros_like(gf[..., 0])
    right = torch.zeros_like(gf[..., 0])
    for tt in range(min(3, t)):
        left = left + gf[..., tt] * dn[..., : max(0, 5 - 2 * tt)].sum(-1)
    for back in range(1, min(3, t) + 1):
        tt = t - back
        k_lo = 2 * t + 5 - 2 * tt  # k > 2T + 4 - 2t
        right = right + gf[..., tt] * dn[..., k_lo:].sum(-1)
    GE = GE.clone()
    GO = GO.clone()
    GE[..., 0] += left
    GO[..., t - 1] += right
    a_raw = log_alpha.to(cdt).exp().view(1, c, 1)
    a = a_raw.clamp(_A_MIN, _A_MAX)
    sE, cE = torch.sin(a * E), torch.cos(a * E)
    sO, cO = torch.sin(a * O), torch.cos(a * O)
    dE = GE * (1.0 + 2.0 * sE * cE)
    dO = GO * (1.0 + 2.0 * sO * cO)
    dA = (GE * (E * 2.0 * sE * cE / a - sE * sE / (a * a)) + GO * (O * 2.0 * sO * cO / a - sO * sO / (a * a)))
    dA = dA.sum(dim=(0, 2))
    gate = ((a_raw.view(c) >= _A_MIN) & (a_raw.view(c) <= _A_MAX)).to(cdt)
    dla = (dA * a_raw.view(c) * gate).view_as(log_alpha).to(log_alpha.dtype)
    # dx~[i] for i in [-1, T]  (ext index i + 1); dE/dO zero outside [0, T)
    hi = torch.arange(-4, t + 4, device=x.device)  # ext2 index k <-> h = k - 4
    vz = ((hi >= 0) & (hi < t)).to(cdt)
    dE_ext = dE[..., hi.clamp(0, t - 1)] * vz
    dO_ext = dO[..., hi.clamp(0, t - 1)] * vz
    n = t + 2
    # i in [-1, T]: dE index i - 2 + q -> ext2 i + 2 + q, with i = j - 1 -> j + 1 + q
    dxt = sum(up[..., 2 * q + 1: 2 * q + 2] * dE_ext[..., 1 + q: 1 + q + n] for q in range(6))
    dxt = dxt + sum(up[..., 2 * q: 2 * q + 1] * dO_ext[..., q: q + n] for q in range(6))
    dx = dxt[..., 1: 1 + t].clone()
    dx[..., 0] += dxt[..., 0]
    dx[..., t - 1] += dxt[..., t + 1]
    return dx.to(x.dtype), dla


# ============================================================================ anti-aliased Snake: Triton kernels

if _HAS_TRITON:

    @triton.jit
    def _aa_load_EO(x_ptr, up_ptr, base, fb, hc, T, BLOCK_H: tl.constexpr):
        E = tl.zeros([BLOCK_H], dtype=tl.float32)
        O = tl.zeros([BLOCK_H], dtype=tl.float32)
        for oi in tl.static_range(7):  # x~ offset o = oi - 3 in [-3, 3]
            i = hc + (oi - 3)
            valid = (i >= -1) & (i <= T)
            ic = tl.minimum(tl.maximum(i, 0), T - 1)
            xv = tl.load(x_ptr + base + ic, mask=valid, other=0.0).to(tl.float32)
            if oi <= 5:  # E uses o in [-3, 2] with tap up[5 - 2o] = up[11 - 2 oi]
                E += tl.load(up_ptr + fb + (11 - 2 * oi)).to(tl.float32) * xv
            if oi >= 1:  # O uses o in [-2, 3] with tap up[6 - 2o] = up[12 - 2 oi]
                O += tl.load(up_ptr + fb + (12 - 2 * oi)).to(tl.float32) * xv
        return E, O

    @triton.jit(do_not_specialize=["T", "BLOCK_S"])
    def _aa_snake_fwd_kernel(x_ptr, la_ptr, up_ptr, dn_ptr, out_ptr, T, C, BLOCK_S,
                             BLOCK_H: tl.constexpr):
        row = tl.program_id(0)
        tile = tl.program_id(1)
        c = row % C
        base = row.to(tl.int64) * T
        fb = c * 12
        t0 = tile * BLOCK_S
        L = tl.arange(0, BLOCK_H)
        h = t0 - 3 + L
        hc = tl.minimum(tl.maximum(h, 0), T - 1)
        la = tl.load(la_ptr + c).to(tl.float32)
        a = tl.minimum(tl.maximum(_libdevice.exp(la), 0.05), 50.0)
        E, O = _aa_load_EO(x_ptr, up_ptr, base, fb, hc, T, BLOCK_H)
        sinE = _libdevice.sin(a * E)
        sinO = _libdevice.sin(a * O)
        sE = E + sinE * sinE / a
        sO = O + sinO * sinO / a
        ye = tl.where(h >= T, sO, sE)
        yo = tl.where(h < 0, sE, sO)
        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        for di in tl.static_range(6):
            # Ye[t + d], d = di - 2, tap dn[2d + 5] = dn[2 di + 1], tile index j + d + 3 = j + di + 1
            ie = tl.minimum(L + (di + 1), BLOCK_H - 1)
            acc += tl.load(dn_ptr + fb + (2 * di + 1)).to(tl.float32) * tl.gather(ye, ie, 0)
            # Yo[t + d], d = di - 3, tap dn[2d + 6] = dn[2 di], tile index j + di
            io = tl.minimum(L + di, BLOCK_H - 1)
            acc += tl.load(dn_ptr + fb + (2 * di)).to(tl.float32) * tl.gather(yo, io, 0)
        t = t0 + L
        m = (L < BLOCK_S) & (t < T)
        tl.store(out_ptr + base + t, acc.to(out_ptr.dtype.element_ty), mask=m)

    @triton.jit(do_not_specialize=["T", "n_tiles", "BLOCK_S"])
    def _aa_snake_bwd_kernel(g_ptr, x_ptr, la_ptr, up_ptr, dn_ptr, dx_ptr, part_ptr, T, C, n_tiles, BLOCK_S,
                             BLOCK_H: tl.constexpr):
        row = tl.program_id(0)
        tile = tl.program_id(1)
        c = row % C
        base = row.to(tl.int64) * T
        fb = c * 12
        s0 = tile * BLOCK_S
        L = tl.arange(0, BLOCK_H)
        h = s0 - 3 + L
        hvalid = (h >= 0) & (h < T)
        hc = tl.minimum(tl.maximum(h, 0), T - 1)
        la = tl.load(la_ptr + c).to(tl.float32)
        a = tl.minimum(tl.maximum(_libdevice.exp(la), 0.05), 50.0)
        E, O = _aa_load_EO(x_ptr, up_ptr, base, fb, hc, T, BLOCK_H)

        # GE / GO: interior gather of g through the decimation filter
        GE = tl.zeros([BLOCK_H], dtype=tl.float32)
        GO = tl.zeros([BLOCK_H], dtype=tl.float32)
        for ri in tl.static_range(7):  # g offset r = ri - 3:  GE tap dn[5 - 2r] (r <= 2), GO tap dn[6 - 2r] (r >= -2)
            tt = h + (ri - 3)
            gv = tl.load(g_ptr + base + tt, mask=hvalid & (tt >= 0) & (tt < T), other=0.0).to(tl.float32)
            if ri <= 5:
                GE += tl.load(dn_ptr + fb + (11 - 2 * ri)).to(tl.float32) * gv
            if ri >= 1:
                GO += tl.load(dn_ptr + fb + (12 - 2 * ri)).to(tl.float32) * gv
        # replicate-pad (5, 5) contributions that clamp onto y2[0] (= E(0)) and y2[2T-1] (= O(T-1))
        d0 = tl.load(dn_ptr + fb + 0).to(tl.float32)
        d1 = tl.load(dn_ptr + fb + 1).to(tl.float32)
        d2 = tl.load(dn_ptr + fb + 2).to(tl.float32)
        d3 = tl.load(dn_ptr + fb + 3).to(tl.float32)
        d4 = tl.load(dn_ptr + fb + 4).to(tl.float32)
        d7 = tl.load(dn_ptr + fb + 7).to(tl.float32)
        d8 = tl.load(dn_ptr + fb + 8).to(tl.float32)
        d9 = tl.load(dn_ptr + fb + 9).to(tl.float32)
        d10 = tl.load(dn_ptr + fb + 10).to(tl.float32)
        d11 = tl.load(dn_ptr + fb + 11).to(tl.float32)
        g0 = tl.load(g_ptr + base).to(tl.float32)
        g1 = tl.load(g_ptr + base + 1, mask=T > 1, other=0.0).to(tl.float32)
        g2 = tl.load(g_ptr + base + 2, mask=T > 2, other=0.0).to(tl.float32)
        gl1 = tl.load(g_ptr + base + (T - 1)).to(tl.float32)
        gl2 = tl.load(g_ptr + base + (T - 2), mask=T > 1, other=0.0).to(tl.float32)
        gl3 = tl.load(g_ptr + base + (T - 3), mask=T > 2, other=0.0).to(tl.float32)
        left = g0 * (d0 + d1 + d2 + d3 + d4) + g1 * (d0 + d1 + d2) + g2 * d0
        right = gl1 * (d7 + d8 + d9 + d10 + d11) + gl2 * (d9 + d10 + d11) + gl3 * d11
        GE += tl.where(h == 0, left, 0.0)
        GO += tl.where(h == T - 1, right, 0.0)

        # Snake backward (FP32)
        sE = _libdevice.sin(a * E)
        cE = _libdevice.cos(a * E)
        sO = _libdevice.sin(a * O)
        cO = _libdevice.cos(a * O)
        scE = 2.0 * sE * cE
        scO = 2.0 * sO * cO
        dE = GE * (1.0 + scE)
        dO = GO * (1.0 + scO)
        pa = GE * (E * scE / a - sE * sE / (a * a)) + GO * (O * scO / a - sO * sO / (a * a))
        own = (L >= 3) & (L < BLOCK_S + 3) & (h < T)
        tl.store(part_ptr + row.to(tl.int64) * n_tiles + tile, tl.sum(tl.where(own, pa, 0.0), axis=0))

        # dx~[s] = sum_q up[2q+1] dE[s-2+q] + up[2q] dO[s-3+q];  s = s0 + j  <->  tile index j + 1 + q / j + q
        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        for q in tl.static_range(6):
            ie = tl.minimum(L + (q + 1), BLOCK_H - 1)
            acc += tl.load(up_ptr + fb + (2 * q + 1)).to(tl.float32) * tl.gather(dE, ie, 0)
            io = tl.minimum(L + q, BLOCK_H - 1)
            acc += tl.load(up_ptr + fb + (2 * q)).to(tl.float32) * tl.gather(dO, io, 0)
        u0 = tl.load(up_ptr + fb + 0).to(tl.float32)
        u1 = tl.load(up_ptr + fb + 1).to(tl.float32)
        u2 = tl.load(up_ptr + fb + 2).to(tl.float32)
        u3 = tl.load(up_ptr + fb + 3).to(tl.float32)
        u4 = tl.load(up_ptr + fb + 4).to(tl.float32)
        u7 = tl.load(up_ptr + fb + 7).to(tl.float32)
        u8 = tl.load(up_ptr + fb + 8).to(tl.float32)
        u9 = tl.load(up_ptr + fb + 9).to(tl.float32)
        u10 = tl.load(up_ptr + fb + 10).to(tl.float32)
        u11 = tl.load(up_ptr + fb + 11).to(tl.float32)
        # dx~[-1] (folds into dx[0]):  up7 dE[0] + up9 dE[1] + up11 dE[2] + up8 dO[0] + up10 dO[1]
        lv = tl.where(h == 0, u7 * dE + u8 * dO, 0.0) + tl.where(h == 1, u9 * dE + u10 * dO, 0.0) \
            + tl.where(h == 2, u11 * dE, 0.0)
        # dx~[T] (folds into dx[T-1]): up1 dE[T-2] + up3 dE[T-1] + up0 dO[T-3] + up2 dO[T-2] + up4 dO[T-1]
        rv = tl.where(h == T - 1, u3 * dE + u4 * dO, 0.0) + tl.where(h == T - 2, u1 * dE + u2 * dO, 0.0) \
            + tl.where(h == T - 3, u0 * dO, 0.0)
        lext = tl.sum(tl.where(hvalid, lv, 0.0), axis=0)
        rext = tl.sum(tl.where(hvalid, rv, 0.0), axis=0)
        s = s0 + L
        acc += tl.where(s == 0, lext, 0.0)
        acc += tl.where(s == T - 1, rext, 0.0)
        m = (L < BLOCK_S) & (s < T)
        tl.store(dx_ptr + base + s, acc.to(dx_ptr.dtype.element_ty), mask=m)


def _aa_blocks(t: int) -> Tuple[int, int]:
    bh = 64
    while bh < 512 and bh - 6 < t:
        bh *= 2
    return bh, bh - 6


def _aa_prep(x, la, up, dn):
    b, c, t = x.shape
    return (x.contiguous(), la.reshape(c).float().contiguous(), up.reshape(c, AA_KERNEL).float().contiguous(),
            dn.reshape(c, AA_KERNEL).float().contiguous())


def _launch_aa_fwd(x, la, up, dn, out_dtype):
    x, la, up, dn = _aa_prep(x, la, up, dn)
    b, c, t = x.shape
    out = torch.empty((b, c, t), device=x.device, dtype=out_dtype)
    if out.numel() == 0:
        return out
    bh, bs = _aa_blocks(t)
    grid = (b * c, triton.cdiv(t, bs))
    with torch.cuda.device(x.device):
        _aa_snake_fwd_kernel[grid](x, la, up, dn, out, t, c, bs, BLOCK_H=bh, num_warps=4)
    return out


def _launch_aa_bwd(g, x, la_in, up, dn):
    x, la, up, dn = _aa_prep(x, la_in, up, dn)
    g = g.contiguous()
    b, c, t = x.shape
    dx = torch.empty_like(x)
    if x.numel() == 0:
        return dx, torch.zeros_like(la_in)
    bh, bs = _aa_blocks(t)
    n_tiles = triton.cdiv(t, bs)
    part = torch.empty((b * c, n_tiles), device=x.device, dtype=torch.float32)
    with torch.cuda.device(x.device):
        _aa_snake_bwd_kernel[(b * c, n_tiles)](g, x, la, up, dn, dx, part, t, c, n_tiles, bs, BLOCK_H=bh,
                                               num_warps=4)
    d_a = part.view(b, c, n_tiles).sum(dim=(0, 2))
    a_raw = la.exp()
    gate = ((a_raw >= _A_MIN) & (a_raw <= _A_MAX)).to(torch.float32)
    dla = (d_a * a_raw * gate).view_as(la_in).to(la_in.dtype)
    return dx, dla


_HAS_CUSTOM_OP = False
if _HAS_TRITON and hasattr(torch, "library") and hasattr(torch.library, "custom_op"):
    try:
        @torch.library.custom_op("mvc48fast::aa_snake_fwd", mutates_args=())
        def _aa_snake_fwd_op(x: torch.Tensor, log_alpha: torch.Tensor, up: torch.Tensor, dn: torch.Tensor,
                             out_dtype: torch.dtype) -> torch.Tensor:
            return _launch_aa_fwd(x, log_alpha, up, dn, out_dtype)

        @_aa_snake_fwd_op.register_fake
        def _(x, log_alpha, up, dn, out_dtype):
            return torch.empty(x.shape, device=x.device, dtype=out_dtype)

        @torch.library.custom_op("mvc48fast::aa_snake_bwd", mutates_args=())
        def _aa_snake_bwd_op(g: torch.Tensor, x: torch.Tensor, log_alpha: torch.Tensor, up: torch.Tensor,
                             dn: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            return _launch_aa_bwd(g, x, log_alpha, up, dn)

        @_aa_snake_bwd_op.register_fake
        def _(g, x, log_alpha, up, dn):
            return torch.empty_like(x, memory_format=torch.contiguous_format), torch.empty_like(log_alpha)

        def _aa_setup_context(ctx, inputs, output):
            x, log_alpha, up, dn, _ = inputs
            ctx.save_for_backward(x, log_alpha, up, dn)

        def _aa_backward(ctx, grad):
            x, log_alpha, up, dn = ctx.saved_tensors
            dx, dla = _aa_snake_bwd_op(grad, x, log_alpha, up, dn)
            return dx, dla, None, None, None

        _aa_snake_fwd_op.register_autograd(_aa_backward, setup_context=_aa_setup_context)
        _HAS_CUSTOM_OP = True
    except Exception:  # pragma: no cover - op already registered (module reload) or old torch
        try:
            _aa_snake_fwd_op = torch.ops.mvc48fast.aa_snake_fwd  # type: ignore
            _HAS_CUSTOM_OP = True
        except Exception:
            _HAS_CUSTOM_OP = False


def _fused_supported(x: torch.Tensor, kernel_size: int) -> bool:
    return (_HAS_TRITON and _HAS_CUSTOM_OP and x.is_cuda and x.dim() == 3 and kernel_size == AA_KERNEL
            and x.size(-1) > 0 and x.dtype in (torch.float32, torch.bfloat16, torch.float16))


def aa_snake_fused(x: torch.Tensor, log_alpha: torch.Tensor, up_filt: torch.Tensor, dn_filt: torch.Tensor,
                   out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Fused Triton anti-aliased Snake (CUDA). Differentiable w.r.t. ``x`` and ``log_alpha``."""
    if not _fused_supported(x, AA_KERNEL):
        raise RuntimeError("fused anti-aliased Snake needs CUDA + Triton (with tl.gather) + kernel_size=12")
    return _aa_snake_fwd_op(x, log_alpha, up_filt, dn_filt, out_dtype or _autocast_out_dtype(x))


class FusedAntiAliasedSnake1d(AntiAliasedSnake1d):
    """Drop-in ``AntiAliasedSnake1d`` (same ``act.log_alpha`` / ``up_filt`` / ``dn_filt``) with a fused CUDA path.

    CUDA + Triton: one forward kernel (polyphase upsample -> FP32 Snake -> stride-2 decimation, no ``2*T``
    tensor in HBM) and one backward kernel (recomputes the local taps; FP32 ``dx`` and ``d_log_alpha``).
    Otherwise the exact eager ops. Output dtype follows the eager module (autocast dtype inside autocast).
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.__dict__.get("_fused_enabled", True) and _fused_supported(x, self.kernel_size):
            return _aa_snake_fwd_op(x, self.act.log_alpha, self.up_filt, self.dn_filt, _autocast_out_dtype(x))
        return AntiAliasedSnake1d.forward(self, x)

    @classmethod
    def from_module(cls, m: AntiAliasedSnake1d) -> "FusedAntiAliasedSnake1d":
        """Convert in place (same object, same parameters / buffers) and return it."""
        if not isinstance(m, AntiAliasedSnake1d):
            raise TypeError(f"expected AntiAliasedSnake1d, got {type(m).__name__}")
        m.__class__ = cls
        return m


# ============================================================================ compiled Snake / resblocks


def snake48_fn(x: torch.Tensor, log_alpha: torch.Tensor) -> torch.Tensor:
    """Exact ``mvc_large48.Snake1d`` math: FP32 ``a = exp(log_alpha).clamp(0.05, 50)``, ``x + sin(a x)^2 / a``."""
    a = log_alpha.exp().clamp(_A_MIN, _A_MAX)
    return x + (torch.sin(a * x) ** 2) / a


_COMPILED: dict = {}


def _compiled_snake_fn() -> Optional[Callable]:
    fn = _COMPILED.get("snake")
    if fn is None and hasattr(torch, "compile"):
        _raise_dynamo_limits(256)
        fn = _COMPILED["snake"] = torch.compile(snake48_fn, dynamic=False, fullgraph=True)
    return fn


class CompiledSnake1d(Snake1d):
    """``Snake1d`` whose train-mode CUDA forward runs a compiled (unregistered) helper; ``state_dict`` unchanged."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and x.is_cuda:
            fn = _compiled_snake_fn()
            if fn is not None:
                return fn(x, self.log_alpha)
        return Snake1d.forward(self, x)


def _compiled_resblock_fn() -> Optional[Callable]:
    fn = _COMPILED.get("resblock")
    if fn is None and hasattr(torch, "compile"):
        _raise_dynamo_limits(256)
        # one compiled function, module passed explicitly (dynamo guards / specialises per instance & shape)
        fn = _COMPILED["resblock"] = torch.compile(SnakeResBlockWN48k.forward, dynamic=False)
    return fn


class CompiledResBlock48k(SnakeResBlockWN48k):
    """``SnakeResBlockWN48k`` whose train-mode CUDA forward is ``torch.compile``d; module tree unchanged."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and x.is_cuda:
            fn = _compiled_resblock_fn()
            if fn is not None:
                return fn(self, x)
        return SnakeResBlockWN48k.forward(self, x)


def apply_large48_optimizations(
    gen: MVCBaseNet48k,
    *,
    fused_aa: bool = True,
    compile_snake: bool = True,
    compile_resblocks: bool = False,
) -> dict:
    """In-place CUDA-training optimisation of ``gen``; returns counts of replaced / compiled modules.

    Only ``__class__`` of existing modules changes: the same parameter / buffer objects stay registered under
    the same names, so ``state_dict`` keys, parameter order and identity (DDP, optimisers, EMA ``zip``) are
    unchanged. Apply BEFORE wrapping in DDP and AFTER deep-copying any eval / EMA copy (those stay eager).
    ``compile_resblocks`` compiles each ``SnakeResBlockWN48k`` (the fused AA Snake is an opaque custom op).
    """
    counts = {"fused_aa": 0, "compiled_snake": 0, "compiled_resblocks": 0, "aa_skipped": 0,
              "triton": int(_HAS_TRITON and _HAS_CUSTOM_OP)}
    for m in gen.modules():
        if fused_aa and type(m) is AntiAliasedSnake1d:
            if m.kernel_size == AA_KERNEL:
                FusedAntiAliasedSnake1d.from_module(m)
                counts["fused_aa"] += 1
            else:
                counts["aa_skipped"] += 1
    if compile_snake and hasattr(torch, "compile"):
        for m in gen.modules():
            if type(m) is Snake1d:
                m.__class__ = CompiledSnake1d
                counts["compiled_snake"] += 1
    if compile_resblocks and hasattr(torch, "compile"):
        for m in gen.modules():
            if type(m) is SnakeResBlockWN48k:
                m.__class__ = CompiledResBlock48k
                counts["compiled_resblocks"] += 1
    return counts


def revert_large48_optimizations(model: nn.Module) -> None:
    """Undo :func:`apply_large48_optimizations` (back to the plain ``mvc_large48`` classes)."""
    for m in model.modules():
        if type(m) is FusedAntiAliasedSnake1d:
            m.__class__ = AntiAliasedSnake1d
        elif type(m) is CompiledSnake1d:
            m.__class__ = Snake1d
        elif type(m) is CompiledResBlock48k:
            m.__class__ = SnakeResBlockWN48k


# ============================================================================ fast critics


def _d_reduce(r_outs: List[torch.Tensor], f_outs: List[torch.Tensor]) -> torch.Tensor:
    """``sum(mse(r, 1) + mse(f, 0)) / n`` in FP32 (what autocast does for ``F.mse_loss``)."""
    loss = r_outs[0].new_zeros((), dtype=torch.float32)
    for r, f in zip(r_outs, f_outs):
        loss = loss + (r.float() - 1.0).square().mean() + f.float().square().mean()
    return loss / len(r_outs)


def _g_reduce(f_outs: List[torch.Tensor], r_fmaps: List[torch.Tensor], f_fmaps: List[torch.Tensor]
              ) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(sum mse(f, 1) / n, sum_l1(ff, rf) / n)`` in FP32; ``r_fmaps`` / ``f_fmaps`` are flat lists."""
    adv = f_outs[0].new_zeros((), dtype=torch.float32)
    fm = f_outs[0].new_zeros((), dtype=torch.float32)
    for fo in f_outs:
        adv = adv + (fo.float() - 1.0).square().mean()
    for rf, ff in zip(r_fmaps, f_fmaps):
        fm = fm + (ff.float() - rf.detach().float()).abs().mean()
    n = len(f_outs)
    return adv / n, fm / n


class _MaybeCompiled:
    """``torch.compile`` on CUDA tensors (falls back to eager permanently on any compile error)."""

    def __init__(self, fn: Callable):
        self.fn = fn
        self.compiled: Optional[Callable] = None
        self.failed = False

    def __call__(self, *args, cuda: bool = False):
        if cuda and not self.failed and hasattr(torch, "compile"):
            if self.compiled is None:
                _raise_dynamo_limits(256)
                self.compiled = torch.compile(self.fn, dynamic=False)
            try:
                return self.compiled(*args)
            except Exception:
                self.failed = True
        return self.fn(*args)


def _tensor_key(t: torch.Tensor):
    return (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t._version, t.dtype, t.device)


def _stft_ri(d: MultiBandSTFTSubDisc, x: torch.Tensor) -> torch.Tensor:
    spec = torch.stft(x.squeeze(1).float(), d.n_fft, hop_length=d.hop, win_length=d.win, window=d.window,
                      return_complex=True)
    return torch.view_as_real(spec).permute(0, 3, 2, 1).contiguous()


def _mpd_trunk(d: PeriodDiscriminator, x: torch.Tensor, fmap: Optional[list], channels_last: bool) -> torch.Tensor:
    b, c, t = x.shape
    if t % d.period != 0:
        x = F.pad(x, (0, d.period - t % d.period), mode="reflect")
        t = x.size(-1)
    h = x.view(b, c, t // d.period, d.period)
    if channels_last:
        h = h.contiguous(memory_format=torch.channels_last)
    for conv in d.convs:
        h = F.leaky_relu(conv(h), 0.1)
        if fmap is not None:
            fmap.append(h)
    h = d.post(h)
    if fmap is not None:
        fmap.append(h)
    return h.flatten(1, -1)


def _stft_tower(d: MultiBandSTFTSubDisc, ri: torch.Tensor, fmap: Optional[list], channels_last: bool) -> torch.Tensor:
    """Eager ``MultiBandSTFTSubDisc.forward`` on a precomputed spectrum (one SN power iteration per conv)."""
    outs = []
    for (b0, b1), tower in zip(d.band_slices, d.band_convs):
        h = ri[..., b0:b1]
        if channels_last:
            h = h.contiguous(memory_format=torch.channels_last)
        for conv in tower:
            h = F.leaky_relu(conv(h), 0.1)
            if fmap is not None:
                fmap.append(h)
        outs.append(h)
    out = d.post(torch.cat(outs, dim=-1))
    if fmap is not None:
        fmap.append(out)
    return out.flatten(1, -1)


def _pair_conv(conv: nn.Conv2d, h: torch.Tensor) -> torch.Tensor:
    """Two consecutive weight evaluations (= two SN power iterations, real then fake) as one groups=2 conv."""
    w_r = conv.weight
    w_f = conv.weight
    w = torch.cat([w_r, w_f], dim=0)
    bias = None if conv.bias is None else torch.cat([conv.bias, conv.bias], dim=0)
    return F.conv2d(h, w, bias, conv.stride, conv.padding, conv.dilation, groups=2)


def _stft_tower_pair(d: MultiBandSTFTSubDisc, ri_r: torch.Tensor, ri_f: torch.Tensor, channels_last: bool
                     ) -> Tuple[torch.Tensor, torch.Tensor]:
    outs = []
    for (b0, b1), tower in zip(d.band_slices, d.band_convs):
        h = torch.cat([ri_r[..., b0:b1], ri_f[..., b0:b1]], dim=1)
        if channels_last:
            h = h.contiguous(memory_format=torch.channels_last)
        for conv in tower:
            h = F.leaky_relu(_pair_conv(conv, h), 0.1)
        outs.append(h)
    out = _pair_conv(d.post, torch.cat(outs, dim=-1))
    return out[:, :1].flatten(1, -1), out[:, 1:].flatten(1, -1)


class FastBalancedCritics48k(nn.Module):
    """Fast drop-in for :class:`BalancedCritics48k` sharing its ``mpd`` / ``mbstft`` submodules.

    ``FastBalancedCritics48k(critics).state_dict()`` has exactly ``critics.state_dict()``'s keys and tensors,
    and ``parameters()`` yields the same objects in the same order (``load_state_dict`` / optimisers / DDP work
    on either). Losses are those of the eager module:

    * ``d_loss``: MPD on ``cat(real, fake)`` (weight-norm weights are deterministic, every op is per-sample);
      MB-STFT evaluates each spectral-norm weight twice in the eager order (real, then fake) and runs both as
      one ``groups=2`` conv, so ``_u`` / ``_v`` and the losses match eager; no feature-map lists.
    * STFTs of ``real`` (no grad) and ``fake`` (differentiable when grad is enabled) are computed once in
      ``d_loss`` and reused by the next ``g_loss`` on the same tensors (matched by storage / shape / version).
      Explicit control: :meth:`compute_stft_cache`.
    * ``g_loss``: two passes like eager (real under ``no_grad``), compiled FP32 adv / FM reductions.
    """

    def __init__(self, critics: Optional[BalancedCritics48k] = None, *, mpd_concat: bool = True,
                 mpd_concat_g: bool = False, stft_grouped: bool = True, channels_last: bool = True,
                 cache_stft: bool = True, compile_losses: bool = True):
        super().__init__()
        critics = critics if critics is not None else BalancedCritics48k()
        if not isinstance(critics, BalancedCritics48k):
            raise TypeError(f"expected BalancedCritics48k, got {type(critics).__name__}")
        # Same module objects under the same names -> identical state_dict / parameters.
        self.mpd = critics.mpd
        self.mbstft = critics.mbstft
        self.__dict__["_base"] = critics  # unregistered back-reference
        self.mpd_concat = bool(mpd_concat)
        self.mpd_concat_g = bool(mpd_concat_g)
        self.stft_grouped = bool(stft_grouped)
        self.channels_last = bool(channels_last)
        self.cache_stft = bool(cache_stft)
        self.compile_losses = bool(compile_losses)
        self._d_red = _MaybeCompiled(_d_reduce)
        self._g_red = _MaybeCompiled(_g_reduce)
        self._cache = None

    @property
    def base(self) -> BalancedCritics48k:
        return self.__dict__["_base"]

    # ------------------------------------------------------------------ STFT cache
    def clear_stft_cache(self) -> None:
        self._cache = None

    def compute_stft_cache(self, real: torch.Tensor, fake: torch.Tensor
                           ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """STFTs of ``real`` (detached) and ``fake`` (differentiable if grad is enabled); cached for one ``g_loss``."""
        with torch.no_grad():
            ri_r = [_stft_ri(d, real) for d in self.mbstft]
        if torch.is_grad_enabled() and fake.requires_grad:
            ri_f = [_stft_ri(d, fake) for d in self.mbstft]
        else:
            with torch.no_grad():
                ri_f = [_stft_ri(d, fake) for d in self.mbstft]
        if self.cache_stft:
            self._cache = (_tensor_key(real), _tensor_key(fake), real, fake, ri_r, ri_f)
        return ri_r, ri_f

    def _take_cache(self, real: torch.Tensor, fake: torch.Tensor):
        c, self._cache = self._cache, None
        if c is None:
            return None
        kr, kf, _, _, ri_r, ri_f = c
        if kr != _tensor_key(real) or kf != _tensor_key(fake):
            return None
        if torch.is_grad_enabled() and fake.requires_grad and not ri_f[0].requires_grad:
            return None
        return ri_r, ri_f

    def _cuda(self, x: torch.Tensor) -> bool:
        return self.compile_losses and x.is_cuda

    def _cl(self, x: torch.Tensor) -> bool:
        return self.channels_last and x.is_cuda

    # ------------------------------------------------------------------ losses
    def d_loss(self, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
        cl = self._cl(real)
        fake_d = fake.detach()
        r_outs: List[torch.Tensor] = []
        f_outs: List[torch.Tensor] = []
        if self.mpd_concat and real.shape == fake.shape:
            x = torch.cat([real, fake_d.to(real.dtype)], dim=0)
            nb = real.size(0)
            for d in self.mpd:
                o = _mpd_trunk(d, x, None, cl)
                r_outs.append(o[:nb])
                f_outs.append(o[nb:])
        else:
            for d in self.mpd:
                r_outs.append(_mpd_trunk(d, real, None, cl))
            for d in self.mpd:
                f_outs.append(_mpd_trunk(d, fake_d, None, cl))
        ri_r, ri_f = self.compute_stft_cache(real, fake)
        pair = self.stft_grouped and real.shape == fake.shape
        for d, rr, rf in zip(self.mbstft, ri_r, ri_f):
            rf = rf.detach()
            if pair:
                ro, fo = _stft_tower_pair(d, rr, rf, cl)
            else:
                ro = _stft_tower(d, rr, None, cl)
                fo = _stft_tower(d, rf, None, cl)
            r_outs.append(ro)
            f_outs.append(fo)
        # eager order: all MPD then all MB-STFT for real and fake
        return self._d_red(r_outs, f_outs, cuda=self._cuda(real))

    def g_loss(self, real: torch.Tensor, fake: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cl = self._cl(real)
        cached = self._take_cache(real, fake)
        if cached is None:
            with torch.no_grad():
                ri_r = [_stft_ri(d, real) for d in self.mbstft]
            ri_f = [_stft_ri(d, fake) for d in self.mbstft]
        else:
            ri_r, ri_f = cached
        r_fm: List[torch.Tensor] = []
        f_fm: List[torch.Tensor] = []
        f_outs: List[torch.Tensor] = []
        if self.mpd_concat_g and real.shape == fake.shape:
            nb = real.size(0)
            x = torch.cat([real.detach(), fake.to(real.dtype)], dim=0)
            for d in self.mpd:
                fm: list = []
                o = _mpd_trunk(d, x, fm, cl)
                f_outs.append(o[nb:])
                r_fm.extend(t[:nb].detach() for t in fm)
                f_fm.extend(t[nb:] for t in fm)
        else:
            with torch.no_grad():
                for d in self.mpd:
                    _mpd_trunk(d, real, r_fm, cl)
            for d in self.mpd:
                f_outs.append(_mpd_trunk(d, fake, f_fm, cl))
        # spectral norm: real (power iteration 3) then fake (iteration 4) for every conv, as in eager g_loss
        with torch.no_grad():
            for d, rr in zip(self.mbstft, ri_r):
                _stft_tower(d, rr, r_fm, cl)
        for d, rf in zip(self.mbstft, ri_f):
            f_outs.append(_stft_tower(d, rf, f_fm, cl))
        return self._g_red(f_outs, r_fm, f_fm, cuda=self._cuda(real))

    def forward(self, real: torch.Tensor, fake: torch.Tensor, mode: str = "d"):
        """DDP-safe entry point (``mode="d"`` -> ``d_loss``; ``mode="g"`` -> ``(adv, fm)``)."""
        if mode == "d":
            return self.d_loss(real, fake)
        if mode == "g":
            return self.g_loss(real, fake)
        raise ValueError(f"Unknown mode={mode!r}")


def wrap_fast_critics48k(critics: BalancedCritics48k, **kwargs) -> FastBalancedCritics48k:
    """``FastBalancedCritics48k`` sharing ``critics``' submodules (checkpoint keys unchanged)."""
    return FastBalancedCritics48k(critics, **kwargs)


# ============================================================================ EMA


class ForeachEMA:
    """``ema = decay * ema + (1 - decay) * src`` over all parameters via ``torch._foreach_lerp_`` (rank 0).

    NOTE: ``update`` takes the *decay* (e.g. 0.999), unlike ``mvc_base_fast.ForeachEMA`` (lerp weight).
    """

    arg_is_decay = True

    def __init__(self, ema_model, src_model):
        ema_p = list(ema_model.parameters()) if isinstance(ema_model, nn.Module) else list(ema_model)
        src_p = list(src_model.parameters()) if isinstance(src_model, nn.Module) else list(src_model)
        if len(ema_p) != len(src_p):
            raise ValueError(f"EMA/source parameter count differs: {len(ema_p)} vs {len(src_p)}")
        groups: dict = {}
        for e, s in zip(ema_p, src_p):
            if e.shape != s.shape:
                raise ValueError(f"EMA/source shape differs: {tuple(e.shape)} vs {tuple(s.shape)}")
            groups.setdefault((e.device, e.dtype, s.device, s.dtype), ([], []))
            groups[(e.device, e.dtype, s.device, s.dtype)][0].append(e)
            groups[(e.device, e.dtype, s.device, s.dtype)][1].append(s)
        self.groups = list(groups.values())

    @torch.no_grad()
    def update(self, decay: float) -> None:
        w = 1.0 - float(decay)
        for ge, gs in self.groups:
            if ge[0].device == gs[0].device and ge[0].dtype == gs[0].dtype:
                torch._foreach_lerp_(ge, gs, w)
            else:
                for e, s in zip(ge, gs):
                    e.lerp_(s.to(e.device, e.dtype), w)

    __call__ = update


# ============================================================================ GAN step (reference) + CUDA graph


def _aux_enabled(comb_weight: float, lin_stft_loss_fn, lin_stft_weight: float) -> bool:
    return float(comb_weight) > 0.0 or (lin_stft_loss_fn is not None and float(lin_stft_weight) > 0.0)


def make_large48_gan_update(gen, critics, opt_g, opt_d, mel_loss_fn, *, gen_ddp=None, critics_ddp=None,
                            mel_w: float = 45.0, adv_w: float = 1.0, fm_w: float = 5.0, clip: float = 10.0,
                            autocast: bool = True, comb_weight: float = 0.0,
                            lin_stft_loss_fn: Optional[nn.Module] = None, lin_stft_weight: float = 0.0):
    """Reference ``update(ph, hz, uv, spk, wav, gan_w=1.0, ema_decay=None) -> (mel, adv, fm, d)``.

    Mirrors ``train_mvc_large48.py``: D step, then G step with frozen critics. Never zeroes G gradients (the
    caller zeroes them in place before an optional edge pass); D grads are zeroed in place. No host syncs.

    v4.1: ``comb_weight`` / ``lin_stft_loss_fn`` / ``lin_stft_weight`` (factory defaults, overridable per call by
    keyword, e.g. from :class:`MVCGANStepGraph48k`) add ``comb_weight * conv_transpose_phase_balance_loss(gen)
    + lin_stft_weight * lin_stft_loss_fn(fake, wav)`` to the G loss; the update then returns the 6-tuple
    ``(mel, adv, fm, d, comb, lin_stft)``. With both disabled it returns the v4.0 4-tuple unchanged.
    """
    gen_ddp = gen_ddp if gen_ddp is not None else gen
    critics_ddp = critics_ddp if critics_ddp is not None else critics
    g_params = list(gen.parameters())
    d_params = list(critics.parameters())

    def amp():
        return torch.autocast("cuda", dtype=torch.bfloat16) if autocast else nullcontext()

    def update(ph, hz, uv, spk, wav, gan_w: float = 1.0, ema_decay=None, *, comb_weight: Optional[float] = None,
               lin_stft_loss_fn: Optional[nn.Module] = None, lin_stft_weight: Optional[float] = None):
        cw = float(f_comb_w if comb_weight is None else comb_weight)
        lfn = f_lin_fn if lin_stft_loss_fn is None else lin_stft_loss_fn
        lw = float(f_lin_w if lin_stft_weight is None else lin_stft_weight)
        aux = _aux_enabled(cw, lfn, lw)
        fake = gen_ddp(ph, hz, uv, spk)
        wav_c = wav.unsqueeze(1)
        zero = wav.new_zeros(())
        d_l = adv_l = fm_l = zero
        if gan_w > 0.0:
            critics.requires_grad_(True)
            opt_d.zero_grad(set_to_none=False)
            with amp():
                d_loss = critics_ddp(wav_c, fake.unsqueeze(1), mode="d")
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(d_params, clip)
            opt_d.step()
            d_l = d_loss.detach()
        mel_l = mel_loss_fn(fake, wav)
        g_loss = mel_w * mel_l
        comb_l = lin_l = zero
        if aux:
            if cw > 0.0:
                comb = conv_transpose_phase_balance_loss(gen)
                g_loss = g_loss + cw * comb
                comb_l = comb.detach()
            if lfn is not None and lw > 0.0:
                lin = lfn(fake, wav)
                g_loss = g_loss + lw * lin
                lin_l = lin.detach()
        if gan_w > 0.0:
            critics.requires_grad_(False)
            with amp():
                adv, fm = critics.g_loss(wav_c, fake.unsqueeze(1))
            g_loss = g_loss + gan_w * (adv_w * adv + fm_w * fm)
            adv_l, fm_l = adv.detach(), fm.detach()
        g_loss.backward()
        torch.nn.utils.clip_grad_norm_(g_params, clip)
        opt_g.step()
        if gan_w > 0.0:
            critics.requires_grad_(True)
        if aux:
            return mel_l.detach(), adv_l, fm_l, d_l, comb_l, lin_l
        return mel_l.detach(), adv_l, fm_l, d_l

    f_comb_w, f_lin_fn, f_lin_w = float(comb_weight), lin_stft_loss_fn, float(lin_stft_weight)
    return update


class MVCGANStepGraph48k:
    """CUDA graph of the steady mature GAN step (``step > gan_start + gan_ramp``, ``gan_scale == 1.0``).

    Gradient contract (streaming-edge accumulation):

    * The captured region NEVER zeroes G gradients. ``__call__(ph, hz, uv, spk, wav)`` (the trainer's update
      order) accumulates the main G gradients on top of whatever ``p.grad`` holds (e.g. the edge pass run under
      DDP ``no_sync`` after the caller's in-place ``opt_g.zero_grad(set_to_none=False)``), then clips & steps.
    * :meth:`replay` ``(wav48, ph, hz, uv, spk_id, zero_g_grad=True)`` optionally zeroes G grads IN PLACE,
      eagerly, before the replay (pass ``zero_g_grad=False`` after an edge pass).
    * G / D gradient tensors must stay the same objects after capture (never ``set_to_none=True``); this is
      checked on every replay.

    Optimisers: ``capturable=True`` with 0-D CUDA LR tensors ``lr_g_t`` / ``lr_d_t`` (an existing CUDA tensor LR
    on the param groups is reused, so the trainer's ``fill_`` keeps working). Random excitation phase / noise
    stay fresh: PyTorch's graph-safe Philox advances its offset on every replay.
    The update's outputs are static tensors overwritten by the next replay (consume or clone them).

    v4.1 auxiliary losses: when ``comb_weight > 0`` or (``lin_stft_loss_fn`` and ``lin_stft_weight > 0``), every
    eager warmup / captured call passes ``comb_weight=, lin_stft_loss_fn=, lin_stft_weight=`` to ``update`` (whose
    signature must accept them, as :func:`make_large48_gan_update` and the trainer's ``_update`` do); both losses
    are pure static-shape tensor math, so they are captured with the rest of the step. :meth:`losses` names
    the latest outputs (``mel, adv, fm, d, comb, lin_stft``; ``comb`` / ``lin_stft`` are 0-D zeros when absent).
    Disabled (default) the update is called with exactly the v4.0 arguments.
    """

    MIN_WARMUP = 12  # DDP needs >= 11 eager iterations before capture
    LOSS_NAMES = ("mel", "adv", "fm", "d", "comb", "lin_stft")

    def __init__(self, update: Callable, opt_g, opt_d, device=None, *, warmup: int = 12, gan_w: float = 1.0,
                 ema_decay: Optional[float] = None, min_warmup: Optional[int] = None, comb_weight: float = 0.0,
                 lin_stft_loss_fn: Optional[nn.Module] = None, lin_stft_weight: float = 0.0):
        self.update = update
        self.comb_weight = float(comb_weight)
        self.lin_stft_loss_fn = lin_stft_loss_fn
        self.lin_stft_weight = float(lin_stft_weight)
        self.aux_enabled = _aux_enabled(self.comb_weight, lin_stft_loss_fn, self.lin_stft_weight)
        self.device = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
        floor = self.MIN_WARMUP if min_warmup is None else int(min_warmup)
        self.warmup = max(floor, int(warmup))
        self.gan_w = float(gan_w)
        self.ema_decay = ema_decay
        self.opt_g, self.opt_d = opt_g, opt_d
        self.g_params = [p for grp in opt_g.param_groups for p in grp["params"]]
        self.d_params = [p for grp in opt_d.param_groups for p in grp["params"]]
        self.lr_g_t = self._bind(opt_g)
        self.lr_d_t = self._bind(opt_d)
        self.graph = None
        self.static_inputs = None
        self.outputs = None
        self.n_warm = 0
        self.n_replay = 0
        self._side = None
        self._grads: Optional[List[Optional[torch.Tensor]]] = None

    # aliases used by the Stage-1 trainer
    @property
    def g_lr_buf(self) -> torch.Tensor:
        return self.lr_g_t

    @property
    def d_lr_buf(self) -> torch.Tensor:
        return self.lr_d_t

    def _bind(self, opt) -> torch.Tensor:
        lr0 = opt.param_groups[0]["lr"]
        if torch.is_tensor(lr0) and lr0.device == self.device and lr0.dim() == 0 and \
                all(g["lr"] is lr0 for g in opt.param_groups):
            buf = lr0
        else:
            v = float(lr0.item()) if torch.is_tensor(lr0) else float(lr0)
            buf = torch.full((), v, device=self.device, dtype=torch.float32)
        for group in opt.param_groups:
            group.update(capturable=True, lr=buf)
        return buf

    @property
    def captured(self) -> bool:
        return self.graph is not None

    def _call_update(self, inputs):
        if self.aux_enabled:
            return self.update(*inputs, self.gan_w, self.ema_decay, comb_weight=self.comb_weight,
                               lin_stft_loss_fn=self.lin_stft_loss_fn, lin_stft_weight=self.lin_stft_weight)
        return self.update(*inputs, self.gan_w, self.ema_decay)

    def losses(self, outputs=None) -> dict:
        """``{mel, adv, fm, d, comb, lin_stft}`` 0-D tensors of ``outputs`` (default: the latest step's)."""
        out = self.outputs if outputs is None else outputs
        if out is None:
            return {}
        out = tuple(out)
        zero = out[0].new_zeros(()) if out else None
        return {k: (out[i] if i < len(out) else zero) for i, k in enumerate(self.LOSS_NAMES)}

    @property
    def comb_l(self) -> Optional[torch.Tensor]:
        return self.losses().get("comb")

    @property
    def lin_stft_l(self) -> Optional[torch.Tensor]:
        return self.losses().get("lin_stft")

    def set_lrs(self, lr_g: float, lr_d: float) -> None:
        self.lr_g_t.fill_(float(lr_g))
        self.lr_d_t.fill_(float(lr_d))

    def zero_g_grads(self) -> None:
        """In-place (storage-preserving) zero of G gradients; never sets them to ``None``."""
        grads = [p.grad for p in self.g_params if p.grad is not None]
        if grads:
            torch._foreach_zero_(grads)

    def _on_stream(self, fn):
        cur = torch.cuda.current_stream(self.device)
        if cur != torch.cuda.default_stream(self.device):
            return fn(cur)
        if self._side is None:
            self._side = torch.cuda.Stream(device=self.device)
        self._side.wait_stream(cur)
        with torch.cuda.stream(self._side):
            out = fn(self._side)
        cur.wait_stream(self._side)
        return out

    def _materialize_grads(self) -> None:
        for p in self.g_params + self.d_params:
            if p.requires_grad and p.grad is None:
                p.grad = torch.zeros_like(p)

    def _capture(self, stream, inputs):
        self._materialize_grads()
        before = [p.grad for p in self.g_params + self.d_params]
        ptrs = [None if g is None else g.data_ptr() for g in before]
        self.static_inputs = tuple(torch.empty_like(x) for x in inputs)
        for buf, x in zip(self.static_inputs, inputs):
            buf.copy_(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
            self.outputs = self._call_update(self.static_inputs)
        self.graph = graph
        after = [p.grad for p in self.g_params + self.d_params]
        moved = sum(1 for a, b, pb in zip(after, before, ptrs)
                    if (a is not b) or (a is not None and a.data_ptr() != pb))
        if moved:
            raise RuntimeError(f"{moved} gradient tensors were re-allocated during capture; "
                               "use zero_grad(set_to_none=False) and warm up before capturing")
        self._grads = after
        graph.replay()  # capture only records; run this step now
        return self.outputs

    def _check_grads(self) -> None:
        for p, g in zip(self.g_params + self.d_params, self._grads):
            if p.grad is not g:
                raise RuntimeError("gradient tensor replaced after CUDA-graph capture (set_to_none=True?)")

    def __call__(self, *inputs):
        """``(ph, hz, uv, spk, wav)`` -> update outputs. Accumulates on existing G grads (never zeroes them)."""

        def body(stream):
            if self.graph is None:
                if self.n_warm < self.warmup:
                    self.n_warm += 1
                    self.outputs = self._call_update(inputs)
                    return self.outputs
                return self._capture(stream, inputs)
            if len(inputs) != len(self.static_inputs):
                raise ValueError(f"GAN graph expects {len(self.static_inputs)} inputs, got {len(inputs)}")
            for buf, x in zip(self.static_inputs, inputs):
                if buf.shape != x.shape or buf.dtype != x.dtype:
                    raise ValueError(f"GAN graph input changed: {tuple(buf.shape)}/{buf.dtype} -> "
                                     f"{tuple(x.shape)}/{x.dtype}")
                buf.copy_(x, non_blocking=True)
            self._check_grads()
            self.graph.replay()
            self.n_replay += 1
            return self.outputs

        return self._on_stream(body)

    def replay(self, wav48, ph, hz, uv, spk_id, zero_g_grad: bool = True):
        """Contract entry: optionally zero G grads in place (outside the graph), then run / replay the step."""
        if zero_g_grad:
            self.zero_g_grads()
        return self(ph, hz, uv, spk_id, wav48)


# ============================================================================ micro-benchmark (GPU)


def _bench(argv: Optional[Sequence[str]] = None) -> None:  # pragma: no cover - manual GPU tool
    import argparse
    import time

    ap = argparse.ArgumentParser(description="Fused anti-aliased Snake vs eager (CUDA)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args(argv)
    dev = torch.device("cuda")
    shapes = [(80, 240 * args.frames), (40, 480 * args.frames), (160, 48 * args.frames)]

    def timeit(fn):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3 / args.iters

    for c, t in shapes:
        m = AntiAliasedSnake1d(c).to(dev)
        fm = FusedAntiAliasedSnake1d.from_module(AntiAliasedSnake1d(c).to(dev))
        x = torch.randn(args.batch, c, t, device=dev, requires_grad=True)

        def run(mod):
            def f():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = mod(x.to(torch.bfloat16))
                y.float().square().mean().backward()
            return f

        te, tf = timeit(run(m)), timeit(run(fm))
        print(f"C={c:4d} T={t:6d}  eager fwd+bwd {te:7.2f} ms   fused {tf:7.2f} ms   x{te / tf:5.2f}")


if __name__ == "__main__":  # pragma: no cover
    _bench()
