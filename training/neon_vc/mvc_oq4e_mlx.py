"""oQ4e: imatrix-calibrated, LSQ-refit, mixed-precision MLX quantization for the Stage-2 MVC models.

Everything is stored in the **standard MLX affine group format** (``mx.quantize`` / ``mx.dequantize`` /
``mx.quantized_matmul``): per group of ``G`` input weights, ``w ~= scale * q + bias`` with ``q`` in
``[0, 2**bits - 1]`` packed little-endian into ``uint32`` words. Only *how* ``(q, scale, bias)`` are chosen
differs from ``mx.quantize``:

1. **Audio-calibrated importance matrix** (``imatrix``). For every quantizable ``W [out, in]`` the diagonal
   input second moment ``I_j = E[x_j^2]`` is collected over the frames of real speech (+ a little synthetic
   speech-like audio) run through the FP32 model. For a conv ``W [C_out, C_in, K]`` (flattened to
   ``[C_out, C_in*K]``) the per-channel moment is shared by its ``K`` taps. ``sum_j I_j (w_j - w^_j)^2`` is the
   expected squared output error of the layer under a diagonal input covariance.
2. **oQe weighted least-squares group refit.** For each group: start from the min/max range (optionally a
   grid of clipped ranges, ``shrink=``) *and* ``mx.quantize``'s own ``(scale, bias)``; alternate
   ``q = clip(round((w - b) / s), 0, n)`` with the closed-form weighted linear regression
   ``(s, b) = argmin sum_j I_j (w_j - s q_j - b)^2``; every candidate is evaluated *after* rounding ``(s, b)`` to the storage dtype, and the per-group best is kept. Both steps are
   exact minimisers, and the ``mx.quantize`` solution is in the candidate set, so oQe is never worse than
   the naive quantizer on the imatrix-weighted error (per group). (Measured on the real MVC weights: a
   clipped-range grid lowers the weight error further but *raises* the end-to-end distortion of the vocoder
   and the pitch student - outlier weights matter - so the default starts from the full range only.)
3. **Layer sensitivity + mixed-precision allocation.** Each candidate layer is quantized at 4 / 6 / 8 bits
   (weighted error ``E_l(b)``) and - when an end-to-end probe is given - the model output distortion with
   *only that layer* at 4 bits, ``s_l``, is measured on the calibration audio. The predicted output
   distortion ``D_l(b) = s_l * E_l(b) / E_l(4)`` (or ``E_l(b) / sum I w^2`` without a probe) is minimised by
   a greedy distortion-reduction-per-bit allocator under a target average weight bitwidth (``4.8`` = oQ4e;
   nominal code bits of the quantized layers - FP16 scales + biases at ``G = 64`` add another 0.5 bit/weight).
4. **Hard audio-safety protections.** Sine source / merge, Snake alphas, FiLM, cond_pre, speaker table,
   LayerNorms, ``in_proj`` / ``post`` / ``stem``, depthwise / positional / source convs, LayerScale gammas,
   biases and the salience / content output heads are never quantized (kept FP16/FP32).

Runtime:

* :class:`OQRMVPEStudentMLX` / :class:`OQContentStudentMLX` - drop-in subclasses of the MLX frontends whose
  ConvNeXt ``pw1/pw2`` and Transformer ``qkv/proj/fc1/fc2`` run as ``mx.quantized_matmul`` (``mx.compile``-d
  streaming graph unchanged).
* ``MVCBaseMLX`` (custom fused Metal conv graph): quantized weights are stored packed in the bundle and
  dequantized once at load (:func:`mvc_apply_dense`) - storage compression, FP16/FP32 compute.
* :func:`save_bundle` / :func:`load_bundle` - compact ``.safetensors`` (or ``.npz``) bundles.

``mlx`` is optional: importing this module never fails without it.
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:  # optional dependency (Apple Silicon)
    import mlx.core as mx
except Exception:  # noqa: BLE001
    mx = None  # type: ignore[assignment]

from . import mvc_frontends_mlx as FE

__all__ = [
    "QTensor", "QuantReport", "pack_affine", "unpack_affine", "naive_quantize", "oqe_quantize",
    "weighted_error", "allocate_bits", "quantize_layers", "is_protected", "PROTECTED_PATTERNS",
    "OQRMVPEStudentMLX", "OQContentStudentMLX", "frontend_candidates", "collect_frontend_imatrix",
    "quantize_frontend", "frontend_sensitivity_fn", "mvc_candidates", "mvc_flatten", "mvc_unflatten",
    "mvc_collect_imatrix", "mvc_apply_dense", "quantize_mvc_dense", "save_bundle", "load_bundle",
    "load_frontend_bundle", "save_frontend_bundle", "save_mvc_bundle", "load_mvc_bundle", "load_calibration_audio", "synthetic_speechlike", "model_bytes",
]

BITS_CHOICES = (4, 6, 8)
FP_BITS = 16

# ----------------------------------------------------------------------------- protections
# Matched against frontend parameter names (``b3.pw1``, ``h0.fc``, ``stem``) and MVCBaseNet dense keys
# (``resblocks.0.1.c1.2.weight``, ``sine.merge.weight``, ...). A protected tensor is NEVER quantized.
PROTECTED_PATTERNS: tuple[str, ...] = (
    r"(^|\.)sine(\.|$)",            # CleanSineGen24k phase / merge
    r"log_alpha", r"(^|\.)alpha$",  # Snake1d alphas
    r"(^|\.)a[12]_\d+$",
    r"^films\.", r"film",           # SpeakerFiLM
    r"^cond_pre\.", r"^spk_emb\.",  # speaker conditioning
    r"norm", r"(^|\.)ln_",          # LayerNorm
    r"^post(\.|_act|$)",            # final Snake + conv
    r"^in_proj(\.|$)",
    r"^stem",                       # frontend stems (+ stem_norm)
    r"^h\d+\.", r"^heads\.",        # salience / content output heads
    r"\.pos(\.|$)", r"\.dw(\.|$)", r"dw_",   # depthwise / positional convs
    r"^src_convs\.",                # excitation injection
    r"gamma",                       # LayerScale
    r"\.bias$", r"\.b$",            # biases
)
_PROTECTED_RE = re.compile("|".join(PROTECTED_PATTERNS))


def is_protected(name: str) -> bool:
    return bool(_PROTECTED_RE.search(name))


def _require_mlx() -> None:
    if mx is None:
        raise ImportError("mlx is not installed; `pip install mlx` (Apple Silicon)")


def _mxdt(name):
    return FE._dtype(name)


# ============================================================================ packing
def pack_affine(q: np.ndarray, bits: int) -> np.ndarray:
    """``q [R, C]`` ints in ``[0, 2**bits)`` -> standard MLX ``uint32 [R, C*bits/32]`` (little-endian bit stream)."""
    q = np.asarray(q).astype(np.uint64)
    r, c = q.shape
    if (c * bits) % 32:
        raise ValueError(f"row length {c} x {bits} bits is not a multiple of 32")
    if bits in (2, 4, 8):
        per = 32 // bits
        qq = q.reshape(r, c // per, per)
        sh = (np.arange(per, dtype=np.uint64) * np.uint64(bits))
        return np.bitwise_or.reduce(qq << sh, axis=-1).astype(np.uint32)
    # generic: 32 values -> ``bits`` words
    qq = q.reshape(r, c // 32, 32)
    out = np.zeros((r, c // 32, bits), np.uint64)
    m32 = np.uint64(0xFFFFFFFF)
    for i in range(32):
        pos = i * bits
        w, off = divmod(pos, 32)
        out[:, :, w] |= (qq[:, :, i] << np.uint64(off)) & m32
        if off + bits > 32:
            out[:, :, w + 1] |= qq[:, :, i] >> np.uint64(32 - off)
    return out.reshape(r, c // 32 * bits).astype(np.uint32)


def unpack_affine(wq: np.ndarray, bits: int, cols: int) -> np.ndarray:
    """Inverse of :func:`pack_affine` -> ``int64 [R, cols]``."""
    wq = np.asarray(wq).astype(np.uint64)
    r = wq.shape[0]
    words = wq.reshape(r, cols // 32, bits)
    mask = np.uint64((1 << bits) - 1)
    out = np.zeros((r, cols // 32, 32), np.uint64)
    for i in range(32):
        pos = i * bits
        w, off = divmod(pos, 32)
        v = words[:, :, w] >> np.uint64(off)
        if off + bits > 32:
            v = v | (words[:, :, w + 1] << np.uint64(32 - off))
        out[:, :, i] = v & mask
    return out.reshape(r, cols).astype(np.int64)


# ============================================================================ tensors
@dataclass
class QTensor:
    """One standard-MLX affine-quantized matrix ``[out, in]`` (+ its original tensor shape)."""

    wq: Any            # mx uint32 [out, in*bits/32]
    scales: Any        # mx [out, in/G]
    biases: Any        # mx [out, in/G]
    bits: int
    group_size: int
    shape2d: tuple[int, int]
    orig_shape: tuple[int, ...] = ()
    method: str = "oqe"

    def dequantize(self, dtype=None):
        w = mx.dequantize(self.wq, self.scales, self.biases, group_size=self.group_size, bits=self.bits)
        return w if dtype is None else w.astype(dtype)

    @property
    def nbytes(self) -> int:
        return int(self.wq.nbytes + self.scales.nbytes + self.biases.nbytes)

    @property
    def n_params(self) -> int:
        return int(self.shape2d[0] * self.shape2d[1])

    @property
    def bpw(self) -> float:
        return 8.0 * self.nbytes / self.n_params


def _f(dt):
    return mx.float16 if str(dt) in ("float16", "mlx.core.float16") or dt is mx.float16 else mx.float32


def weighted_error(w: np.ndarray, w_hat: np.ndarray, imatrix: np.ndarray | None) -> float:
    """``sum_{o,j} I_j (w_oj - w^_oj)^2`` in float64 (``I = 1`` when ``imatrix is None``)."""
    d = np.asarray(w, np.float64) - np.asarray(w_hat, np.float64)
    if imatrix is None:
        return float(np.sum(d * d))
    return float(np.sum(d * d * np.asarray(imatrix, np.float64)[None, :]))


def naive_quantize(w: np.ndarray, bits: int, group_size: int = 64, scale_dtype="float16") -> QTensor:
    """Plain ``mx.quantize`` (min/max per group), scales/biases cast to the storage dtype."""
    _require_mlx()
    w = np.asarray(w, np.float32)
    wq, s, b = mx.quantize(mx.array(w), group_size=group_size, bits=bits)
    sd = _f(scale_dtype)
    s, b = s.astype(sd), b.astype(sd)
    mx.eval(wq, s, b)
    return QTensor(wq, s, b, bits, group_size, tuple(w.shape), tuple(w.shape), "naive")


def _prep_imatrix(imatrix, cols):
    if imatrix is None:
        return np.ones(cols, np.float32)
    im = np.asarray(imatrix, np.float64).reshape(-1)
    if im.shape[0] != cols:
        raise ValueError(f"imatrix has {im.shape[0]} entries, weight has {cols} input columns")
    im = np.maximum(im, 0.0)
    mean = float(im.mean()) if im.size else 1.0
    im = im + 1e-4 * max(mean, 1e-12)       # dead inputs still constrain the fit a little
    return (im / max(mean, 1e-12)).astype(np.float32)


def oqe_quantize(w: np.ndarray, imatrix: np.ndarray | None, bits: int, group_size: int = 64,
                 iters: int = 8, shrink: Iterable[float] = (1.0,),
                 scale_dtype="float16") -> QTensor:
    """imatrix-weighted alternating least-squares group refit -> standard MLX packed :class:`QTensor`."""
    _require_mlx()
    w = np.asarray(w, np.float32)
    r, c = w.shape
    if c % group_size:
        raise ValueError(f"in-dim {c} not divisible by group_size {group_size}")
    ng, n = c // group_size, float((1 << bits) - 1)
    sd = _f(scale_dtype)
    W = mx.array(w).reshape(r, ng, group_size)
    I = mx.array(_prep_imatrix(imatrix, c)).reshape(1, ng, group_size)
    Sw = mx.sum(I, axis=-1, keepdims=True)                       # [1, ng, 1]
    Sx = mx.sum(I * W, axis=-1, keepdims=True)                   # [r, ng, 1]

    def rnd(a):
        return a.astype(sd).astype(mx.float32)

    def qstep(s, b):
        s_safe = mx.where(mx.abs(s) < 1e-7, mx.where(s < 0, -1e-7, 1e-7), s)
        return mx.clip(mx.round((W - b) / s_safe), 0.0, n)

    def err(s, b, q):  # scored on the reconstruction mx.dequantize returns (rounded to the scale dtype)
        d = W - rnd(s * q + b)
        return mx.sum(I * d * d, axis=-1, keepdims=True)

    def lsq(q, s, b):
        Sq = mx.sum(I * q, axis=-1, keepdims=True)
        Sqq = mx.sum(I * q * q, axis=-1, keepdims=True)
        Sqx = mx.sum(I * q * W, axis=-1, keepdims=True)
        det = Sw * Sqq - Sq * Sq
        ok = det > 1e-9 * Sw * mx.maximum(Sqq, 1e-12)
        det_s = mx.where(ok, det, 1.0)
        s_new = (Sw * Sqx - Sq * Sx) / det_s
        b_new = (Sx - s_new * Sq) / Sw
        return mx.where(ok, s_new, s), mx.where(ok, b_new, b)

    wmin = mx.min(W, axis=-1, keepdims=True)
    wmax = mx.max(W, axis=-1, keepdims=True)
    inits = []
    for rr in shrink:
        lo, hi = wmin * rr, wmax * rr
        inits.append((mx.maximum(hi - lo, 1e-8) / n, lo))
    wq0, s0, b0 = mx.quantize(mx.array(w), group_size=group_size, bits=bits)   # mx.quantize's own solution
    q0 = mx.array(unpack_affine(np.array(wq0), bits, c).astype(np.float32)).reshape(r, ng, group_size)
    inits.append((s0.reshape(r, ng, 1), b0.reshape(r, ng, 1), q0))   # exact naive codes (as naive_quantize)

    best_e = best_s = best_b = best_q = None
    for init in inits:
        s, b = init[0], init[1]
        q_fixed = init[2] if len(init) > 2 else None
        for _ in range(iters + 1):
            s, b = rnd(s), rnd(b)
            q = qstep(s, b) if q_fixed is None else q_fixed
            q_fixed = None
            e = err(s, b, q)
            if best_e is None:
                best_e, best_s, best_b, best_q = e, s, b, q
            else:
                better = e < best_e
                best_e = mx.where(better, e, best_e)
                best_s = mx.where(better, s, best_s)
                best_b = mx.where(better, b, best_b)
                best_q = mx.where(better, q, best_q)
            s, b = lsq(q, s, b)
        mx.eval(best_e, best_s, best_b, best_q)
    q = best_q.astype(mx.uint32).reshape(r, c)
    wq = mx.array(pack_affine(np.array(q), bits))
    scales = best_s.reshape(r, ng).astype(sd)
    biases = best_b.reshape(r, ng).astype(sd)
    mx.eval(wq, scales, biases)
    return QTensor(wq, scales, biases, bits, group_size, (r, c), (r, c), "oqe")


# ============================================================================ allocation
@dataclass
class LayerStat:
    name: str
    n_params: int
    rel_err: dict[int, float] = field(default_factory=dict)       # E_l(b) / sum I w^2
    werr: dict[int, float] = field(default_factory=dict)          # E_l(b)
    e2e4: float | None = None                                      # output distortion, only this layer at 4 bits
    bits: int = FP_BITS

    def distortion(self, b: int) -> float:
        if b >= FP_BITS:
            return 0.0
        if self.e2e4 is not None:
            return self.e2e4 * self.werr[b] / max(self.werr[4], 1e-30)
        return self.rel_err[b]


def allocate_bits(stats: Mapping[str, LayerStat], target_bits: float,
                  choices: tuple[int, ...] = BITS_CHOICES) -> dict[str, int]:
    """Greedy: start every layer at ``min(choices)``, then repeatedly take the upgrade with the largest predicted
    distortion reduction per added weight-bit until the param-weighted mean bitwidth would exceed ``target_bits``."""
    ch = sorted(choices)
    bits = {k: ch[0] for k in stats}
    total = sum(s.n_params for s in stats.values())
    budget = target_bits * total
    used = sum(bits[k] * stats[k].n_params for k in stats)
    while True:
        best, best_gain = None, 0.0
        for k, st in stats.items():
            i = ch.index(bits[k])
            if i + 1 >= len(ch):
                continue
            nb = ch[i + 1]
            cost = (nb - bits[k]) * st.n_params
            if used + cost > budget + 1e-6:
                continue
            gain = (st.distortion(bits[k]) - st.distortion(nb)) / cost
            if gain > best_gain:
                best, best_gain = (k, nb, cost), gain
        if best is None:
            return bits
        k, nb, cost = best
        bits[k] = nb
        used += cost


@dataclass
class QuantReport:
    method: str
    group_size: int
    target_bits: float | None
    layers: dict[str, LayerStat]
    bits: dict[str, int]
    weighted_err: dict[str, float]

    @property
    def avg_bits(self) -> float:
        n = sum(self.layers[k].n_params for k in self.bits)
        return sum(self.bits[k] * self.layers[k].n_params for k in self.bits) / max(n, 1)

    def to_json(self) -> dict:
        return {"method": self.method, "group_size": self.group_size, "target_bits": self.target_bits,
                "avg_bits_quantized": round(self.avg_bits, 4),
                "bits_histogram": {str(b): sum(self.layers[k].n_params for k, v in self.bits.items() if v == b)
                                   for b in sorted(set(self.bits.values()))},
                "layers": {k: {"n": self.layers[k].n_params, "bits": self.bits[k],
                               "rel_err": {str(b): float(f"{v:.4e}") for b, v in self.layers[k].rel_err.items()},
                               "e2e4": None if self.layers[k].e2e4 is None else float(f"{self.layers[k].e2e4:.4e}"),
                               "weighted_err": float(f"{self.weighted_err[k]:.4e}")}
                           for k in self.bits}}


def quantize_layers(weights: Mapping[str, np.ndarray], imatrix: Mapping[str, np.ndarray], method: str = "oq4e",
                    bits: int = 4, target_bits: float = 4.8, group_size: int = 64,
                    sensitivity_fn: Callable[[dict[str, np.ndarray]], float] | None = None,
                    choices: tuple[int, ...] = BITS_CHOICES, scale_dtype="float16",
                    verbose: bool = False) -> tuple[dict[str, QTensor], QuantReport]:
    """Quantize ``{name: W [out, in]}``.

    ``method``: ``"naive"`` (uniform ``mx.quantize`` at ``bits``), ``"oq"`` (uniform oQe LSQ at ``bits``) or
    ``"oq4e"`` (oQe + sensitivity analysis + mixed 4/6/8 allocation at ``target_bits``). Protected names raise.
    """
    for k in weights:
        if is_protected(k):
            raise ValueError(f"refusing to quantize protected tensor {k!r}")
    stats: dict[str, LayerStat] = {}
    cache: dict[tuple[str, int], QTensor] = {}
    for k, w in weights.items():
        w = np.asarray(w, np.float32)
        im = imatrix.get(k) if imatrix is not None else None
        imp = _prep_imatrix(im, w.shape[1]).astype(np.float64)
        sig = float(np.sum(w.astype(np.float64) ** 2 * imp[None]))
        st = LayerStat(k, int(w.size))
        levels = choices if method == "oq4e" else (bits,)
        for b in levels:
            qt = naive_quantize(w, b, group_size, scale_dtype) if method == "naive" else \
                oqe_quantize(w, im, b, group_size, scale_dtype=scale_dtype)
            cache[(k, b)] = qt
            e = weighted_error(w, np.array(qt.dequantize(mx.float32)), imp)
            st.werr[b], st.rel_err[b] = e, e / max(sig, 1e-30)
        stats[k] = st
    if method == "oq4e":
        if sensitivity_fn is not None:
            for k in weights:
                stats[k].e2e4 = float(sensitivity_fn({k: np.array(cache[(k, 4)].dequantize(mx.float32))}))
                if verbose:
                    print(f"  [sens] {k:28s} rel4={stats[k].rel_err[4]:.3e} e2e4={stats[k].e2e4:.3e}")
        alloc = allocate_bits(stats, target_bits, choices)
    else:
        alloc = {k: bits for k in weights}
    out, werr = {}, {}
    for k, b in alloc.items():
        qt = cache[(k, b)]
        qt.orig_shape = tuple(np.shape(weights[k]))
        qt.method = method
        out[k] = qt
        stats[k].bits = b
        werr[k] = stats[k].werr[b]
    return out, QuantReport(method, group_size, target_bits if method == "oq4e" else None, stats, alloc, werr)


# ============================================================================ frontends (RMVPE / Content)
class _QLinMixin:
    q: dict[str, QTensor]
    _rec: dict[str, list] | None

    def _setup_q(self, qlayers: Mapping[str, QTensor] | None):
        self.q = {}
        self._rec = None
        for k, qt in (qlayers or {}).items():
            if is_protected(k):
                raise ValueError(f"protected layer {k!r} cannot be quantized")
            self.q[k] = QTensor(qt.wq, qt.scales.astype(self.dtype), qt.biases.astype(self.dtype), qt.bits,
                                qt.group_size, qt.shape2d, qt.orig_shape, qt.method)
            self.p.pop(k + ".wt", None)
        if self.q:
            mx.eval({k: (v.scales, v.biases) for k, v in self.q.items()})

    def _ql(self, x, name):
        if self._rec is not None:
            x32 = x.astype(mx.float32)
            s = mx.sum((x32 * x32).reshape(-1, x.shape[-1]), axis=0)
            acc = self._rec.setdefault(name, [mx.zeros_like(s), 0])
            acc[0] = acc[0] + s
            acc[1] += int(np.prod(x.shape[:-1]))
        qt = self.q.get(name)
        if qt is None:
            return mx.addmm(self.p[name + ".b"], x, self.p[name + ".wt"])
        return mx.quantized_matmul(x, qt.wq, qt.scales, qt.biases, transpose=True, group_size=qt.group_size,
                                   bits=qt.bits) + self.p[name + ".b"]

    def weight(self, name) -> np.ndarray:
        """Dense ``[out, in]`` float32 of a linear (dequantized if quantized)."""
        if name in self.q:
            return np.array(self.q[name].dequantize(mx.float32))
        return np.array(self.p[name + ".wt"].astype(mx.float32)).T

    def model_bytes(self) -> int:
        return model_bytes(self.p, self.q)


class OQRMVPEStudentMLX(_QLinMixin, FE.RMVPEStudentMLX):
    """``RMVPEStudentMLX`` whose ConvNeXt ``pw1 / pw2`` may run as ``mx.quantized_matmul``."""

    kind = "rmvpe_student"

    def __init__(self, params, config, dtype="float32", compile_model=True, mel=None, qlayers=None):
        super().__init__(params, config, dtype, compile_model, mel)
        self._setup_q(qlayers)

    def _backbone(self, mel, conv):
        p = self.p
        n = mel.shape[1]
        x = FE._ln(self._ql(mel.astype(self.dtype), "stem"), p, "stem_norm")
        new = []
        for i in range(self.blocks):
            xc = mx.concatenate((conv[i], x), axis=1)
            new.append(xc[:, -self.pads[i]:])
            y = FE._depthwise(xc, p[f"b{i}.dw.w"], p[f"b{i}.dw.b"], n, self.kernel, self.dilations[i])
            y = self._ql(FE._silu(self._ql(FE._ln(y, p, f"b{i}.norm"), f"b{i}.pw1")), f"b{i}.pw2")
            x = x + p[f"b{i}.gamma"] * y
        return x, new

    def _head(self, h, j: int):
        o = self._ql(FE._silu(self._ql(FE._ln(h, self.p, f"h{j}.norm"), f"h{j}.fc1")), f"h{j}.fc2")
        return o[..., :FE.N_BINS], o[..., FE.N_BINS]


class OQContentStudentMLX(_QLinMixin, FE.ContentStudentMLX):
    """``ContentStudentMLX`` whose Transformer ``qkv / proj / fc1 / fc2`` may run as ``mx.quantized_matmul``."""

    kind = "content_student"

    def __init__(self, params, config, dtype="float32", compile_model=True, mel=None, qlayers=None):
        super().__init__(params, config, dtype, compile_model, mel)
        self._setup_q(qlayers)

    def _backbone(self, mel, st):
        p = self.p
        B, n, _ = mel.shape
        H, hd, W = self.heads_n, self.head_dim, self.window
        nv = st["nv"]
        qi = mx.arange(n)[:, None]
        kj = mx.arange(W + n)[None, :]
        mask = (kj > qi) & (kj <= W + qi) & (kj >= (W - nv))
        scale = 1.0 / math.sqrt(hd)
        stem_new = None
        if self.stem_type == "conv2d":
            x2d = mel.astype(self.dtype)[:, :, :, None]
            stem_new = []
            for idx_s, (k_name, fpad) in enumerate((("c1", 2), ("c2", 2), ("c3", 1))):
                xc = mx.concatenate((st["stem"][idx_s], x2d), axis=1)
                stem_new.append(xc[:, -2:])
                n_name = f"n{idx_s + 1}"
                x2d = mx.conv2d(xc, p[f"stem.{k_name}.w"], stride=(1, 2), padding=(0, fpad)) + p[f"stem.{k_name}.b"]
                x2d = FE._silu(FE._frame_gn2d(x2d, p[f"stem.{n_name}.w"], p[f"stem.{n_name}.b"], groups=8))
            x = x2d.transpose(0, 1, 3, 2).reshape(B, n, -1)
            x = FE._ln(self._ql(x, "stem.proj"), p, "stem.norm")
        else:
            x = FE._ln(self._ql(mel.astype(self.dtype), "stem"), p, "stem_norm")
        conv_new, k_new, v_new = [], [], []
        for i in range(self.blocks):
            y = FE._ln(x, p, f"b{i}.norm_pos")
            yc = mx.concatenate((st["conv"][i], y), axis=1)
            conv_new.append(yc[:, -self.pos_pad:])
            x = x + FE._depthwise(yc, p[f"b{i}.pos.w"], p[f"b{i}.pos.b"], n, self.pos_kernel, 1)
            a = FE._ln(x, p, f"b{i}.norm_attn")
            qkv = self._ql(a, f"b{i}.qkv").reshape(B, n, 3, H, hd).transpose(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            K = mx.concatenate((st["k"][i], k), axis=2)
            V = mx.concatenate((st["v"][i], v), axis=2)
            k_new.append(K[:, :, -W:])
            v_new.append(V[:, :, -W:])
            o = mx.fast.scaled_dot_product_attention(q, K, V, scale=scale, mask=mask)
            o = o.transpose(0, 2, 1, 3).reshape(B, n, H * hd)
            x = x + p[f"b{i}.gamma_attn"] * self._ql(o, f"b{i}.proj")
            f = self._ql(FE._gelu(self._ql(FE._ln(x, p, f"b{i}.norm_ffn"), f"b{i}.fc1")), f"b{i}.fc2")
            x = x + p[f"b{i}.gamma_ffn"] * f
        nv_new = mx.minimum(nv + n, W)
        new_st = {"conv": conv_new, "k": k_new, "v": v_new, "nv": nv_new}
        if stem_new is not None:
            new_st["stem"] = stem_new
        return x, new_st

    def _head(self, h, j: int):
        return self._ql(FE._ln(h, self.p, f"h{j}.norm"), f"h{j}.fc")


_FRONTEND_CLASSES = {"rmvpe_student": OQRMVPEStudentMLX, "content_student": OQContentStudentMLX}


def frontend_candidates(model) -> list[str]:
    """Quantizable linears: RMVPE ``b{i}.pw1/pw2``; Content ``b{i}.qkv/proj/fc1/fc2`` (heads/stem protected)."""
    names = [k[:-3] for k in model.p if k.endswith(".wt")] + list(getattr(model, "q", {}))
    return sorted({n for n in names if not is_protected(n)}, key=_natural)


def _natural(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def collect_frontend_imatrix(model, mels: Iterable["mx.array"], lookahead_ms: int = 20) -> dict[str, np.ndarray]:
    """Run the (FP32) model over calibration log-mels and return ``{linear: E[x_j^2]}`` for every linear."""
    model._rec = {}
    try:
        for m in mels:
            out = model.forward_from_mel(m, lookahead_ms)
            mx.eval(out, {k: v[0] for k, v in model._rec.items()})
        return {k: np.array(v[0]) / max(v[1], 1) for k, v in model._rec.items()}
    finally:
        model._rec = None


def frontend_sensitivity_fn(model, mels: list["mx.array"], lookahead_ms: int = 20):
    """Probe: output distortion of the (FP32) model with some linears replaced by ``{name: W [out, in]}``.

    Content: mean ``1 - cos`` of the 768-d features. RMVPE: relative MSE of the salience + UV logits."""
    refs = [model.forward_from_mel(m, lookahead_ms) for m in mels]
    mx.eval(refs)
    is_content = isinstance(model, FE.ContentStudentMLX)

    def dist(a, b):
        if is_content:
            num = mx.sum(a * b, axis=-1)
            den = mx.sqrt(mx.sum(a * a, axis=-1) * mx.sum(b * b, axis=-1)) + 1e-8
            return float(mx.mean(1.0 - num / den))
        e = sum(float(mx.sum(mx.square(x - y))) for x, y in zip(a, b))
        s = sum(float(mx.sum(mx.square(y))) for y in b)
        return e / max(s, 1e-30)

    def fn(overrides: Mapping[str, np.ndarray]) -> float:
        saved = {k + ".wt": model.p[k + ".wt"] for k in overrides}
        try:
            for k, w in overrides.items():
                model.p[k + ".wt"] = mx.array(np.ascontiguousarray(np.asarray(w, np.float32).T)).astype(model.dtype)
            tot = 0.0
            for m, ref in zip(mels, refs):
                tot += dist(model.forward_from_mel(m, lookahead_ms), ref)
            return tot / len(mels)
        finally:
            model.p.update(saved)
    return fn


def quantize_frontend(model_fp32, imatrix: Mapping[str, np.ndarray], method: str = "oq4e", bits: int = 4,
                      target_bits: float = 4.8, group_size: int = 64, dtype="float16", compile_model: bool = True,
                      sensitivity_fn=None, mel=None, verbose: bool = False):
    """FP32 :class:`OQRMVPEStudentMLX` / :class:`OQContentStudentMLX` -> ``(quantized model, QuantReport)``."""
    names = frontend_candidates(model_fp32)
    weights = {k: model_fp32.weight(k) for k in names}
    q, rep = quantize_layers(weights, imatrix, method, bits, target_bits, group_size, sensitivity_fn,
                             verbose=verbose)
    cls = type(model_fp32)
    dt = _mxdt(dtype)
    params = {k: v.astype(dt) for k, v in model_fp32.p.items()}
    qm = cls(params, model_fp32.cfg, dtype, compile_model, mel if mel is not None else model_fp32.mel, qlayers=q)
    return qm, rep


def model_bytes(params: Mapping[str, Any], q: Mapping[str, QTensor] | None = None) -> int:
    """Bytes of a frontend's resident weights (FP params in their dtype + packed quantized tensors)."""
    return int(sum(v.nbytes for v in params.values()) + sum(t.nbytes for t in (q or {}).values()))


# ============================================================================ MVCBaseNet (vocoder)
_MVC_Q_RE = re.compile(r"^(ctx\.\d+\.pw[12]\.weight|ups\.\d+\.weight|resblocks\.\d+\.\d+\.c[12]\.\d+\.weight)$")


def mvc_candidates(dense: Mapping[str, np.ndarray], group_size: int = 64) -> list[str]:
    """MVCBaseNet tensors eligible for quantization (ctx pointwise, ConvTranspose upsamplers, resblock convs)."""
    out = []
    for k, v in dense.items():
        if not _MVC_Q_RE.match(k) or is_protected(k):
            continue
        cols = int(np.prod(v.shape[1:]))
        if cols % group_size == 0:
            out.append(k)
    return sorted(out, key=_natural)


def mvc_flatten(name: str, w: np.ndarray) -> np.ndarray:
    """Torch layout -> ``[out, in*K]`` (ConvTranspose1d ``(C_in, C_out, K)`` is transposed to output-major)."""
    w = np.asarray(w)
    if name.startswith("ups."):
        w = w.transpose(1, 0, 2)
    return w.reshape(w.shape[0], -1)


def mvc_unflatten(name: str, w2: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    if name.startswith("ups."):
        ci, co, k = shape
        return np.asarray(w2).reshape(co, ci, k).transpose(1, 0, 2)
    return np.asarray(w2).reshape(shape)


def mvc_apply_dense(model, dense: Mapping[str, np.ndarray], emb: np.ndarray, base_layers: dict | None = None,
                    keys: Iterable[str] | None = None) -> dict:
    """Build an ``MVCBaseMLX`` param pytree from a dense (possibly dequantized) weight dict and activate it.

    ``base_layers`` + ``keys`` rebuild only the given graph layers (fast single-layer probes). Returns the layers."""
    g = model.graph
    if base_layers is None or keys is None:
        layers = {k: g.layer_params(dense, k, model.dtype) for k in g.layer_keys()}
    else:
        layers = dict(base_layers)
        for k in keys:
            layers[k] = g.layer_params(dense, k, model.dtype)
    vp = g.voice_params(dense, emb, model.dtype)
    cfg = model.cfg
    model.params = {
        "in_proj": layers["in_proj"], "cond": vp["cond"],
        "ctx": [layers[f"ctx.{i}"] for i in range(cfg.ctx_blocks)],
        "ups": [layers[f"ups.{i}"] for i in range(len(cfg.ups))],
        "src": [layers[f"src_convs.{i}"] for i in range(len(cfg.ups))],
        "films": vp["films"],
        "rb": [layers[f"resblocks.{i}"] for i in range(len(cfg.ups))],
        "post": layers["post"],
    }
    model.merge_w = np.asarray(dense["sine.merge.weight"], np.float32).reshape(-1)
    model.merge_b = np.asarray(dense["sine.merge.bias"], np.float32).reshape(())
    mx.eval(model.params)
    return layers


def mvc_collect_imatrix(model, dense: Mapping[str, np.ndarray], emb: np.ndarray,
                        inputs: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]],
                        group_size: int = 64) -> dict[str, np.ndarray]:
    """Input second moments for every MVC candidate, from an **unfused, uncompiled** FP32 ``MVCBaseMLX``.

    ``inputs`` = ``[(phone [T, 768], f0 [T], uv [T]), ...]``. The per-channel moment of a conv's (Snake-activated)
    input is repeated over its ``K`` taps to match :func:`mvc_flatten`."""
    from . import mvc_base_mlx as MB  # noqa: PLC0415

    if model.graph.fused or model.compile_model:
        raise ValueError("mvc_collect_imatrix needs MVCBaseMLX(fused_kernels=False, compile_model=False)")
    mvc_apply_dense(model, dense, emb)
    p = model.params
    names: dict[int, str] = {}
    for i, st in enumerate(p["ups"]):
        names[id(st["w"])] = f"ups.{i}.weight"
    for i, stage in enumerate(p["rb"]):
        for r, rb in enumerate(stage):
            for j in range(len(model.cfg.rb_dilations)):
                for c in ("c1", "c2"):
                    names[id(rb[f"{c}_{j}_w"])] = f"resblocks.{i}.{r}.{c}.{j}.weight"
    acc: dict[str, list] = {}

    def record(name, x):
        x32 = x.astype(mx.float32)
        s = mx.sum((x32 * x32).reshape(-1, x.shape[-1]), axis=0)
        a = acc.setdefault(name, [mx.zeros_like(s), 0])
        a[0] = a[0] + s
        a[1] += int(np.prod(x.shape[:-1]))

    orig_conv = MB._conv

    def conv_rec(x, w, b, pad, dil=1, alpha=None, pad_r=None):
        if alpha is not None:
            x = MB._snake(x, alpha)
        nm = names.get(id(w))
        if nm is not None:
            record(nm, x)
        return orig_conv(x, w, b, pad, dil, None, pad_r)

    graph = model.graph
    cfg = model.cfg

    def front_rec(pp, phone, f0, uv, dt, i0, i1):
        phone, f0, uv = phone[:, i0:i1], f0[:, i0:i1], uv[:, i0:i1]
        t_ = phone.shape[1]
        f0n = (mx.log(mx.maximum(f0, 50.0)) - 5.4) * uv
        x = mx.concatenate((phone.astype(mx.float32), f0n[..., None], uv[..., None]), axis=-1).astype(dt)
        x = orig_conv(x, pp["in_proj"]["w"], pp["in_proj"]["b"] + pp["cond"], 3)
        kc = cfg.ctx_kernel
        for bi, blk in enumerate(pp["ctx"]):
            res = x
            xp = mx.pad(x, [(0, 0), (kc // 2, kc // 2), (0, 0)])
            y = xp[:, 0:t_] * blk["dw_w"][0]
            for k in range(1, kc):
                y = y + xp[:, k:k + t_] * blk["dw_w"][k]
            y = mx.fast.layer_norm(y + blk["dw_b"], blk["ln_w"], blk["ln_b"], 1e-5)
            record(f"ctx.{bi}.pw1.weight", y)
            h = MB._gelu(mx.addmm(blk["pw1_b"], y, blk["pw1_w"]))
            record(f"ctx.{bi}.pw2.weight", h)
            y = mx.addmm(blk["pw2_b"], h, blk["pw2_w"])
            x = res + y * blk["gamma"]
        return x

    MB._conv = conv_rec
    graph._front = front_rec
    try:
        for ph, f0, uv in inputs:
            y = model.forward(np.asarray(ph, np.float32)[None], np.asarray(f0, np.float32)[None],
                              np.asarray(uv, np.float32)[None])
            mx.eval(y, {k: v[0] for k, v in acc.items()})
    finally:
        MB._conv = orig_conv
        del graph._front
    out = {}
    for k in mvc_candidates(dense, group_size):
        ic = np.array(acc[k][0]) / max(acc[k][1], 1)
        kk = int(np.prod(dense[k].shape[2:])) if dense[k].ndim == 3 else 1
        out[k] = np.repeat(ic, kk)
    return out


def quantize_mvc_dense(dense: Mapping[str, np.ndarray], imatrix: Mapping[str, np.ndarray], method: str = "oq4e",
                       bits: int = 4, target_bits: float = 4.8, group_size: int = 64,
                       sensitivity_fn=None, verbose: bool = False):
    """-> ``(dense_q (dequantized float64 dict), {name: QTensor}, QuantReport)`` for MVCBaseNet dense weights."""
    names = mvc_candidates(dense, group_size)
    weights = {k: mvc_flatten(k, dense[k]).astype(np.float32) for k in names}

    sens = None
    if sensitivity_fn is not None:
        def sens(ov):
            return sensitivity_fn({k: mvc_unflatten(k, w, dense[k].shape) for k, w in ov.items()})
    q, rep = quantize_layers(weights, imatrix, method, bits, target_bits, group_size, sens, verbose=verbose)
    dq = dict(dense)
    for k, qt in q.items():
        qt.orig_shape = tuple(dense[k].shape)
        dq[k] = mvc_unflatten(k, np.array(qt.dequantize(mx.float32)), dense[k].shape).astype(np.float64)
    return dq, q, rep


# ============================================================================ bundles
_FORMAT = "oq4e-mlx-v1"


def save_bundle(path: str | Path, kind: str, config: Mapping[str, Any], fp_tensors: Mapping[str, Any],
                qlayers: Mapping[str, QTensor], meta: Mapping[str, Any] | None = None,
                fp_dtype="float16") -> int:
    """Write a compact ``.safetensors`` (default) or ``.npz`` bundle; returns the file size in bytes.

    Quantized tensors are stored as the exact MLX ``(wq uint32, scales, biases)`` triplets."""
    _require_mlx()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fdt = _mxdt(fp_dtype)
    arrays: dict[str, Any] = {}
    for k, v in fp_tensors.items():
        a = v if isinstance(v, mx.array) else mx.array(np.asarray(v, np.float32))
        arrays[f"fp::{k}"] = a.astype(fdt) if mx.issubdtype(a.dtype, mx.floating) else a
    layers = {}
    for k, qt in qlayers.items():
        arrays[f"q::{k}::wq"], arrays[f"q::{k}::scales"], arrays[f"q::{k}::biases"] = qt.wq, qt.scales, qt.biases
        layers[k] = {"bits": qt.bits, "group_size": qt.group_size, "shape2d": list(qt.shape2d),
                     "orig_shape": list(qt.orig_shape), "method": qt.method}
    md = {"format": _FORMAT, "kind": kind, "config": json.dumps(_jsonable(config)), "layers": json.dumps(layers),
          "meta": json.dumps(_jsonable(meta or {}))}
    if path.suffix == ".npz":
        np_arrays = {k: np.array(v) for k, v in arrays.items()}
        np_arrays["__meta__"] = np.frombuffer(json.dumps(md).encode(), np.uint8)
        with open(path, "wb") as fh:
            np.savez(fh, **np_arrays)
    else:
        mx.save_safetensors(str(path), arrays, metadata=md)
    return path.stat().st_size


def _jsonable(o):
    if isinstance(o, Mapping):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


def load_bundle(path: str | Path):
    """-> ``(kind, config, {name: fp mx.array}, {name: QTensor}, meta)``."""
    _require_mlx()
    path = Path(path)
    if path.suffix == ".npz":
        z = np.load(path)
        md = json.loads(bytes(z["__meta__"]).decode())
        arrays = {k: mx.array(z[k]) for k in z.files if k != "__meta__"}
    else:
        arrays, md = mx.load(str(path), return_metadata=True)
    if md.get("format") != _FORMAT:
        raise ValueError(f"not an {_FORMAT} bundle: {path}")
    layers = json.loads(md["layers"])
    fp = {k[4:]: v for k, v in arrays.items() if k.startswith("fp::")}
    q = {}
    for k, L in layers.items():
        q[k] = QTensor(arrays[f"q::{k}::wq"], arrays[f"q::{k}::scales"], arrays[f"q::{k}::biases"], int(L["bits"]),
                       int(L["group_size"]), tuple(L["shape2d"]), tuple(L["orig_shape"]), L.get("method", "oqe"))
    return md["kind"], json.loads(md["config"]), fp, q, json.loads(md.get("meta", "{}"))


def save_mvc_bundle(path, dense_q: Mapping[str, np.ndarray], qlayers: Mapping[str, QTensor], emb: np.ndarray,
                    meta: Mapping[str, Any] | None = None) -> int:
    """Voice-merged MVCBaseNet bundle: FP16 protected tensors + packed quantized convs + the voice embedding.

    The 4307-row speaker table is replaced by the single adapted embedding (the voice is already merged)."""
    fp = {k: v for k, v in dense_q.items() if k not in qlayers and k != "spk_emb.weight"}
    fp["spk_emb.weight"] = np.asarray(emb, np.float32).reshape(1, -1)
    return save_bundle(path, "mvc_base", {"voice_merged": True}, fp, qlayers, meta)


def load_mvc_bundle(path, dtype="float32", compile_model: bool = True, fused_kernels: bool = True, **kw):
    """-> a ready ``MVCBaseMLX`` (quantized convs dequantized once at load) with the bundle's voice active."""
    from . import mvc_base_mlx as MB  # noqa: PLC0415

    kind, _, fp, q, _ = load_bundle(path)
    if kind != "mvc_base":
        raise ValueError(f"{path} is a {kind!r} bundle, not mvc_base")
    dense = {k: np.array(v.astype(mx.float32)).astype(np.float64) for k, v in fp.items()}
    for k, qt in q.items():
        dense[k] = mvc_unflatten(k, np.array(qt.dequantize(mx.float32)), qt.orig_shape).astype(np.float64)
    raw = {k: v.astype(np.float32) for k, v in dense.items()}
    model = MB.MVCBaseMLX(raw, None, dtype=dtype, compile_model=compile_model, fused_kernels=fused_kernels, **kw)
    mvc_apply_dense(model, dense, dense["spk_emb.weight"][0])
    model.voice_name, model.voice_report = str(path), {"kind": "oq4e_bundle", "quantized": len(q)}
    return model


def load_frontend_bundle(path: str | Path, dtype="float16", compile_model: bool = True, mel=None):
    kind, cfg, fp, q, _ = load_bundle(path)
    cls = _FRONTEND_CLASSES[kind]
    cfg["lookaheads_ms"] = tuple(cfg["lookaheads_ms"])
    dt = _mxdt(dtype)
    params = {k: v.astype(dt) for k, v in fp.items()}
    mx.eval(params)
    return cls(params, cfg, dtype, compile_model, mel, qlayers=q)


def save_frontend_bundle(path, model, report: QuantReport | None = None) -> int:
    return save_bundle(path, model.kind, model.cfg, model.p, model.q,
                       {"report": report.to_json() if report else None})


# ============================================================================ calibration audio
def synthetic_speechlike(n: int, seed: int = 0, f0_lo: float = 90.0, f0_hi: float = 380.0, sr: int = 16000) -> np.ndarray:
    """Harmonic glottal-like source with a gliding F0 (male..female range), crude formants and unvoiced bursts."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / sr
    f0 = np.exp(np.log(f0_lo) + (np.log(f0_hi) - np.log(f0_lo)) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.23 * t + seed)))
    f0 = f0 * (1.0 + 0.02 * np.sin(2 * np.pi * 5.5 * t))
    ph = 2 * np.pi * np.cumsum(f0) / sr
    nh = 40
    x = np.zeros(n)
    formants = (500 + 300 * np.sin(2 * np.pi * 0.9 * t), 1500 + 500 * np.sin(2 * np.pi * 0.6 * t + 1.0), 2600.0)
    for h in range(1, nh + 1):
        fh = h * f0
        amp = sum(np.exp(-0.5 * ((fh - F) / 120.0) ** 2) for F in formants) + 0.05 / h
        x += amp * np.sin(h * ph) * (fh < sr / 2 - 200)
    voiced = (np.sin(2 * np.pi * 1.7 * t + seed) > -0.4).astype(np.float64)
    noise = rng.standard_normal(n)
    x = x / max(np.abs(x).max(), 1e-6) * voiced + 0.15 * noise * (1 - voiced) + 0.003 * noise
    env = 0.4 + 0.6 * np.sin(2 * np.pi * 3.0 * t) ** 2
    x = x * env
    return (0.5 * x / max(np.abs(x).max(), 1e-6)).astype(np.float32)


def load_calibration_audio(paths: Iterable[str | Path], sr: int = 16000, max_seconds: float | None = None,
                           n_synthetic: int = 0, synthetic_seconds: float = 4.0) -> list[np.ndarray]:
    """Read mono 16 kHz speech (resampled with torchaudio if needed) + optional synthetic speech-like clips."""
    import soundfile as sf  # noqa: PLC0415

    out = []
    for p in paths:
        x, fs = sf.read(str(p), dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        if fs != sr:
            import torch  # noqa: PLC0415
            import torchaudio.functional as AF  # noqa: PLC0415
            x = AF.resample(torch.from_numpy(x), fs, sr).numpy()
        if max_seconds:
            x = x[: int(max_seconds * sr)]
        out.append(np.ascontiguousarray(x, np.float32))
    for i in range(n_synthetic):
        out.append(synthetic_speechlike(int(synthetic_seconds * sr), seed=100 + i))
    return out
