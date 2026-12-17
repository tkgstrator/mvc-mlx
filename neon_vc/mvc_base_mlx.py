"""Apple Silicon MLX GPU runtime for MVC Base v1.0 (``MVCBaseNet`` + Voice LoRA / Ctx adaptation).

Exact port of ``scripts/train_mvc_base.py::MVCBaseNet`` (``CleanSineGen24k`` source, weight-normed
``in_proj``, 4x ``ConvNeXt1dBlock`` context, 4 Snake / ConvTranspose1d / src-conv / SpeakerFiLM /
3x ``SnakeResBlockWN`` stages, Snake + ``post``) driven by an adapted speaker embedding as in
``MVCBaseNet forward_with_emb``.

Design notes

* **Weights.** Full training checkpoints (``ck["ema"]`` preferred, else ``ck["gen"]``) and weights-only
  checkpoints (``ck["gen"]``) are accepted; ``_orig_mod.`` / ``module.`` prefixes are stripped.
  PyTorch ``weight_norm`` (``parametrizations.weight.original0/1`` or legacy ``weight_g/weight_v``)
  is materialised into dense weights (``v * g / ||v||`` over all but dim 0) *before* any adapter math.
* **Voice packs** (``{"lora_state", "target_emb", ...}``, e.g. ``rv54k_lora32`` / ``rv54k_ctx``):
  - ``*.down.weight`` / ``*.up.weight`` pairs are merged into the dense base weight
    (``W += alpha/rank * up @ down`` with the exact Conv1d ``(C_out, C_in, K)`` /
    ConvTranspose1d ``(C_in, C_out, K)`` kernel layouts; ``alpha == rank`` like every trainer in
    this repo unless the pack carries ``alpha`` / ``lora_alpha`` or ``lora_scale=`` is given);
  - every other tensor is a direct trained replacement (``ctx.*``, ``films.*``, ``cond_pre.*``,
    ``post.*``, ...), applied to the raw tensor (so a replaced ``weight_norm`` ``g``/``v`` is
    re-materialised) or to the dense weight (``X.weight`` of a weight-normed layer);
  - accounting is strict: unknown, unapplied or shape-mismatched tensors raise ``ValueError``.
  ``cond_pre(target_emb)`` and every stage's FiLM ``(1 + gamma, beta)`` are precomputed per voice, so
  the hot path carries no adapter, no embedding lookup and no FiLM linear at all.
* **Layout / kernels.** Channel-last ``(B, T, C)`` throughout. ``ConvTranspose1d`` (``k % u == 0``)
  is lowered to an exact polyphase conv with ``u * C_out`` output channels + reshape (no zero
  stuffing); the strided 1-channel source convs are one ``as_strided`` window GEMM. The default
  ``fused_kernels=True`` graph (batch 1) runs every conv as one custom Metal gather kernel (crop +
  previous-stage branch mean + bias + Snake + zero pad + im2col, all in one launch) followed by one
  GEMM - tap-major split-K for ``C_in >= 128`` - and runs the three ``SnakeResBlockWN`` branches of a
  stage as one batched GEMM per layer (kernels zero-padded to 11 taps, ``c2`` biases folded into the
  carried residual). ``fused_kernels=False`` is a pure-MLX graph of the same math (any batch).
  Streaming windows are cropped to the exact dependency cone of the emitted samples
  (``rf_crop=True``; bit-for-bit the same math as running the whole window). The graph takes the
  parameters as a pytree argument and is ``mx.compile``-d per (history, fresh, lookahead) shape, so
  :meth:`MVCBaseMLX.switch_voice` never retraces; :meth:`MVCBaseMLX.warmup` pre-builds every
  history length of a stream. ``float32``, ``float16`` and ``bfloat16`` compute are supported.
* **Excitation.** ``CleanSineGen24k`` runs on the CPU in numpy (float64 phase, ~0.1 ms per 10 ms
  chunk; Metal has no float64) and reproduces PyTorch bit-for-bit in its inputs:
  ``F.interpolate(linear, align_corners=False)`` uses PyTorch's own float32 source index +
  fused-multiply-add weights (exact for the first ``2**21`` samples = 87 s of a stream; the exact
  rational weights after that, where PyTorch's float32 index itself degrades), nearest UV,
  float64 cumulative phase, ``(11040 - h f0) / 1500`` Nyquist taper, ``0.1 / h**1.2`` amplitudes and
  ``std = 0.002 / 0.015`` noise, ``Linear(8, 1)`` + ``tanh``.
* **Streaming** (:meth:`MVCBaseMLX.step`, overlap-save "Approach A", zero retrain). Each call takes
  ``F`` fresh frames followed by ``L = lookahead_frames`` provisional frames (re-sent - possibly
  revised - as the head of the next call) and emits exactly ``240 * F`` samples. The network runs on
  ``[past history | fresh | lookahead]``; the history keeps the committed frames *and* their
  committed excitation. Excitation is generated once on the absolute sample timeline from the
  committed phase (kept wrapped in ``[0, 1)`` as float64, so streams never drift) and only the
  emitted samples advance it; per-frame noise is drawn once in timeline order and cached for the
  lookahead, so a recomputed lookahead sees identical noise. With ``L >= 1`` the first
  ``crossfade_ms`` of each chunk are cross-faded (raised cosine) with the previous window's
  lookahead prediction of the same samples (``L = 0`` has no crossfade and no future context:
  phase-continuous excitation, but audible boundary steps - use ``L >= 1``). Until ``past_ms`` of
  history exist the window starts at the stream start (exactly like the offline zero padding). The
  network's one-sided receptive field is ~259 ms (150 ms frame-rate context + ~109 ms in the
  upsampling stages): ``past_ms=300`` and ``lookahead_frames=26`` reproduce the offline :meth:`MVCBaseMLX.forward`.

``mlx`` is optional: importing this module never fails without it.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:  # optional dependency (Apple Silicon)
    import mlx.core as mx
except Exception:  # noqa: BLE001 - any import failure means "backend unavailable"
    mx = None  # type: ignore[assignment]

__all__ = [
    "HOP", "SR", "MVCBaseMLX", "MVCBaseConfig", "VoiceWeights", "excitation_np",
    "is_mlx_available", "load_base_state", "load_voice_pack", "materialize_state",
    "upsample_f0_uv",
]

SR = 24000
HOP = 240
NH = 8
TORCH_INDEX_LIMIT = 1 << 21          # samples for which PyTorch's float32 source index is reproduced
_SCALE32 = np.float64(np.float32(1.0 / HOP))
_PI2_32 = np.float32(2.0 * math.pi)

Params = dict[str, Any]


def is_mlx_available() -> bool:
    return mx is not None


def _require_mlx() -> None:
    if mx is None:
        raise ImportError("mlx is not installed; `pip install mlx` (Apple Silicon)")


_DTYPES = {"float32": "float32", "fp32": "float32", "float16": "float16", "fp16": "float16",
           "half": "float16", "bfloat16": "bfloat16", "bf16": "bfloat16"}


def _mx_dtype(name: str):
    _require_mlx()
    try:
        return getattr(mx, _DTYPES[str(name).lower()])
    except KeyError:
        raise ValueError(f"unsupported dtype {name!r}; use float32 / float16 / bfloat16") from None


# ============================================================================ checkpoints


@dataclass(frozen=True)
class MVCBaseConfig:
    h: int = 512
    in_dim: int = 768
    spk_dim: int = 256
    ups: tuple[int, ...] = (8, 5, 3, 2)
    kernels: tuple[int, ...] = (16, 15, 9, 4)
    rb_kernels: tuple[int, ...] = (3, 7, 11)
    rb_dilations: tuple[int, ...] = (1, 3, 5)
    ctx_blocks: int = 4
    ctx_kernel: int = 7

    def stage_channels(self) -> list[int]:
        return [self.h >> (i + 1) for i in range(len(self.ups))]

    def stage_prods(self) -> list[int]:
        prods, prod = [], HOP
        for u in self.ups:
            prod //= u
            prods.append(prod)
        return prods


def _to_numpy(t) -> np.ndarray:
    if isinstance(t, np.ndarray):
        return t
    if hasattr(t, "detach"):  # torch.Tensor without importing torch eagerly
        return t.detach().to("cpu").float().numpy() if t.is_floating_point() else t.detach().cpu().numpy()
    return np.asarray(t)


def _strip(key: str) -> str:
    for pre in ("_orig_mod.", "module."):
        while key.startswith(pre):
            key = key[len(pre):]
    return key.replace("._orig_mod.", ".")


def _torch_load(path: str | Path) -> Any:
    import torch  # deferred: only needed to read PyTorch checkpoints

    return torch.load(str(path), map_location="cpu", weights_only=True)


def load_base_state(base_ckpt: str | Path | Mapping) -> tuple[dict[str, np.ndarray], Any]:
    """``ck["ema"]`` > ``ck["gen"]`` > raw state dict -> ``({key: float32 array}, ids)``."""
    ck = _torch_load(base_ckpt) if isinstance(base_ckpt, (str, Path)) else base_ckpt
    if not isinstance(ck, Mapping):
        raise ValueError("base checkpoint must be a mapping")
    ids = ck.get("ids")
    if isinstance(ck.get("ema"), Mapping):
        sd = ck["ema"]
    elif isinstance(ck.get("gen"), Mapping):
        sd = ck["gen"]
    else:
        sd = ck
    state = {}
    for k, v in sd.items():
        if not hasattr(v, "shape"):
            continue
        state[_strip(k)] = np.asarray(_to_numpy(v), dtype=np.float32)
    if not state:
        raise ValueError("no tensors found in base checkpoint")
    return state, ids


def _wn_layers(raw: Mapping[str, np.ndarray]) -> dict[str, tuple[str, str]]:
    """layer -> (g key, v key) for every weight-normed layer (new or legacy parametrisation)."""
    out = {}
    for k in raw:
        if k.endswith(".parametrizations.weight.original0"):
            layer = k[: -len(".parametrizations.weight.original0")]
            out[layer] = (k, f"{layer}.parametrizations.weight.original1")
        elif k.endswith(".weight_g"):
            layer = k[: -len(".weight_g")]
            out[layer] = (k, f"{layer}.weight_v")
    return out


def _weight_norm(g: np.ndarray, v: np.ndarray) -> np.ndarray:
    v64 = v.astype(np.float64)
    norm = np.sqrt(np.sum(v64 * v64, axis=tuple(range(1, v.ndim)), keepdims=True))
    return v64 * (g.astype(np.float64).reshape(norm.shape) / norm)


def materialize_state(raw: Mapping[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Dense float64 ``{layer.weight, ...}`` + ``{dense key: source key}`` (for accounting)."""
    wn = _wn_layers(raw)
    used = set()
    dense: dict[str, np.ndarray] = {}
    for layer, (gk, vk) in wn.items():
        if vk not in raw:
            raise ValueError(f"weight_norm layer {layer!r} has {gk} but no {vk}")
        dense[f"{layer}.weight"] = _weight_norm(raw[gk], raw[vk])
        used.update((gk, vk))
    for k, v in raw.items():
        if k in used:
            continue
        if k in dense:
            raise ValueError(f"{k} is both dense and weight-normed")
        dense[k] = v.astype(np.float64)
    return dense, {k: k for k in dense}


@dataclass
class VoiceWeights:
    """A voice: speaker embedding + direct replacements + LoRA deltas (all numpy)."""

    name: str
    emb: np.ndarray                                  # (spk_dim,)
    raw_replace: dict[str, np.ndarray]               # raw (pre weight-norm) key -> tensor
    dense_replace: dict[str, np.ndarray]             # dense key -> tensor
    lora: dict[str, tuple[np.ndarray, np.ndarray]]   # layer -> (down, up)
    lora_scale: dict[str, float]
    n_tensors: int


def _pack_alpha(pack: Mapping, layer: str, rank: int, lora_scale: float | Mapping | None) -> float:
    if lora_scale is not None:
        if isinstance(lora_scale, Mapping):
            return float(lora_scale.get(layer, lora_scale.get("*", 1.0)))
        return float(lora_scale)
    alpha = pack.get("alpha", pack.get("lora_alpha"))
    if isinstance(alpha, Mapping):
        alpha = alpha.get(layer)
    return 1.0 if alpha is None else float(alpha) / rank


def load_voice_pack(pack: str | Path | Mapping, base_raw: Mapping[str, np.ndarray], *,
                    lora_scale: float | Mapping | None = None, name: str | None = None) -> VoiceWeights:
    """Parse + strictly validate a Voice LoRA / Ctx-LoRA pack against the base raw state."""
    if isinstance(pack, (str, Path)):
        name = name or str(pack)
        pack = _torch_load(pack)
    if not isinstance(pack, Mapping):
        raise ValueError("voice pack must be a mapping")
    known_meta = {"tag", "step", "pol", "knn", "mb", "rank", "alpha", "lora_alpha", "base_step",
                  "arm", "recipe", "config", "lora_state", "target_emb", "ids", "speaker"}
    for k, v in pack.items():
        if k not in known_meta and hasattr(v, "shape"):
            raise ValueError(f"voice pack: unknown top-level tensor {k!r}")
    if "lora_state" not in pack or "target_emb" not in pack:
        raise ValueError("voice pack needs 'lora_state' and 'target_emb'")
    emb = np.asarray(_to_numpy(pack["target_emb"]), dtype=np.float64).reshape(-1)
    spk_dim = base_raw["cond_pre.weight"].shape[1]
    if emb.shape != (spk_dim,):
        raise ValueError(f"target_emb has shape {emb.shape}, expected ({spk_dim},)")

    wn = _wn_layers(base_raw)
    dense_layers = {k[: -len(".weight")] for k in base_raw if k.endswith(".weight")} | set(wn)
    raw_rep, dense_rep, downs, ups = {}, {}, {}, {}
    state = pack["lora_state"]
    for k0, v in state.items():
        k = _strip(k0).replace(".base.", ".")
        arr = np.asarray(_to_numpy(v), dtype=np.float32)
        if k.endswith(".down.weight") or k.endswith(".up.weight"):
            layer, kind = k.rsplit(".", 2)[0], k.rsplit(".", 2)[1]
            if layer not in dense_layers:
                raise ValueError(f"voice pack: LoRA tensor {k0!r} targets unknown layer {layer!r}")
            (downs if kind == "down" else ups)[layer] = arr
            continue
        if k in base_raw:
            if base_raw[k].shape != arr.shape:
                raise ValueError(f"voice pack: {k0!r} shape {arr.shape} != base {base_raw[k].shape}")
            raw_rep[k] = arr
            continue
        if k.endswith(".weight") and k[: -len(".weight")] in wn:
            g, vv = wn[k[: -len(".weight")]]
            if base_raw[vv].shape != arr.shape:
                raise ValueError(f"voice pack: {k0!r} shape {arr.shape} != base {base_raw[vv].shape}")
            dense_rep[k] = arr
            continue
        raise ValueError(f"voice pack: tensor {k0!r} does not match any base parameter")
    if set(downs) != set(ups):
        raise ValueError(f"voice pack: unpaired LoRA tensors {sorted(set(downs) ^ set(ups))}")
    lora, scales = {}, {}
    for layer in sorted(downs):
        d, u = downs[layer], ups[layer]
        rank = d.shape[0]
        lora[layer] = (d, u)
        scales[layer] = _pack_alpha(pack, layer, rank, lora_scale)
    return VoiceWeights(name=name or str(pack.get("tag", "voice")), emb=emb, raw_replace=raw_rep,
                        dense_replace=dense_rep, lora=lora, lora_scale=scales, n_tensors=len(state))


def _lora_delta(layer: str, base_w: np.ndarray, down: np.ndarray, up: np.ndarray, scale: float,
                transposed: bool) -> np.ndarray:
    d, u = down.astype(np.float64), up.astype(np.float64)
    if base_w.ndim == 2:                                          # Linear (out, in)
        if d.ndim != 2 or u.ndim != 2 or u.shape[1] != d.shape[0]:
            raise ValueError(f"LoRA {layer}: bad Linear shapes {d.shape} {u.shape}")
        delta = u @ d
    elif transposed:                                              # ConvTranspose1d (in, out, k)
        if d.ndim != 3 or d.shape[2] != 1 or u.ndim != 3 or u.shape[0] != d.shape[0]:
            raise ValueError(f"LoRA {layer}: bad ConvTranspose1d shapes {d.shape} {u.shape}")
        delta = np.einsum("ri,rok->iok", d[:, :, 0], u)
    else:                                                         # Conv1d (out, in, k)
        if d.ndim != 3 or u.ndim != 3 or u.shape[2] != 1 or u.shape[1] != d.shape[0]:
            raise ValueError(f"LoRA {layer}: bad Conv1d shapes {d.shape} {u.shape}")
        delta = np.einsum("or,rik->oik", u[:, :, 0], d)
    if delta.shape != base_w.shape:
        raise ValueError(f"LoRA {layer}: delta {delta.shape} != base weight {base_w.shape}")
    return delta * scale


def apply_voice(base_raw: Mapping[str, np.ndarray], voice: VoiceWeights | None
                ) -> tuple[dict[str, np.ndarray], set[str]]:
    """Dense merged float64 weights + the set of dense keys a voice touched."""
    raw = dict(base_raw)
    touched: set[str] = set()
    wn = _wn_layers(base_raw)
    raw_to_dense = {}
    for layer, (gk, vk) in wn.items():
        raw_to_dense[gk] = raw_to_dense[vk] = f"{layer}.weight"
    if voice is not None:
        for k, v in voice.raw_replace.items():
            raw[k] = v
            touched.add(raw_to_dense.get(k, k))
    dense, _ = materialize_state(raw)
    if voice is None:
        return dense, touched
    for k, v in voice.dense_replace.items():
        dense[k] = v.astype(np.float64)
        touched.add(k)
    for layer, (d, u) in voice.lora.items():
        wk = f"{layer}.weight"
        if wk not in dense:
            raise ValueError(f"LoRA layer {layer!r} has no base weight")
        dense[wk] = dense[wk] + _lora_delta(layer, dense[wk], d, u, voice.lora_scale[layer],
                                            transposed=layer.startswith("ups."))
        touched.add(wk)
    return dense, touched


def infer_config(raw: Mapping[str, np.ndarray]) -> MVCBaseConfig:
    h, spk_dim = raw["cond_pre.weight"].shape
    v = raw.get("in_proj.parametrizations.weight.original1", raw.get("in_proj.weight_v", raw.get("in_proj.weight")))
    in_dim = v.shape[1] - 2
    n_ctx = len({k.split(".")[1] for k in raw if k.startswith("ctx.")})
    n_st = len({k.split(".")[1] for k in raw if k.startswith("ups.")})
    kernels = []
    for i in range(n_st):
        w = raw.get(f"ups.{i}.parametrizations.weight.original1",
                    raw.get(f"ups.{i}.weight_v", raw.get(f"ups.{i}.weight")))
        kernels.append(int(w.shape[2]))
    cfg = MVCBaseConfig(h=int(h), in_dim=int(in_dim), spk_dim=int(spk_dim), ctx_blocks=n_ctx)
    if tuple(kernels) != cfg.kernels:
        raise ValueError(f"unsupported upsampler kernels {kernels}; expected {cfg.kernels}")
    return cfg


def expected_dense_keys(cfg: MVCBaseConfig) -> set[str]:
    keys = {"spk_emb.weight", "cond_pre.weight", "cond_pre.bias", "sine.merge.weight", "sine.merge.bias",
            "in_proj.weight", "in_proj.bias", "post_act.log_alpha", "post.weight", "post.bias"}
    for i in range(cfg.ctx_blocks):
        keys |= {f"ctx.{i}.{n}" for n in ("gamma", "dw.weight", "dw.bias", "norm.weight", "norm.bias",
                                           "pw1.weight", "pw1.bias", "pw2.weight", "pw2.bias")}
    for i in range(len(cfg.ups)):
        keys |= {f"up_acts.{i}.log_alpha", f"ups.{i}.weight", f"ups.{i}.bias", f"src_convs.{i}.weight",
                 f"src_convs.{i}.bias", f"films.{i}.weight", f"films.{i}.bias"}
        for r in range(len(cfg.rb_kernels)):
            for j in range(len(cfg.rb_dilations)):
                for c in ("a1", "a2"):
                    keys.add(f"resblocks.{i}.{r}.{c}.{j}.log_alpha")
                for c in ("c1", "c2"):
                    keys |= {f"resblocks.{i}.{r}.{c}.{j}.weight", f"resblocks.{i}.{r}.{c}.{j}.bias"}
    return keys


# ============================================================================ excitation (CPU)


def _interp_weights(n: np.ndarray):
    """PyTorch ``upsample_linear1d(align_corners=False, scale=240)`` source index per absolute sample.

    Returns ``(lo, lam)`` with ``lo`` the absolute lower frame (>= 0) and float32 ``lam``.
    """
    n = np.asarray(n, dtype=np.int64)
    src = (_SCALE32 * (n.astype(np.float64) + 0.5) - 0.5).astype(np.float32)
    big = n >= TORCH_INDEX_LIMIT
    if big.any():  # exact rational weights (PyTorch's float32 index loses precision here)
        j = n[big] % HOP
        t = n[big] // HOP
        lo_b = np.where(j < HOP // 2, t - 1, t)
        lam_b = np.where(j < HOP // 2, (j + 0.5) / HOP + 0.5, (j + 0.5) / HOP - 0.5).astype(np.float32)
    src = np.maximum(src, np.float32(0.0))
    lo = src.astype(np.int64)
    lam = src - lo.astype(np.float32)
    if big.any():
        lo[big], lam[big] = lo_b, lam_b
    return lo, lam


def upsample_f0_uv(f0: np.ndarray, uv: np.ndarray, n0: int, n_samples: int, frame0: int,
                   f0_prev: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Upsample a frame span to samples ``[n0, n0 + n_samples)`` of the absolute timeline.

    ``f0`` / ``uv`` hold frames ``frame0 .. frame0 + len - 1``; ``f0_prev`` is frame ``frame0 - 1``
    (``None`` = timeline start or unavailable -> replicate, as PyTorch clamps at the edges). The
    last frame is replicated to the right, like PyTorch's right edge.
    """
    f0 = np.asarray(f0, dtype=np.float32)
    n = np.arange(n0, n0 + n_samples, dtype=np.int64)
    lo, lam = _interp_weights(n)
    last = frame0 + f0.shape[0] - 1
    ext = np.concatenate(([f0[0] if f0_prev is None else np.float32(f0_prev)], f0)).astype(np.float32)
    lo_i = np.clip(lo - frame0 + 1, 0, ext.shape[0] - 1)
    hi_i = np.clip(np.minimum(lo + 1, last) - frame0 + 1, 0, ext.shape[0] - 1)
    x0, x1 = ext[lo_i], ext[hi_i]
    w0 = np.float32(1.0) - lam
    # PyTorch's CPU kernel computes fma(w0, x0, w1 * x1) (bit-exact with this double rounding).
    f_up = (w0.astype(np.float64) * x0 + (lam * x1).astype(np.float64)).astype(np.float32)
    t = n // HOP - frame0
    if (t < 0).any() or (t >= uv.shape[0]).any():
        raise ValueError("uv span does not cover the requested samples")
    return f_up, np.asarray(uv, dtype=np.float32)[t]


_H = np.arange(1, NH + 1, dtype=np.float32)
_H_AMP = (np.float32(0.1) / (_H ** np.float32(1.2))).astype(np.float32)


def excitation_np(f_up: np.ndarray, uv_up: np.ndarray, phase0: float, noise: np.ndarray,
                  merge_w: np.ndarray, merge_b: np.ndarray) -> tuple[np.ndarray, float]:
    """``CleanSineGen24k`` on a sample span (eval mode). Returns ``(exc float32 (N,), end phase)``.

    ``phase0`` is the cumulative phase (cycles) *before* the first sample; the returned end phase is
    the cumulative phase at the last sample (callers wrap it).
    """
    rad = np.cumsum(np.concatenate(([phase0], f_up.astype(np.float64) / SR)))[1:]
    frac = np.remainder(rad[:, None] * _H.astype(np.float64), 1.0).astype(np.float32)
    freqs = f_up[:, None] * _H
    mask = np.clip((np.float32(SR * 0.46) - freqs) / np.float32(1500.0), np.float32(0.0), np.float32(1.0))
    sines = np.sin(_PI2_32 * frac)
    sines = sines * _H_AMP * mask * uv_up[:, None]
    noise_std = uv_up * np.float32(0.002) + (np.float32(1.0) - uv_up) * np.float32(0.015)
    sines = sines + noise.astype(np.float32) * noise_std[:, None]
    exc = np.tanh(sines @ merge_w.reshape(-1).astype(np.float32) + merge_b.reshape(()).astype(np.float32))
    return exc.astype(np.float32), float(rad[-1]) if rad.size else float(phase0)


# ============================================================================ MLX graph


def _poly_convt(w: np.ndarray, u: int, pad: int):
    """Exact polyphase lowering of ``ConvTranspose1d(stride=u, padding=pad)`` with ``k % u == 0``.

    torch weight ``(C_in, C_out, K)`` -> MLX conv weight ``(u*C_out, K', C_in)`` + ``(pad_l, pad_r)``
    such that ``conv1d(pad(x)).reshape(T*u, C_out)`` equals the transposed conv.
    """
    ci, co, k = w.shape
    m = k // u
    a = [(r + pad) // u for r in range(u)]
    b = [(r + pad) % u for r in range(u)]
    o_min, o_max = min(a) - (m - 1), max(a)
    kk_n = o_max - o_min + 1
    wp = np.zeros((u, co, kk_n, ci), dtype=np.float64)
    for r in range(u):
        for i in range(m):
            kk = a[r] - i - o_min
            wp[r, :, kk, :] = w[:, :, b[r] + i * u].T
    return wp.reshape(u * co, kk_n, ci), (-o_min, o_max)


_TAPS_SRC = """
    uint col = thread_position_in_grid.x;
    uint t = thread_position_in_grid.y;
    uint b = thread_position_in_grid.z;
    int C = x_shape[2];
    int TIN = x_shape[1];
    if ((int)col >= KMAX * C || (int)t >= TO) return;
    int slot = col / C;
    int c = col - slot * C;
    int K = (b == 0) ? K0 : ((b == 1) ? K1 : K2);
    int P = (b == 0) ? P0 : ((b == 1) ? P1 : P2);
    int i = slot - (KMAX - K) / 2;
    float v = 0.0f;
    if (i >= 0 && i < K) {
        int s = S + (int)t - P + i * D;
        if (s >= VLO && s < VHI) {
            if (MEAN) {
                size_t o = (size_t)s * C + c;
                size_t bs = (size_t)TIN * C;
                v = ((float)x[o] + (float)x[o + bs] + (float)x[o + 2 * bs]) / 3.0f;
            } else {
                v = (float)x[((size_t)(XB > 1 ? b : 0) * TIN + s) * C + c];
            }
            if (SUBBETA) v -= (float)beta[b * C + c];
            if (SNAKE) {
                float a = (float)alpha[b * C + c];
                float sn = metal::precise::sin(a * v);
                v = v + sn * sn / a;
            }
        }
    }
    if (SPLIT) {
        out[(((size_t)b * KMAX + slot) * TO + t) * C + c] = (OT)v;
    } else {
        out[((size_t)b * TO + t) * (KMAX * C) + col] = (OT)v;
    }
"""
_TAPS = None


def _taps_kernel():
    global _TAPS
    if _TAPS is None:
        _TAPS = mx.fast.metal_kernel(name="mvc_snake_taps", input_names=["x", "alpha", "beta"],
                                     output_names=["out"], source=_TAPS_SRC)
    return _TAPS


def _taps(x, ks, pads, dil: int, *, alpha=None, beta=None, start: int = 0, valid=None, t_out: int | None = None,
          mean: bool = False, split: bool = False):
    """Fused Metal ``im2col`` with optional branch-mean, bias subtraction and Snake (one launch).

    ``x`` ``(XB, T, C)``. Output ``(NB, t_out, KMAX*C)`` with ``NB = len(ks)`` branches: branch ``b``
    places its ``ks[b]`` taps (dilation ``dil``, left pad ``pads[b]``) centred in ``KMAX`` slots (zero
    elsewhere, matching zero-padded weights). Output row ``t`` reads input rows
    ``start + t - pad + i*dil``; rows outside ``valid = (lo, hi)`` read as exact zeros (crop + zero pad,
    applied *before* Snake since ``snake(0) == 0``). ``mean`` averages 3 input branches on the fly.
    ``split`` emits the tap-major split-K layout ``(NB*KMAX, t_out, C)`` instead.
    """
    xb, tin, c = x.shape
    nb, kmax = len(ks), max(ks)
    lo, hi = (0, tin) if valid is None else valid
    t_out = tin if t_out is None else t_out
    ks3 = list(ks) + [ks[-1]] * (3 - nb)
    ps3 = list(pads) + [pads[-1]] * (3 - nb)
    one = mx.zeros((1,), x.dtype)
    tmpl = [("OT", x.dtype), ("KMAX", kmax), ("K0", ks3[0]), ("K1", ks3[1]), ("K2", ks3[2]),
            ("P0", ps3[0]), ("P1", ps3[1]), ("P2", ps3[2]), ("D", dil), ("S", start), ("VLO", lo), ("VHI", hi),
            ("TO", t_out), ("XB", xb), ("MEAN", int(mean)), ("SNAKE", int(alpha is not None)),
            ("SUBBETA", int(beta is not None)), ("SPLIT", int(split))]
    return _taps_kernel()(
        inputs=[x, one if alpha is None else alpha, one if beta is None else beta], template=tmpl,
        grid=(kmax * c, t_out, nb), threadgroup=(min(256, kmax * c), 1, 1),
        output_shapes=[(nb * kmax, t_out, c) if split else (nb, t_out, kmax * c)], output_dtypes=[x.dtype])[0]


def _tconv(x, w, add, ks, pads, dil: int, split_min_ch: int, **kw):
    """Fused conv: ``add + conv(gather(x))`` with tap-major weights ``w`` ``(NB, KMAX, C_in, C_out)``.

    Wide inputs (``C_in >= split_min_ch``) use split-K (one GEMM batch entry per tap, then a sum over
    taps): the streaming windows are only ~30-400 rows, so a plain ``K*C_in``-deep GEMM leaves most of
    the GPU idle on its serial K loop. The weight memory is identical for both layouts.
    """
    nb, km, ci, co = w.shape
    if ci >= split_min_ch:
        t = _taps(x, ks, pads, dil, split=True, **kw)                       # (NB*KMAX, T, C_in)
        y = (t @ w.reshape(nb * km, ci, co)).reshape(nb, km, t.shape[1], co).sum(axis=1)
        return y + add
    t = _taps(x, ks, pads, dil, **kw)                                       # (NB, T, KMAX*C_in)
    return mx.addmm(add, t, w.reshape(nb, km * ci, co))


def _conv(x, w, b, pad: int, dil: int = 1, alpha=None, pad_r: int | None = None):
    """Pure-MLX channel-last ``conv1d(zero_pad(snake(x)))`` (``alpha=None``: no Snake).

    ``w`` is either MLX ``(C_out, K, C_in)`` (native ``mx.conv1d``) or a 2-D im2col matrix
    ``(K*C_in, C_out)``: a zero-copy ``as_strided`` tap view + one GEMM (~2x faster than ``mx.conv1d``
    for the wide, short windows of the streaming hot path).
    """
    pad_r = pad if pad_r is None else pad_r
    if w.ndim == 3:
        if alpha is not None:
            x = _snake(x, alpha)
        if pad != pad_r:
            x = mx.pad(x, [(0, 0), (pad, pad_r), (0, 0)])
            pad = 0
        return mx.conv1d(x, w, padding=pad, dilation=dil) + b
    c = x.shape[-1]
    k = w.shape[0] // c
    if alpha is not None:
        x = _snake(x, alpha)
    b_ = x.shape[0]
    xp = mx.pad(x, [(0, 0), (pad, pad_r), (0, 0)]) if (pad or pad_r) else x
    tp = xp.shape[1]
    t_ = tp - dil * (k - 1)
    taps = mx.as_strided(xp, (b_, t_, k, c), (tp * c, c, dil * c, 1)).reshape(b_, t_, k * c)
    return mx.addmm(b, taps, w)


def _snake(x, alpha):
    return x + mx.square(mx.sin(alpha * x)) / alpha


def _gelu(x):
    return 0.5 * x * (1.0 + mx.erf(x * float(1.0 / math.sqrt(2.0))))


class _Graph:
    """Static architecture + MLX parameter layout + the two graph implementations.

    ``fused=True`` (default, Metal): every conv is one fused ``_taps`` launch (crop / branch-mean /
    bias / Snake / zero-pad / im2col) + one GEMM, and the three ``SnakeResBlockWN`` branches of a stage
    run as one batched GEMM per layer (taps zero-padded to the widest kernel). The residual bias of
    every ``c2`` is folded into the carried state (``z_j = xr_j + sum_{l>=j} b2_l``, subtracted again
    in the gather), so a residual layer costs 4 launches for all 3 branches. ``fused=False`` is a
    pure-MLX implementation of the same math (reference / fallback).
    """

    def __init__(self, cfg: MVCBaseConfig, im2col_min_ch: int = 128, fused: bool = True, split_min_ch: int = 128):
        self.cfg = cfg
        self.fused = bool(fused)
        self.split_min_ch = int(split_min_ch)
        self.im2col_min_ch = int(im2col_min_ch)
        self.prods = cfg.stage_prods()
        self.chans = cfg.stage_channels()
        self.kmax = max(cfg.rb_kernels)
        if len(cfg.rb_kernels) > 3:
            raise ValueError("at most 3 resblock branches are supported")
        self.convt_pads = []
        for u, k in zip(cfg.ups, cfg.kernels):
            if k % u or (k - u) % 2:
                raise ValueError(f"bad kernel/stride {k}/{u}")
            self.convt_pads.append(_poly_convt(np.zeros((1, 1, k)), u, (k - u) // 2)[1])

    # -------------------------------------------------------------- parameters
    def layer_params(self, dense: Mapping[str, np.ndarray], key: str, dtype) -> Any:
        """MLX tensors for one logical layer ``key`` (used for partial voice rebuilds)."""
        cfg, fused = self.cfg, self.fused

        def arr(a, dt=dtype):
            return mx.array(np.ascontiguousarray(a, dtype=np.float32)).astype(dt)

        def alpha_np(name):
            return np.clip(np.exp(dense[name].astype(np.float32)), 0.1, 10.0).reshape(-1)

        def im2col(w):  # torch (C_out, C_in, K) -> (K*C_in, C_out)
            return w.transpose(2, 1, 0).reshape(-1, w.shape[0])

        def convw(w):  # fused: tap-major (1, K, C_in, C_out); else im2col 2-D or native MLX conv layout
            if fused:
                return arr(w.transpose(2, 1, 0)[None])
            if w.shape[1] >= self.im2col_min_ch:
                return arr(im2col(w))
            return arr(w.transpose(0, 2, 1))

        if key == "in_proj":
            return {"w": convw(dense["in_proj.weight"]), "b": arr(dense["in_proj.bias"])}
        if key.startswith("ctx."):
            p = key
            return {"dw_w": arr(dense[f"{p}.dw.weight"][:, 0, :].T), "dw_b": arr(dense[f"{p}.dw.bias"]),
                    "ln_w": arr(dense[f"{p}.norm.weight"]), "ln_b": arr(dense[f"{p}.norm.bias"]),
                    "pw1_w": arr(dense[f"{p}.pw1.weight"].T), "pw1_b": arr(dense[f"{p}.pw1.bias"]),
                    "pw2_w": arr(dense[f"{p}.pw2.weight"].T), "pw2_b": arr(dense[f"{p}.pw2.bias"]),
                    "gamma": arr(dense[f"{p}.gamma"])}
        if key.startswith("ups."):
            i = int(key.split(".")[1])
            u, k = cfg.ups[i], cfg.kernels[i]
            wp, _ = _poly_convt(dense[f"ups.{i}.weight"], u, (k - u) // 2)   # (u*C_out, K', C_in)
            return {"alpha": arr(alpha_np(f"up_acts.{i}.log_alpha")), "w": convw(wp.transpose(0, 2, 1)),
                    "b": arr(np.tile(dense[f"ups.{i}.bias"], u))}
        if key.startswith("src_convs."):
            i = int(key.split(".")[1])
            w = dense[f"src_convs.{i}.weight"]  # (ch, 1, ks)
            prod = self.prods[i]
            if prod > 1:
                if w.shape[2] != 2 * prod:
                    raise ValueError(f"src_convs.{i}: unsupported kernel {w.shape[2]} for stride {prod}")
                return {"w": arr(w[:, 0, :].T), "b": arr(dense[f"src_convs.{i}.bias"])}
            return {"w": arr(w[:, 0, 0]), "b": arr(dense[f"src_convs.{i}.bias"])}
        if key.startswith("resblocks."):
            i = int(key.split(".")[1])
            nd = len(cfg.rb_dilations)
            if not fused:
                out = []
                for r in range(len(cfg.rb_kernels)):
                    pre, rb = f"resblocks.{i}.{r}", {}
                    for j in range(nd):
                        rb[f"a1_{j}"] = arr(alpha_np(f"{pre}.a1.{j}.log_alpha"))
                        rb[f"a2_{j}"] = arr(alpha_np(f"{pre}.a2.{j}.log_alpha"))
                        rb[f"c1_{j}_w"] = convw(dense[f"{pre}.c1.{j}.weight"])
                        rb[f"c1_{j}_b"] = arr(dense[f"{pre}.c1.{j}.bias"])
                        rb[f"c2_{j}_w"] = convw(dense[f"{pre}.c2.{j}.weight"])
                        rb[f"c2_{j}_b"] = arr(dense[f"{pre}.c2.{j}.bias"])
                    out.append(rb)
                return out
            km = self.kmax

            def padded(w):  # (C_out, C_in, k) -> centred tap-major (KMAX, C_in, C_out)
                k = w.shape[2]
                wp = np.zeros(w.shape[:2] + (km,), np.float64)
                wp[:, :, (km - k) // 2:(km - k) // 2 + k] = w
                return wp.transpose(2, 1, 0)

            rbs = range(len(cfg.rb_kernels))
            b2 = [np.stack([dense[f"resblocks.{i}.{r}.c2.{j}.bias"] for r in rbs]) for j in range(nd)]
            out = {"a1": [], "a2": [], "w1": [], "b1": [], "w2": [], "bsum": []}
            for j in range(nd):
                pre = [f"resblocks.{i}.{r}" for r in rbs]
                out["a1"].append(arr(np.stack([alpha_np(f"{q}.a1.{j}.log_alpha") for q in pre])))
                out["a2"].append(arr(np.stack([alpha_np(f"{q}.a2.{j}.log_alpha") for q in pre])))
                out["w1"].append(arr(np.stack([padded(dense[f"{q}.c1.{j}.weight"]) for q in pre])))
                out["b1"].append(arr(np.stack([dense[f"{q}.c1.{j}.bias"] for q in pre])[:, None, :]))
                out["w2"].append(arr(np.stack([padded(dense[f"{q}.c2.{j}.weight"]) for q in pre])))
                out["bsum"].append(arr(sum(b2[j:])))                      # (NB, C): remaining c2 biases
            return out
        if key == "post":
            return {"alpha": arr(alpha_np("post_act.log_alpha")), "w": convw(dense["post.weight"]),
                    "b": arr(dense["post.bias"])}
        raise KeyError(key)

    def layer_keys(self) -> list[str]:
        cfg = self.cfg
        keys = ["in_proj"] + [f"ctx.{i}" for i in range(cfg.ctx_blocks)]
        for i in range(len(cfg.ups)):
            keys += [f"ups.{i}", f"src_convs.{i}", f"resblocks.{i}"]
        return keys + ["post"]

    @staticmethod
    def layer_of(dense_key: str) -> str | None:
        parts = dense_key.split(".")
        if parts[0] in ("in_proj", "post"):
            return parts[0]
        if parts[0] == "post_act":
            return "post"
        if parts[0] in ("ctx", "ups", "src_convs", "resblocks"):
            return ".".join(parts[:2])
        if parts[0] == "up_acts":
            return f"ups.{parts[1]}"
        return None  # spk_emb / cond_pre / films / sine: voice-level, not graph layers

    def voice_params(self, dense: Mapping[str, np.ndarray], emb: np.ndarray, dtype) -> dict[str, Any]:
        """``cond_pre(e)`` (+ ``in_proj`` bias) and per-stage FiLM ``(1 + gamma, beta)`` for one voice."""
        e = np.asarray(emb, dtype=np.float64).reshape(-1)
        cond = (dense["cond_pre.weight"] @ e + dense["cond_pre.bias"]).astype(np.float32)
        films = []
        for i, ch in enumerate(self.chans):
            gb = dense[f"films.{i}.weight"] @ e + dense[f"films.{i}.bias"]
            g = gb[:ch].astype(np.float32)
            films.append({"g1": mx.array(np.float32(1.0) + g).astype(dtype),
                          "b": mx.array(gb[ch:].astype(np.float32)).astype(dtype)})
        return {"cond": mx.array(cond).astype(dtype), "films": films}

    # -------------------------------------------------------------- receptive-field plan
    def rb_reach(self) -> int:
        """One-sided reach (samples) of a stage's averaged ``SnakeResBlockWN`` triple."""
        cfg = self.cfg
        return max(sum(d * (k - 1) // 2 + (k - 1) // 2 for d in cfg.rb_dilations) for k in cfg.rb_kernels)

    def plan(self, t_frames: int, lo: int, hi: int) -> dict[str, Any]:
        """Static crop plan so the graph only computes the dependency cone of output samples ``[lo, hi)``.

        Every layer is local, so the cropped graph is *mathematically identical* to running the whole
        window and slicing ``y[lo:hi]``: the zero padding a crop introduces never reaches a kept
        sample, and crops are clamped to the real window edges (where the window's own zero padding
        applies, exactly as without cropping).
        """
        cfg = self.cfg
        rates = [t_frames]
        for u in cfg.ups:
            rates.append(rates[-1] * u)
        if not 0 <= lo < hi <= rates[-1]:
            raise ValueError(f"bad output span [{lo}, {hi}) for {t_frames} frames")

        def clamp(a, b, n):
            return max(0, a), min(n, b)

        post = clamp(lo - 3, hi + 3, rates[-1])
        nxt, stages, reach = post, [None] * len(cfg.ups), self.rb_reach()
        for i in reversed(range(len(cfg.ups))):
            u, k = cfg.ups[i], cfg.kernels[i]
            pad = (k - u) // 2
            s1, e1 = clamp(nxt[0] - reach, nxt[1] + reach, rates[i + 1])
            a = -((-(s1 + pad - k + 1)) // u)          # ceil
            b = (e1 - 1 + pad) // u + 1
            reg = clamp(a, b, rates[i])
            assert reg[0] * u <= s1 and reg[1] * u >= e1
            stages[i] = reg
            nxt = reg
        ctx_reach = (cfg.ctx_kernel // 2) * cfg.ctx_blocks + 7 // 2
        inp = clamp(stages[0][0] - ctx_reach, stages[0][1] + ctx_reach, t_frames)
        return {"in": inp, "stages": stages, "post": post, "out": (lo, hi), "rates": rates}

    def full_plan(self, t_frames: int) -> dict[str, Any]:
        rates = [t_frames]
        for u in self.cfg.ups:
            rates.append(rates[-1] * u)
        return {"in": (0, t_frames), "stages": [(0, r) for r in rates[:-1]], "post": (0, rates[-1]),
                "out": (0, rates[-1]), "rates": rates}

    # -------------------------------------------------------------- graph
    def _front(self, p: Params, phone, f0, uv, dt, i0: int, i1: int):
        """in_proj + ConvNeXt context on frames ``[i0, i1)`` -> ``(B, i1-i0, h)``."""
        cfg = self.cfg
        phone, f0, uv = phone[:, i0:i1], f0[:, i0:i1], uv[:, i0:i1]
        t_ = phone.shape[1]
        f0n = (mx.log(mx.maximum(f0, 50.0)) - 5.4) * uv
        x = mx.concatenate((phone.astype(mx.float32), f0n[..., None], uv[..., None]), axis=-1).astype(dt)
        w, bias = p["in_proj"]["w"], p["in_proj"]["b"] + p["cond"]
        if self.fused:
            x = _tconv(x, w, bias, (7,), (3,), 1, self.split_min_ch)
        else:
            x = _conv(x, w, bias, 3)
        kc = cfg.ctx_kernel
        for blk in p["ctx"]:
            res = x
            xp = mx.pad(x, [(0, 0), (kc // 2, kc // 2), (0, 0)])
            y = xp[:, 0:t_] * blk["dw_w"][0]
            for k in range(1, kc):
                y = y + xp[:, k:k + t_] * blk["dw_w"][k]
            y = mx.fast.layer_norm(y + blk["dw_b"], blk["ln_w"], blk["ln_b"], 1e-5)
            y = mx.addmm(blk["pw2_b"], _gelu(mx.addmm(blk["pw1_b"], y, blk["pw1_w"])), blk["pw2_w"])
            x = res + y * blk["gamma"]
        return x

    def _src(self, sc, src, i: int, off: int, n: int):
        """``src_convs[i](src)`` rows ``[off, off + n)`` at stage ``i``'s rate -> ``(B, n, C)``."""
        prod = self.prods[i]
        if prod == 1:
            return src[:, off:off + n, None] * sc["w"] + sc["b"]
        # Conv1d(1, C, 2*prod, stride=prod, padding=prod//2): each output row reads 2*prod samples.
        b_, L = src.shape
        sp = mx.pad(src, [(0, 0), (prod // 2, prod // 2)])
        win = mx.as_strided(sp, (b_, n, 2 * prod), (L + 2 * (prod // 2), prod, 1), offset=off * prod)
        return mx.addmm(sc["b"], win, sc["w"])

    def core(self, p: Params, phone, f0, uv, src, plan: dict[str, Any] | None = None):
        """phone ``(B, T, 768)``, f0/uv ``(B, T)`` float32, src ``(B, 240T)`` -> ``y (B, n_out)``.

        With a :meth:`plan`, only output samples ``plan["out"]`` are computed (and returned).
        """
        if plan is None:
            plan = self.full_plan(phone.shape[1])
        if self.fused:
            if phone.shape[0] != 1:
                raise ValueError("the fused Metal graph runs batch 1; use fused_kernels=False for B > 1")
            return self._core_fused(p, phone, f0, uv, src, plan)
        return self._core_mlx(p, phone, f0, uv, src, plan)

    def _core_mlx(self, p, phone, f0, uv, src, plan):
        cfg = self.cfg
        dt = p["cond"].dtype
        b_ = phone.shape[0]
        i0, i1 = plan["in"]
        x = self._front(p, phone, f0, uv, dt, i0, i1)
        s0, e0 = plan["stages"][0]
        x, off = x[:, s0 - i0:e0 - i0], s0                 # off: absolute index of x[:, 0]
        src = src.astype(dt)
        n_rb = len(cfg.rb_kernels)
        for i, u in enumerate(cfg.ups):
            st, film = p["ups"][i], p["films"][i]
            pl, pr = self.convt_pads[i]
            x = _conv(x, st["w"], st["b"], pl, 1, alpha=st["alpha"], pad_r=pr)
            x = x.reshape(b_, x.shape[1] * u, self.chans[i])
            off *= u
            x = (x + self._src(p["src"][i], src, i, off, x.shape[1])) * film["g1"] + film["b"]
            acc = None
            for r, k in enumerate(cfg.rb_kernels):
                rb = p["rb"][i][r]
                xr = x
                for j, d in enumerate(cfg.rb_dilations):
                    xt = _conv(xr, rb[f"c1_{j}_w"], rb[f"c1_{j}_b"], d * (k - 1) // 2, d, alpha=rb[f"a1_{j}"])
                    xt = _conv(xt, rb[f"c2_{j}_w"], rb[f"c2_{j}_b"], (k - 1) // 2, alpha=rb[f"a2_{j}"])
                    xr = xr + xt
                acc = xr if acc is None else acc + xr
            x = acc / float(n_rb)
            s1, e1 = plan["stages"][i + 1] if i + 1 < len(cfg.ups) else plan["post"]
            x, off = x[:, s1 - off:e1 - off], s1
        po = p["post"]
        x = _conv(x, po["w"], po["b"], 3, alpha=po["alpha"])
        lo, hi = plan["out"]
        return mx.tanh(x[:, lo - off:hi - off, 0]).astype(mx.float32)

    def _core_fused(self, p, phone, f0, uv, src, plan):
        cfg = self.cfg
        dt = p["cond"].dtype
        i0, i1 = plan["in"]
        x = self._front(p, phone, f0, uv, dt, i0, i1)       # (1, i1-i0, h); row 0 = frame i0
        off, mean = i0, False
        src = src.astype(dt)
        ks = tuple(cfg.rb_kernels)
        sm = self.split_min_ch
        for i, u in enumerate(cfg.ups):
            st, film, rb = p["ups"][i], p["films"][i], p["rb"][i]
            pl, pr = self.convt_pads[i]
            s0, e0 = plan["stages"][i]
            k_up = pl + pr + 1                                  # polyphase taps: row q <-> frame q
            n_up = e0 - s0
            x = _tconv(x, st["w"], st["b"], (k_up,), (pl,), 1, sm, alpha=st["alpha"], start=s0 - off,
                       valid=(s0 - off, e0 - off), t_out=n_up, mean=mean)
            x = x.reshape(1, n_up * u, self.chans[i])
            off = s0 * u
            n = x.shape[1]
            # z_0 = FiLM(x + src) + sum_j b2_j, broadcast to the 3 branches.
            z = (x + self._src(p["src"][i], src, i, off, n)) * film["g1"] + film["b"] + rb["bsum"][0][:, None, :]
            for j, d in enumerate(cfg.rb_dilations):
                pads1 = tuple(d * (k - 1) // 2 for k in ks)
                xt = _tconv(z, rb["w1"][j], rb["b1"][j], ks, pads1, d, sm, alpha=rb["a1"][j], beta=rb["bsum"][j])
                z = _tconv(xt, rb["w2"][j], z, ks, tuple((k - 1) // 2 for k in ks), 1, sm, alpha=rb["a2"][j])
            x, mean = z, True                                  # branch mean folded into the next gather
        po = p["post"]
        lo, hi = plan["out"]
        p0, p1 = plan["post"]
        y = _tconv(x, po["w"], po["b"], (7,), (3,), 1, sm, alpha=po["alpha"], start=lo - off,
                   valid=(p0 - off, p1 - off), t_out=hi - lo, mean=True)
        return mx.tanh(y[0, :, 0])[None].astype(mx.float32)


# ============================================================================ runtime


class MVCBaseMLX:
    """MLX GPU ``MVCBaseNet`` with merged Voice LoRA, offline ``forward`` and streaming ``step``."""

    def __init__(self, base_raw: dict[str, np.ndarray], ids: Any = None, *, dtype: str = "float32",
                 compile_model: bool = True, past_ms: float = 300.0, lora_scale=None, rf_crop: bool = True,
                 im2col_min_ch: int = 128, fused_kernels: bool = True, split_min_ch: int = 128):
        _require_mlx()
        self.rf_crop = bool(rf_crop)
        self.cfg = infer_config(base_raw)
        self.base_raw = base_raw
        self.ids = ids
        self.dtype = _mx_dtype(dtype)
        self.dtype_name = _DTYPES[str(dtype).lower()]
        self.compile_model = bool(compile_model)
        self.lora_scale = lora_scale
        self.past_frames = int(round(past_ms / 10.0))
        self.graph = _Graph(self.cfg, im2col_min_ch=im2col_min_ch, fused=fused_kernels, split_min_ch=split_min_ch)
        self._base_dense, _ = materialize_state(base_raw)
        self.accounting = self._account_base()
        self._base_layers = {k: self.graph.layer_params(self._base_dense, k, self.dtype)
                             for k in self.graph.layer_keys()}
        self._voice_cache: dict[Any, dict[str, Any]] = {}
        self._fns: dict[tuple, Callable] = {}
        self.voice_name: str | None = None
        self.voice_report: dict[str, Any] = {}
        self.merge_w = self._base_dense["sine.merge.weight"].astype(np.float32).reshape(-1)
        self.merge_b = self._base_dense["sine.merge.bias"].astype(np.float32).reshape(())
        self.params: Params = {}
        self.reset()

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_checkpoint(cls, base_ckpt: str | Path | Mapping, voice_pack: str | Path | Mapping | int | None = None,
                        spk_id: int | str = 0, dtype: str = "float32", compile_model: bool = True,
                        past_ms: float = 300.0, lora_scale=None, rf_crop: bool = True,
                        im2col_min_ch: int = 128, fused_kernels: bool = True,
                        split_min_ch: int = 128) -> MVCBaseMLX:
        raw, ids = load_base_state(base_ckpt)
        model = cls(raw, ids, dtype=dtype, compile_model=compile_model, past_ms=past_ms, lora_scale=lora_scale,
                    rf_crop=rf_crop, im2col_min_ch=im2col_min_ch, fused_kernels=fused_kernels,
                    split_min_ch=split_min_ch)
        model.switch_voice(voice_pack if voice_pack is not None else spk_id)
        return model

    def _account_base(self) -> dict[str, Any]:
        expected = expected_dense_keys(self.cfg)
        have = set(self._base_dense)
        missing, unknown = sorted(expected - have), sorted(have - expected)
        if missing or unknown:
            raise ValueError(f"base checkpoint mismatch: missing={missing[:8]} unknown={unknown[:8]}")
        return {"raw_tensors": len(self.base_raw), "dense_tensors": len(have), "unapplied": []}

    def _speaker_index(self, spk: int | str) -> int:
        if isinstance(spk, str):
            if not isinstance(self.ids, Mapping) or spk not in self.ids:
                raise KeyError(f"unknown speaker {spk!r}")
            spk = int(self.ids[spk])
        n = self._base_dense["spk_emb.weight"].shape[0]
        if not 0 <= int(spk) < n:
            raise IndexError(f"spk_id {spk} out of range [0, {n})")
        return int(spk)

    def build_voice(self, voice_pack: str | Path | Mapping | int | str | None) -> dict[str, Any]:
        """Merge a voice (pack path / dict, or a base speaker id / name) into an MLX param pytree."""
        if voice_pack is None or isinstance(voice_pack, (int, np.integer)) or (
                isinstance(voice_pack, str) and isinstance(self.ids, Mapping) and voice_pack in self.ids):
            idx = self._speaker_index(0 if voice_pack is None else voice_pack)
            emb = self._base_dense["spk_emb.weight"][idx]
            dense, touched, voice = self._base_dense, set(), None
            name, report = f"spk:{idx}", {"kind": "speaker", "spk_id": idx}
        else:
            voice = load_voice_pack(voice_pack, self.base_raw, lora_scale=self.lora_scale)
            dense, touched = apply_voice(self.base_raw, voice)
            emb, name = voice.emb, voice.name
            applied = (len(voice.raw_replace) + len(voice.dense_replace) + 2 * len(voice.lora))
            if applied != voice.n_tensors:
                raise ValueError(f"voice pack accounting: {applied} applied != {voice.n_tensors} tensors")
            report = {"kind": "pack", "tensors": voice.n_tensors, "lora_layers": len(voice.lora),
                      "replaced": len(voice.raw_replace) + len(voice.dense_replace),
                      "lora_scale": sorted(set(voice.lora_scale.values())), "unapplied": []}
        layers = dict(self._base_layers)
        for lk in sorted({self.graph.layer_of(k) for k in touched} - {None}):
            layers[lk] = self.graph.layer_params(dense, lk, self.dtype)
        vp = self.graph.voice_params(dense, emb, self.dtype)
        cfg = self.cfg
        params = {
            "in_proj": layers["in_proj"], "cond": vp["cond"],
            "ctx": [layers[f"ctx.{i}"] for i in range(cfg.ctx_blocks)],
            "ups": [layers[f"ups.{i}"] for i in range(len(cfg.ups))],
            "src": [layers[f"src_convs.{i}"] for i in range(len(cfg.ups))],
            "films": vp["films"],
            "rb": [layers[f"resblocks.{i}"] for i in range(len(cfg.ups))],
            "post": layers["post"],
        }
        mx.eval(params)
        merge_w = dense["sine.merge.weight"].astype(np.float32).reshape(-1)
        merge_b = dense["sine.merge.bias"].astype(np.float32).reshape(())
        return {"name": name, "params": params, "merge": (merge_w, merge_b), "report": report}

    def preload_voice(self, key: Any, voice_pack=None) -> None:
        self._voice_cache[key] = self.build_voice(key if voice_pack is None else voice_pack)

    def switch_voice(self, voice_pack: str | Path | Mapping | int | str | None) -> None:
        """Swap the active voice (cached packs swap in O(1); the compiled graphs are reused)."""
        key = voice_pack if isinstance(voice_pack, (str, Path, int, type(None))) else id(voice_pack)
        if isinstance(key, Path):
            key = str(key)
        v = self._voice_cache.get(key)
        if v is None:
            v = self.build_voice(voice_pack)
            self._voice_cache[key] = v
        self.params = v["params"]
        self.merge_w, self.merge_b = v["merge"]
        self.voice_name, self.voice_report = v["name"], v["report"]

    # ------------------------------------------------------------------ state
    def reset(self, seed: int = 2026, noise: np.ndarray | None = None) -> None:
        """Reset the stream. ``noise`` (optional ``(N, 8)`` / ``(1, N, 8)``) fixes the noise timeline."""
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self._noise_timeline = None if noise is None else np.asarray(noise, np.float32).reshape(-1, NH)
        self._frames = 0                                      # committed (emitted) frames
        self._phase = 0.0                                     # committed cumulative phase, wrapped
        self._hist_phone = np.zeros((0, self.cfg.in_dim), np.float32)
        self._hist_f0 = np.zeros((0,), np.float32)
        self._hist_uv = np.zeros((0,), np.float32)
        self._hist_exc = np.zeros((0,), np.float32)
        self._noise_pending = np.zeros((0, NH), np.float32)   # drawn noise for frames >= committed
        self._last_f0: float | None = None                    # last committed frame's F0
        self._tail = None                                     # previous lookahead prediction
        self.last_excitation: np.ndarray | None = None

    def _noise(self, n_samples: int) -> np.ndarray:
        """Noise for samples ``[committed, committed + n)`` of the absolute timeline."""
        start = self._frames * HOP
        if self._noise_timeline is not None:
            seg = self._noise_timeline[start:start + n_samples]
            if seg.shape[0] < n_samples:
                raise ValueError("noise timeline exhausted")
            return seg
        need = n_samples - self._noise_pending.shape[0]
        if need > 0:
            self._noise_pending = np.concatenate(
                (self._noise_pending, self._rng.standard_normal((need, NH), dtype=np.float32)))
        return self._noise_pending[:n_samples]

    # ------------------------------------------------------------------ graph cache
    def _fn(self, key: tuple) -> Callable:
        fn = self._fns.get(key)
        if fn is not None:
            return fn
        kind = key[0]
        core = self.graph.core
        if kind == "offline":
            def fn(p, phone, f0, uv, src):
                return core(p, phone, f0, uv, src)
        else:
            _, hist, fresh, look, xf = key
            a, b = hist * HOP, (hist + fresh) * HOP
            plan = self.graph.plan(hist + fresh + look, a, b + xf) if self.rf_crop else None
            o0 = a if plan is not None else 0  # graph returns samples [o0, ...)

            def fn(p, phone, f0, uv, src, prev_tail, xw):
                y = core(p, phone, f0, uv, src, plan)
                out = y[:, a - o0:b - o0]
                tail = y[:, b - o0:b - o0 + xf] if xf else mx.zeros((1, 0), mx.float32)
                if xf:
                    out = mx.concatenate((out[:, :xf] * xw + prev_tail * (1.0 - xw), out[:, xf:]), axis=1)
                return out, tail
        if self.compile_model:
            fn = mx.compile(fn)
        self._fns[key] = fn
        return fn

    # ------------------------------------------------------------------ offline
    def excitation(self, f0: np.ndarray, uv: np.ndarray, noise: np.ndarray | None = None) -> np.ndarray:
        """Offline ``CleanSineGen24k`` for ``(B, T)`` f0/uv -> ``(B, 240T)`` float32."""
        f0 = np.asarray(f0, np.float32).reshape(-1, np.shape(f0)[-1])
        uv = np.asarray(uv, np.float32).reshape(f0.shape)
        b_, t_ = f0.shape
        if noise is None:
            rng = np.random.default_rng(self.seed)
            noise = np.stack([rng.standard_normal((t_ * HOP, NH), dtype=np.float32) for _ in range(b_)])
        noise = np.asarray(noise, np.float32).reshape(b_, t_ * HOP, NH)
        out = np.empty((b_, t_ * HOP), np.float32)
        for i in range(b_):
            f_up, uv_up = upsample_f0_uv(f0[i], uv[i], 0, t_ * HOP, 0, None)
            out[i], _ = excitation_np(f_up, uv_up, 0.0, noise[i], self.merge_w, self.merge_b)
        return out

    def forward(self, phone, f0, uv, noise=None) -> mx.array:
        """Full-utterance synthesis: phone ``[B, T, 768]``, f0/uv ``[B, T]`` -> ``y [B, 240*T]``."""
        f0_np, uv_np = np.asarray(f0, np.float32), np.asarray(uv, np.float32)
        src = self.excitation(f0_np, uv_np, None if noise is None else np.asarray(noise, np.float32))
        fn = self._fn(("offline",))
        ph = np.asarray(phone, np.float32).reshape(f0_np.shape + (self.cfg.in_dim,))
        if self.graph.fused and ph.shape[0] > 1:   # the fused Metal graph is batch-1
            return mx.concatenate([fn(self.params, mx.array(ph[i:i + 1]), mx.array(f0_np[i:i + 1]),
                                      mx.array(uv_np[i:i + 1]), mx.array(src[i:i + 1]))
                                   for i in range(ph.shape[0])])
        return fn(self.params, mx.array(ph), mx.array(f0_np), mx.array(uv_np), mx.array(src))

    __call__ = forward

    # ------------------------------------------------------------------ streaming
    def step(self, phone_chunk, f0_chunk, uv_chunk, lookahead_frames: int = 1,
             crossfade_ms: float = 2.5) -> mx.array:
        """Stream ``F`` fresh + ``L`` lookahead frames, emit exactly ``[1, 240*F]`` new samples.

        The ``L`` lookahead frames are provisional: the next call must start with the frames that
        follow the fresh ones (i.e. re-send / revise them). Inputs: ``[1, F+L, 768]``, ``[1, F+L]``.
        """
        ph = np.asarray(phone_chunk, np.float32).reshape(-1, self.cfg.in_dim)
        f0 = np.asarray(f0_chunk, np.float32).reshape(-1)
        uv = np.asarray(uv_chunk, np.float32).reshape(-1)
        look = int(lookahead_frames)
        n = ph.shape[0]
        fresh = n - look
        if fresh < 1 or look < 0 or f0.shape[0] != n or uv.shape[0] != n:
            raise ValueError(f"step(): need F+L frames with F >= 1 (got {n} frames, L={look})")
        hist = self._hist_f0.shape[0]
        xf = min(int(round(crossfade_ms * SR / 1000.0)), look * HOP) if look > 0 else 0

        # Excitation for fresh + lookahead on the absolute timeline, from the committed phase.
        n0 = self._frames * HOP
        f_up, uv_up = upsample_f0_uv(f0, uv, n0, n * HOP, self._frames, self._last_f0)
        noise = self._noise(n * HOP)
        exc_fresh, phase_fresh = excitation_np(f_up[:fresh * HOP], uv_up[:fresh * HOP], self._phase,
                                               noise[:fresh * HOP], self.merge_w, self.merge_b)
        if look:
            exc_look, _ = excitation_np(f_up[fresh * HOP:], uv_up[fresh * HOP:], phase_fresh,
                                        noise[fresh * HOP:], self.merge_w, self.merge_b)
            exc_new = np.concatenate((exc_fresh, exc_look))
        else:
            exc_new = exc_fresh

        win_phone = np.concatenate((self._hist_phone, ph))[None]
        win_f0 = np.concatenate((self._hist_f0, f0))[None]
        win_uv = np.concatenate((self._hist_uv, uv))[None]
        win_src = np.concatenate((self._hist_exc, exc_new))[None]

        use_xf = xf if self._tail is not None and self._tail.shape[1] == xf else 0
        key = ("step", hist, fresh, look, xf)
        fn = self._fn(key)
        if use_xf:
            ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(xf, dtype=np.float64) + 0.5) / xf)
            xw, prev = mx.array(ramp.astype(np.float32)[None]), self._tail
        else:
            xw = mx.ones((1, xf), mx.float32)
            prev = mx.zeros((1, xf), mx.float32)
        y, tail = fn(self.params, mx.array(win_phone), mx.array(win_f0), mx.array(win_uv), mx.array(win_src),
                     prev, xw)
        self._tail = tail if xf else None

        # Commit only the fresh frames: history, excitation, phase, noise.
        keep = self.past_frames
        self._hist_phone = np.concatenate((self._hist_phone, ph[:fresh]))[-keep:] if keep else self._hist_phone[:0]
        self._hist_f0 = np.concatenate((self._hist_f0, f0[:fresh]))[-keep:] if keep else self._hist_f0[:0]
        self._hist_uv = np.concatenate((self._hist_uv, uv[:fresh]))[-keep:] if keep else self._hist_uv[:0]
        self._hist_exc = (np.concatenate((self._hist_exc, exc_fresh))[-keep * HOP:] if keep
                          else self._hist_exc[:0])
        if self._noise_timeline is None:
            self._noise_pending = self._noise_pending[fresh * HOP:]
        self._phase = math.fmod(phase_fresh, 1.0)
        self._last_f0 = float(f0[fresh - 1])
        self._frames += fresh
        self.last_excitation = exc_fresh
        return y

    def warmup(self, chunk_frames: int = 1, lookahead_frames: int = 1, crossfade_ms: float = 2.5) -> int:
        """Pre-trace/compile every step graph a stream of this shape will use (history 0 .. past).

        Without it the first ``past_ms`` of a stream trace one new graph per history length. The
        stream state is reset afterwards. Returns the number of graphs built.
        """
        n = chunk_frames + lookahead_frames
        z = np.zeros((1, n, self.cfg.in_dim), np.float32)
        f = np.full((1, n), 100.0, np.float32)
        built = 0
        self.reset(self.seed)
        while True:
            full = self._hist_f0.shape[0] >= self.past_frames
            before = len(self._fns)
            mx.eval(self.step(z, f, f * 0, lookahead_frames, crossfade_ms))
            built += len(self._fns) - before
            if full:
                break
        self.reset(self.seed)
        return built

    # ------------------------------------------------------------------ helpers
    def stream(self, phone, f0, uv, chunk_frames: int = 1, lookahead_frames: int = 1,
               crossfade_ms: float = 2.5) -> np.ndarray:
        """Convenience: stream a whole utterance (lookahead beyond the end shrinks to what exists)."""
        ph = np.asarray(phone, np.float32).reshape(-1, self.cfg.in_dim)
        f0 = np.asarray(f0, np.float32).reshape(-1)
        uv = np.asarray(uv, np.float32).reshape(-1)
        out, c, t_ = [], 0, ph.shape[0]
        while c < t_:
            fr = min(chunk_frames, t_ - c)
            la = min(lookahead_frames, t_ - c - fr)
            e = c + fr + la
            y = self.step(ph[None, c:e], f0[None, c:e], uv[None, c:e], lookahead_frames=la,
                          crossfade_ms=crossfade_ms)
            out.append(np.array(y)[0])
            c += fr
        return np.concatenate(out)[None]
