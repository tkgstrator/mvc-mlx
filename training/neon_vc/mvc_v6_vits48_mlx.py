"""Apple Silicon MLX runtime for MVC v6 (48 kHz RVC-v2 VITS: TextEncoder + Flow + 512ch NSF-HiFiGAN).

Direct, torch-free (at import) port of the Applio ``Synthesizer.infer`` path used by
``scripts/train_mvc_v6_vits48.py`` (``f0G48k`` topology):

* ``enc_p``  -- ``TextEncoder`` (768 -> 192, 6 x {relative-position MHA (2 heads, window 10), LayerNorm, FFN k=3}).
* ``flow``   -- ``ResidualCouplingBlock`` (4 mean-only couplings, WaveNet 3 x k=5, Flip), run in reverse.
* ``dec``    -- ``HiFiGANNSFGenerator`` (512ch, ups [12, 10, 2, 2] / k [24, 20, 4, 4], MRF k [3, 7, 11],
  ``SourceModuleHnNSF(harmonic_num=0)``).

Speaker conditioning ``g = emb_g[sid]`` is projected once and baked into the flow WaveNet ``in_layers`` biases
(``cond_layer``) and into ``dec.conv_pre`` (``dec.cond``). Weight-norm (``parametrizations.weight.original0/1`` or
legacy ``weight_g/weight_v``) is folded in float64, cast to float32, and only then to the runtime dtype. Every
tensor of the checkpoint must be consumed (``enc_q.*`` -- the training-only posterior encoder -- is the only
recognised-and-ignored prefix); anything else raises.

Kernels (NLC layout):

* ``ConvTranspose1d(k = 2u, stride u, pad u/2)`` -> one ``[T, Cin] @ [Cin, 2u * Cout]`` matmul + shifted add
  (polyphase overlap-add, exact).
* ``noise_convs`` (``Conv1d(1, C, 2s, stride s, pad s/2)``) -> ``[T, 2s] @ [2s, C]`` over a reshaped excitation.
* Short-kernel convs (FFN, flow WaveNet, ``conv_pre``, stage-0 MRF) run as strided im2col + one matmul (~2x faster
  than ``mx.conv1d`` at these sizes on M1 Ultra); stage-1 MRF as one grouped conv (3 branches zero-padded to k=11);
  the long, narrow stages 2-3 use plain ``conv1d`` (``mrf_modes``).
* ``conv_post`` + ``tanh`` always run in float32; ``enc_p`` / ``flow`` default to float32 (``front_dtype``) -- they
  cost the same as FP16 here and keep the latent exact; only the 512ch ``dec`` uses ``dtype`` (FP16 by default).
* Streaming crops the three high-rate stages to the emitted region + a receptive-field margin (exact).

Streaming (``step``) -- "ContPhase":

* ``past_ms`` of history frames are prepended; ``enc_p`` + ``flow`` run on the whole window (192ch, cheap),
  ``dec`` only on ``dec_left_frames + F + L`` frames.
* Latent noise ``z_p = m + exp(logs) * n * z_scale`` (``z_scale`` defaults to the training value ``Z_SCALE = 0.66666``;
  the Swift app ships ``0.35`` -- pass ``z_scale=0.35`` for same-condition evaluation) uses a counter-based (SplitMix64 + Box-Muller) Gaussian keyed
  by the *global* frame index, so overlapping frames of adjacent windows see identical noise (and ``forward`` with
  ``noise=None`` uses the very same draw).
* The NSF harmonic source is strictly causal: a float64 phase accumulator ``_phase`` advances only by the ``F``
  committed frames; the excitation of committed frames is kept in a rolling history, lookahead frames are
  re-synthesised from the committed phase (identical result as long as their f0 does not change).
* The emitted ``F * 480`` samples are linearly cross-faded (``crossfade_ms``) with the previous chunk's lookahead
  rendering of the same samples.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    import mlx.core as mx
except Exception:  # noqa: BLE001
    mx = None  # type: ignore[assignment]

SR_48K = 48000
HOP_48K = 480

# --------------------------------------------------------------------------- f0G48k / 48000.json topology
INTER = 192
HIDDEN = 192
FILTER = 768
N_HEADS = 2
N_LAYERS = 6
ENC_KERNEL = 3
WINDOW = 10
EMB_DIM = 768
GIN = 256
FLOW_KERNEL = 5
FLOW_LAYERS = 3
N_FLOWS = 4
UPS: Tuple[int, ...] = (12, 10, 2, 2)
UP_KERNELS: Tuple[int, ...] = (24, 20, 4, 4)
UP_INIT = 512
RB_KERNELS: Tuple[int, ...] = (3, 7, 11)
RB_DILATIONS: Tuple[int, ...] = (1, 3, 5)
LRELU_SLOPE = 0.1
POST_SLOPE = 0.01  # F.leaky_relu default before conv_post
SINE_AMP = 0.1
NOISE_STD = 0.003
# Training / reference value (parity tests compare against it). The Swift app infers with 0.35 by default
# (MVCV6Vits48MLX.defaultZScale); see docs/EXPERIMENTS.md.
Z_SCALE = 0.66666
#: noise_convs strides (prod(ups[i+1:]))
NOISE_STRIDES: Tuple[int, ...] = tuple(int(np.prod(UPS[i + 1:])) if i + 1 < len(UPS) else 1 for i in range(len(UPS)))
#: receptive-field margins (48 kHz output samples) kept before high-rate stage ``s`` when streaming-cropping.
#: Analytic one-sided RF from the input of stage 1 / 2 / 3 to the output is ~469 / 189 / 65 samples.
CROP_MARGIN_OUT: Dict[int, int] = {1: 960, 2: 480, 3: 192}
IGNORED_PREFIXES: Tuple[str, ...] = ("enc_q.",)
#: wrapper prefixes stripped from checkpoint keys (``torch.compile`` and DDP / DataParallel)
WRAPPER_PREFIXES: Tuple[str, ...] = ("_orig_mod.", "module.")
#: MRF kernel strategy per decoder stage (measured fastest on M1 Ultra at streaming crop sizes):
#: ``i2c`` = per-branch strided im2col + matmul (short, wide), ``grouped`` = 3 branches as one grouped conv1d,
#: ``sep`` = per-branch conv1d (long, narrow).
DEFAULT_MRF_MODES: Tuple[str, ...] = ("i2c", "grouped", "sep", "sep")


# =========================================================================== helpers
def _to_np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu()
        if x.is_floating_point():
            return x.float().numpy()
        return x.numpy()
    return np.asarray(x)


def _dtype(name: Any):
    if mx is not None and isinstance(name, mx.Dtype):
        return name
    return {
        "float32": mx.float32, "fp32": mx.float32,
        "float16": mx.float16, "fp16": mx.float16,
        "bfloat16": mx.bfloat16, "bf16": mx.bfloat16,
    }[str(name)]


def f0_to_coarse_np(f0_rvc: np.ndarray) -> np.ndarray:
    """``train_mvc_v6_vits48.f0_to_coarse`` (float32 arithmetic, round-half-even) -> int32 in [1, 255]."""
    f0 = np.asarray(f0_rvc, np.float32)
    f0_mel = np.float32(1127.0) * np.log1p(f0 / np.float32(700.0))
    mn = np.float32(1127.0 * math.log1p(50.0 / 700.0))
    mxv = np.float32(1127.0 * math.log1p(1100.0 / 700.0))
    f0_mel = np.where(f0_mel > 0, (f0_mel - mn) * np.float32(254.0) / (mxv - mn) + np.float32(1.0), f0_mel)
    return np.clip(f0_mel, 1.0, 255.0).round().astype(np.int32)


def rvc_f0(f0: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """``f0_rvc = where(uv > 0.5, clip(f0, 50, 1100), 0)`` (float32)."""
    f0 = np.nan_to_num(np.asarray(f0, np.float32), nan=0.0, posinf=1100.0, neginf=0.0)
    uv = np.asarray(uv, np.float32)
    return np.where(uv > 0.5, np.clip(f0, 50.0, 1100.0), 0.0).astype(np.float32)


# --------------------------------------------------------------------------- counter-based Gaussian noise
_U64 = np.uint64
_SM_GAMMA = _U64(0x9E3779B97F4A7C15)
_SM_M1 = _U64(0xBF58476D1CE4E5B9)
_SM_M2 = _U64(0x94D049BB133111EB)
STREAM_Z = 1
STREAM_HAR = 2


def _splitmix64(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = x + _SM_GAMMA
        z = (z ^ (z >> _U64(30))) * _SM_M1
        z = (z ^ (z >> _U64(27))) * _SM_M2
        return z ^ (z >> _U64(31))


def keyed_gaussian(seed: int, stream: int, idx: np.ndarray) -> np.ndarray:
    """Deterministic N(0, 1) float32 for each uint64 counter in ``idx`` (SplitMix64 -> Box-Muller)."""
    salt = _splitmix64(np.asarray([(int(seed) & 0xFFFFFFFF) | (int(stream) << 40)], dtype=_U64))[0]
    i2 = np.asarray(idx, dtype=_U64) * _U64(2)
    with np.errstate(over="ignore"):
        h1 = _splitmix64(i2 ^ salt)
        h2 = _splitmix64((i2 + _U64(1)) ^ salt)
    u1 = ((h1 >> _U64(11)).astype(np.float64) + 1.0) * (1.0 / 9007199254740992.0)  # (0, 1]
    u2 = (h2 >> _U64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)  # [0, 1)
    return (np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)).astype(np.float32)


def frame_noise(seed: int, t0: int, n: int, ch: int = INTER) -> np.ndarray:
    """``[n, ch]`` latent noise for global frames ``t0 .. t0 + n - 1``."""
    t = np.arange(int(t0), int(t0) + int(n), dtype=np.int64).astype(_U64)
    idx = t[:, None] * _U64(ch) + np.arange(ch, dtype=np.int64).astype(_U64)[None, :]
    return keyed_gaussian(seed, STREAM_Z, idx)


def sample_noise(seed: int, s0: int, n: int) -> np.ndarray:
    """``[n]`` NSF additive noise for global 48 kHz samples ``s0 .. s0 + n - 1``."""
    return keyed_gaussian(seed, STREAM_HAR, np.arange(int(s0), int(s0) + int(n), dtype=np.int64).astype(_U64))


# --------------------------------------------------------------------------- NSF harmonic source (numpy)
def har_source_torchlike(f0_rvc: np.ndarray, noise: np.ndarray, lin_w: float, lin_b: float) -> np.ndarray:
    """Offline ``SourceModuleHnNSF(harmonic_num=0)`` replicating Applio's float32 arithmetic ``[T] -> [T*480]``.

    (``torch`` CPU ``cumsum`` accumulates float32 in double -> reproduced.)
    """
    f0 = np.asarray(f0_rvc, np.float32).reshape(-1)
    T = f0.shape[0]
    grid = np.arange(1, HOP_48K + 1, dtype=np.float32)
    inc = (f0[:, None] / np.float32(SR_48K)) * grid[None, :]  # [T, 480]
    if T > 1:
        rem = np.fmod(inc[:-1, -1] + np.float32(0.5), np.float32(1.0)) - np.float32(0.5)
        cum = np.fmod(np.cumsum(rem.astype(np.float64)).astype(np.float32), np.float32(1.0))
        inc = inc + np.concatenate([np.zeros(1, np.float32), cum])[:, None]
    phase = inc.reshape(-1)
    sine = np.sin(np.float32(2.0 * np.pi) * phase).astype(np.float32) * np.float32(SINE_AMP)
    uv = np.repeat((f0 > 0).astype(np.float32), HOP_48K)
    amp = uv * np.float32(NOISE_STD) + (np.float32(1.0) - uv) * np.float32(SINE_AMP / 3.0)
    s = sine * uv + amp * np.asarray(noise, np.float32).reshape(-1)
    return np.tanh(s * np.float32(lin_w) + np.float32(lin_b)).astype(np.float32)


def har_source_contphase(f0_rvc: np.ndarray, noise: np.ndarray, phase0: float, lin_w: float, lin_b: float,
                         commit_samples: Optional[int] = None) -> Tuple[np.ndarray, float]:
    """Streaming source from a float64 phase accumulator. Returns ``(har [n*480], phase after commit_samples)``.

    ``phase[k] = phase0 + sum_{m <= k} f0_up[m] / sr`` (same convention as Applio's ``arange(1, upp + 1)`` grid).
    """
    f0 = np.asarray(f0_rvc, np.float32).reshape(-1)
    f_up = np.repeat(f0.astype(np.float64), HOP_48K)  # nn.Upsample(scale_factor=480) (nearest)
    rad = np.cumsum(f_up / SR_48K) + float(phase0)
    n_c = rad.shape[0] if commit_samples is None else int(commit_samples)
    phase_end = float(rad[n_c - 1] % 1.0) if n_c > 0 else float(phase0) % 1.0
    sine = np.sin(2.0 * np.pi * np.mod(rad, 1.0)).astype(np.float32) * np.float32(SINE_AMP)
    uv = np.repeat((f0 > 0).astype(np.float32), HOP_48K)
    amp = uv * np.float32(NOISE_STD) + (np.float32(1.0) - uv) * np.float32(SINE_AMP / 3.0)
    s = sine * uv + amp * np.asarray(noise, np.float32).reshape(-1)
    return np.tanh(s * np.float32(lin_w) + np.float32(lin_b)).astype(np.float32), phase_end


# =========================================================================== weight accounting / extraction
def strip_wrapper_prefix(key: str) -> str:
    """Remove (possibly nested) leading ``_orig_mod.`` / ``module.`` wrappers and inner ``._orig_mod.`` segments."""
    kk = key
    changed = True
    while changed:
        changed = False
        for pre in WRAPPER_PREFIXES:
            if kk.startswith(pre):
                kk = kk[len(pre):]
                changed = True
    return kk.replace("._orig_mod.", ".")


def normalize_state_keys(sd: Mapping[str, Any]) -> Dict[str, Any]:
    """Strip ``_orig_mod.`` / ``module.`` wrappers; raises on collisions (two wrapped copies of one tensor)."""
    out: Dict[str, Any] = {}
    for k, v in sd.items():
        kk = strip_wrapper_prefix(k)
        if kk in out:
            raise ValueError(f"duplicate tensor after stripping wrapper prefixes: {kk!r}")
        out[kk] = v
    return out


class _StateReader:
    """Strict state-dict consumer: every tensor must be read exactly once (``finish()`` raises otherwise)."""

    def __init__(self, sd: Mapping[str, Any]):
        clean: Dict[str, np.ndarray] = {k: _to_np(v) for k, v in normalize_state_keys(sd).items()}
        self.ignored = sorted(k for k in clean if k.startswith(IGNORED_PREFIXES))
        self.sd = {k: v for k, v in clean.items() if not k.startswith(IGNORED_PREFIXES)}
        self.used: set = set()

    def __contains__(self, k: str) -> bool:
        return k in self.sd

    def take(self, key: str) -> np.ndarray:
        if key not in self.sd:
            raise KeyError(f"MVC v6 checkpoint is missing tensor {key!r}")
        if key in self.used:
            raise ValueError(f"tensor {key!r} consumed twice")
        self.used.add(key)
        return np.asarray(self.sd[key], np.float64)

    def weight(self, prefix: str) -> np.ndarray:
        """Dense float64 weight (weight-norm folded) for a Conv / ConvTranspose / Linear ``prefix``."""
        g0, v0 = f"{prefix}.parametrizations.weight.original0", f"{prefix}.parametrizations.weight.original1"
        g1, v1 = f"{prefix}.weight_g", f"{prefix}.weight_v"
        if g0 in self.sd or v0 in self.sd:
            g, v = self.take(g0), self.take(v0)
        elif g1 in self.sd or v1 in self.sd:
            g, v = self.take(g1), self.take(v1)
        else:
            return self.take(f"{prefix}.weight")
        norm = np.sqrt(np.sum(v * v, axis=tuple(range(1, v.ndim)), keepdims=True))
        return g * (v / np.maximum(norm, 1e-30))

    def bias(self, prefix: str) -> np.ndarray:
        return self.take(f"{prefix}.bias")

    def finish(self) -> None:
        left = sorted(set(self.sd) - self.used)
        if left:
            raise ValueError(f"{len(left)} unapplied MVC v6 tensors: {left[:8]}{' ...' if len(left) > 8 else ''}")


def _arr(x: np.ndarray, dt) -> "mx.array":
    return mx.array(np.asarray(x, np.float64).astype(np.float32)).astype(dt)


def _conv_w(w: np.ndarray, dt) -> "mx.array":
    """torch Conv1d ``[Cout, Cin, K]`` -> MLX ``[Cout, K, Cin]``."""
    return _arr(np.transpose(w, (0, 2, 1)), dt)


def _i2c_w(w: np.ndarray, dt) -> "mx.array":
    """torch Conv1d ``[Cout, Cin, K]`` -> im2col matmul ``[K * Cin, Cout]`` (tap-major, matches ``_conv_i2c``)."""
    co, ci, k = w.shape
    return _arr(np.transpose(w, (2, 1, 0)).reshape(k * ci, co), dt)


def _lin_w(w: np.ndarray, dt) -> "mx.array":
    """torch 1x1 Conv1d ``[Cout, Cin, 1]`` / Linear ``[Cout, Cin]`` -> matmul ``[Cin, Cout]``."""
    return _arr(np.asarray(w).reshape(w.shape[0], w.shape[1]).T, dt)


def resolve_speaker_vector(emb_g: np.ndarray, sid: int = 0, g_override: Optional[np.ndarray] = None) -> np.ndarray:
    """float64 ``[GIN]`` speaker vector: ``g_override`` (e.g. ``mean_g`` / medoid / anchor) or ``emb_g[sid]``."""
    emb_g = np.asarray(emb_g, np.float64)
    if emb_g.ndim != 2 or emb_g.shape[1] != GIN:
        raise ValueError(f"emb_g must be [N, {GIN}], got {emb_g.shape}")
    if g_override is not None:
        g = np.asarray(g_override, np.float64).reshape(-1)
        if g.shape != (GIN,):
            raise ValueError(f"g_override must have {GIN} elements, got shape {np.shape(g_override)}")
        if not np.all(np.isfinite(g)):
            raise ValueError("g_override contains non-finite values")
        return g
    if not 0 <= int(sid) < emb_g.shape[0]:
        raise ValueError(f"sid={sid} out of range for emb_g with {emb_g.shape[0]} speakers")
    return emb_g[int(sid)]


def extract_params(sd: Mapping[str, Any], *, sid: int = 0, g_override: Optional[np.ndarray] = None,
                   front_dtype="float32", dec_dtype="float16",
                   mrf_modes: Sequence[str] = DEFAULT_MRF_MODES) -> Tuple[dict, Tuple[float, float], Dict[str, Any]]:
    """Return ``(params, (src_w, src_b), info)``; raises on missing / unexpected / unapplied tensors.

    The speaker vector folded (in float64) into the flow ``in_layers`` biases and ``dec.conv_pre`` bias is
    ``g_override`` when given (any ``[256]`` vector, e.g. ``mean_g`` or a medoid), else ``emb_g[sid]``.
    """
    r = _StateReader(sd)
    fdt, ddt = _dtype(front_dtype), _dtype(dec_dtype)
    g = resolve_speaker_vector(r.take("emb_g.weight"), sid, g_override)  # [256] float64

    # ---------------------------------------------------------------- enc_p
    pe = "enc_p"
    front: Dict[str, Any] = {
        "emb_w": _lin_w(r.weight(f"{pe}.emb_phone"), fdt),
        "emb_b": _arr(r.bias(f"{pe}.emb_phone"), fdt),
        "pitch_emb": _arr(r.take(f"{pe}.emb_pitch.weight"), fdt),
    }
    layers = []
    for i in range(N_LAYERS):
        a = f"{pe}.encoder.attn_layers.{i}"
        qkv_w = np.concatenate([r.weight(f"{a}.conv_{n}").reshape(HIDDEN, HIDDEN) for n in "qkv"], axis=0)
        qkv_b = np.concatenate([r.bias(f"{a}.conv_{n}") for n in "qkv"], axis=0)
        f = f"{pe}.encoder.ffn_layers.{i}"
        layers.append({
            "qkv_w": _arr(qkv_w.T, fdt), "qkv_b": _arr(qkv_b, fdt),
            "o_w": _lin_w(r.weight(f"{a}.conv_o"), fdt), "o_b": _arr(r.bias(f"{a}.conv_o"), fdt),
            "rel_k": _arr(r.take(f"{a}.emb_rel_k")[0], fdt), "rel_v": _arr(r.take(f"{a}.emb_rel_v")[0], fdt),
            "ln1_g": _arr(r.take(f"{pe}.encoder.norm_layers_1.{i}.gamma"), fdt),
            "ln1_b": _arr(r.take(f"{pe}.encoder.norm_layers_1.{i}.beta"), fdt),
            "f1_w": _i2c_w(r.weight(f"{f}.conv_1"), fdt), "f1_b": _arr(r.bias(f"{f}.conv_1"), fdt),
            "f2_w": _i2c_w(r.weight(f"{f}.conv_2"), fdt), "f2_b": _arr(r.bias(f"{f}.conv_2"), fdt),
            "ln2_g": _arr(r.take(f"{pe}.encoder.norm_layers_2.{i}.gamma"), fdt),
            "ln2_b": _arr(r.take(f"{pe}.encoder.norm_layers_2.{i}.beta"), fdt),
        })
    front["layers"] = layers
    front["proj_w"] = _lin_w(r.weight(f"{pe}.proj"), fdt)
    front["proj_b"] = _arr(r.bias(f"{pe}.proj"), fdt)

    # ---------------------------------------------------------------- flow (cond baked into in_layers biases)
    # Reverse pass = [Flip, C3, Flip, C2, Flip, C1, Flip, C0]. With 4 flips the channel order is "flipped" exactly
    # while running C3 and C1, so those read the stored upper half (input channels reversed) and update the stored
    # lower half (output channels reversed); C2 / C0 read the lower half and update the upper one. No data flips.
    flows = []
    for j in reversed(range(N_FLOWS)):
        fp = f"flow.flows.{2 * j}"
        flipped = (N_FLOWS - j) % 2 == 1
        cw = r.weight(f"{fp}.enc.cond_layer").reshape(2 * HIDDEN * FLOW_LAYERS, GIN)
        cond = cw @ g + r.bias(f"{fp}.enc.cond_layer")  # [1152]
        in_w, in_b, rs_w, rs_b = [], [], [], []
        for i in range(FLOW_LAYERS):
            in_w.append(_i2c_w(r.weight(f"{fp}.enc.in_layers.{i}"), fdt))
            in_b.append(_arr(r.bias(f"{fp}.enc.in_layers.{i}") + cond[i * 2 * HIDDEN:(i + 1) * 2 * HIDDEN], fdt))
            rs_w.append(_lin_w(r.weight(f"{fp}.enc.res_skip_layers.{i}"), fdt))
            rs_b.append(_arr(r.bias(f"{fp}.enc.res_skip_layers.{i}"), fdt))
        pre_w = r.weight(f"{fp}.pre")  # [192, 96, 1]
        post_w, post_b = r.weight(f"{fp}.post"), r.bias(f"{fp}.post")  # [96, 192, 1], [96]
        if flipped:
            pre_w = pre_w[:, ::-1]
            post_w, post_b = post_w[::-1], post_b[::-1]
        flows.append({
            "pre_w": _lin_w(pre_w, fdt), "pre_b": _arr(r.bias(f"{fp}.pre"), fdt),
            "in_w": in_w, "in_b": in_b, "rs_w": rs_w, "rs_b": rs_b,
            "post_w": _lin_w(post_w, fdt), "post_b": _arr(post_b, fdt),
        })
    front["flows"] = flows  # in execution order (C3, C2, C1, C0)

    # ---------------------------------------------------------------- dec (cond baked into conv_pre bias)
    dcond = r.weight("dec.cond").reshape(UP_INIT, GIN) @ g + r.bias("dec.cond")
    dec: Dict[str, Any] = {
        "pre_w": _i2c_w(r.weight("dec.conv_pre"), ddt),
        "pre_b": _arr(r.bias("dec.conv_pre") + dcond, ddt),
    }
    src_w = float(r.weight("dec.m_source.l_linear").reshape(()))
    src_b = float(r.bias("dec.m_source.l_linear").reshape(()))
    stages = []
    kmax = max(RB_KERNELS)
    for si, (u, k) in enumerate(zip(UPS, UP_KERNELS)):
        if k != 2 * u or u % 2:
            raise ValueError("polyphase ConvTranspose requires k == 2u with even u")
        wt = r.weight(f"dec.ups.{si}")  # [Cin, Cout, 2u]
        cin, cout, _ = wt.shape
        st: Dict[str, Any] = {
            "up_w": _arr(np.transpose(wt, (0, 2, 1)).reshape(cin, k * cout), ddt),  # [Cin, (q, r, Cout)]
            "up_b": _arr(r.bias(f"dec.ups.{si}"), ddt),
        }
        nw = r.weight(f"dec.noise_convs.{si}")  # [C, 1, ks]
        st["nz_w"] = _arr(nw[:, 0, :].T, ddt) if NOISE_STRIDES[si] > 1 else _arr(nw[:, 0, 0], ddt)
        st["nz_b"] = _arr(r.bias(f"dec.noise_convs.{si}"), ddt)
        branches = []
        for bi, rk in enumerate(RB_KERNELS):
            rp = f"dec.resblocks.{si * len(RB_KERNELS) + bi}"
            branches.append({
                "c1": [(r.weight(f"{rp}.convs1.{di}"), r.bias(f"{rp}.convs1.{di}")) for di in range(len(RB_DILATIONS))],
                "c2": [(r.weight(f"{rp}.convs2.{di}"), r.bias(f"{rp}.convs2.{di}")) for di in range(len(RB_DILATIONS))],
            })
        mode = mrf_modes[si]
        if mode == "grouped":
            mrf = []
            for di in range(len(RB_DILATIONS)):
                entry = {}
                for name in ("c1", "c2"):
                    ws, bs = [], []
                    for bi, rk in enumerate(RB_KERNELS):
                        w, b = branches[bi][name][di]
                        lo = (kmax - rk) // 2
                        ws.append(np.pad(np.transpose(w, (0, 2, 1)), [(0, 0), (lo, kmax - rk - lo), (0, 0)]))
                        bs.append(b)
                    entry[f"{name}_w"] = _arr(np.concatenate(ws, axis=0), ddt)
                    entry[f"{name}_b"] = _arr(np.concatenate(bs, axis=0), ddt)
                mrf.append(entry)
            st["mrf"] = mrf
        elif mode in ("sep", "i2c"):
            cv = _conv_w if mode == "sep" else _i2c_w
            st["rb"] = [{
                "c1_w": [cv(w, ddt) for (w, _b) in br["c1"]], "c1_b": [_arr(b, ddt) for (_w, b) in br["c1"]],
                "c2_w": [cv(w, ddt) for (w, _b) in br["c2"]], "c2_b": [_arr(b, ddt) for (_w, b) in br["c2"]],
            } for br in branches]
        else:
            raise ValueError(f"unknown MRF mode {mode!r}")
        stages.append(st)
    dec["stages"] = stages
    dec["post_w"] = _conv_w(r.weight("dec.conv_post"), mx.float32)  # tail kept in FP32
    r.finish()
    params = {"front": front, "dec": dec}
    mx.eval(params)
    info = {"consumed": len(r.used), "ignored": len(r.ignored), "total": len(r.used) + len(r.ignored)}
    return params, (src_w, src_b), info


# =========================================================================== MLX graph (NLC, batch 1)
def _lrelu(x, slope):
    return mx.maximum(x, x * slope)


def _conv_i2c(x: "mx.array", wm: "mx.array", b: "mx.array", K: int, pad: int, dil: int = 1) -> "mx.array":
    """'same' Conv1d as strided im2col + one matmul (much faster than ``mx.conv1d`` for short, wide inputs)."""
    if K == 1:
        return x @ wm + b
    B, T, C = x.shape
    xp = mx.pad(x, [(0, 0), (pad, pad), (0, 0)])
    tp = T + 2 * pad
    cols = mx.as_strided(xp, (B, T, K, C), (tp * C, C, C * dil, 1)).reshape(B, T, K * C)
    return cols @ wm + b


def _rel_tables(T: int):
    """Constant gather tables for window-10 relative attention on a length-``T`` self-attention."""
    i = np.arange(T)[:, None]
    j = np.arange(T)[None, :]
    rel = j - i
    k_idx = np.clip(rel + WINDOW, 0, 2 * WINDOW).astype(np.int32)  # [T, T] -> rel slot
    k_ok = (np.abs(rel) <= WINDOW)
    r = np.arange(2 * WINDOW + 1)[None, :]
    v_col = i + r - WINDOW  # [T, 21] -> absolute key column
    v_ok = (v_col >= 0) & (v_col < T)
    return (mx.array(k_idx[None, None]), mx.array(k_ok[None, None]),
            mx.array(np.clip(v_col, 0, T - 1).astype(np.int32)[None, None]), mx.array(v_ok[None, None]))


def _enc_p(p: dict, ph: "mx.array", pitch: "mx.array") -> Tuple["mx.array", "mx.array"]:
    """``ph [1, T, 768]``, ``pitch [1, T] int`` -> ``(m, logs)`` each ``[1, T, 192]`` (float32)."""
    dt = p["emb_w"].dtype
    x = ph.astype(dt) @ p["emb_w"] + p["emb_b"] + p["pitch_emb"][pitch]
    x = _lrelu(x * math.sqrt(HIDDEN), LRELU_SLOPE)
    B, T, _ = x.shape
    kc = HIDDEN // N_HEADS
    k_idx, k_ok, v_col, v_ok = _rel_tables(T)
    scale = 1.0 / math.sqrt(kc)
    for ly in p["layers"]:
        qkv = x @ ly["qkv_w"] + ly["qkv_b"]
        q, k, v = (qkv[..., n * HIDDEN:(n + 1) * HIDDEN].reshape(B, T, N_HEADS, kc).transpose(0, 2, 1, 3)
                   for n in range(3))
        q = q * scale
        scores = (q @ k.transpose(0, 1, 3, 2)).astype(mx.float32)  # [B, H, T, T]
        rk = (q @ ly["rel_k"].T).astype(mx.float32)  # [B, H, T, 21]
        rk = mx.take_along_axis(rk, mx.broadcast_to(k_idx, scores.shape), axis=-1)
        scores = scores + mx.where(k_ok, rk, 0.0)
        pa = mx.softmax(scores, axis=-1)
        out = (pa.astype(dt) @ v).astype(mx.float32)
        pr = mx.take_along_axis(pa, mx.broadcast_to(v_col, (B, N_HEADS, T, 2 * WINDOW + 1)), axis=-1)
        pr = mx.where(v_ok, pr, 0.0)
        out = out + (pr.astype(dt) @ ly["rel_v"]).astype(mx.float32)
        y = out.astype(dt).transpose(0, 2, 1, 3).reshape(B, T, HIDDEN) @ ly["o_w"] + ly["o_b"]
        x = mx.fast.layer_norm((x + y).astype(mx.float32), ly["ln1_g"].astype(mx.float32),
                               ly["ln1_b"].astype(mx.float32), 1e-5).astype(dt)
        h = mx.maximum(_conv_i2c(x, ly["f1_w"], ly["f1_b"], ENC_KERNEL, ENC_KERNEL // 2), 0.0)
        h = _conv_i2c(h, ly["f2_w"], ly["f2_b"], ENC_KERNEL, ENC_KERNEL // 2)
        x = mx.fast.layer_norm((x + h).astype(mx.float32), ly["ln2_g"].astype(mx.float32),
                               ly["ln2_b"].astype(mx.float32), 1e-5).astype(dt)
    stats = (x @ p["proj_w"] + p["proj_b"]).astype(mx.float32)
    return stats[..., :INTER], stats[..., INTER:]


def _flow_reverse(p: dict, z: "mx.array") -> "mx.array":
    """``ResidualCouplingBlock(..., reverse=True)`` on ``[1, T, 192]`` (float32 in / out)."""
    dt = p["flows"][0]["pre_w"].dtype
    half = INTER // 2
    x = z.astype(dt)
    halves = [x[..., :half], x[..., half:]]  # stored (unflipped) lower / upper halves
    for n, fl in enumerate(p["flows"]):  # execution order C3, C2, C1, C0 (flip folded into weights)
        src, dst = (1, 0) if n % 2 == 0 else (0, 1)
        h = halves[src] @ fl["pre_w"] + fl["pre_b"]
        out = None
        for i in range(FLOW_LAYERS):
            xin = _conv_i2c(h, fl["in_w"][i], fl["in_b"][i], FLOW_KERNEL, FLOW_KERNEL // 2)
            acts = mx.tanh(xin[..., :HIDDEN]) * mx.sigmoid(xin[..., HIDDEN:])
            rs = acts @ fl["rs_w"][i] + fl["rs_b"][i]
            if i < FLOW_LAYERS - 1:
                h = h + rs[..., :HIDDEN]
                skip = rs[..., HIDDEN:]
            else:
                skip = rs
            out = skip if out is None else out + skip
        halves[dst] = halves[dst] - (out @ fl["post_w"] + fl["post_b"])
    return mx.concatenate(halves, axis=-1).astype(mx.float32)


def _conv_transpose_poly(x: "mx.array", w: "mx.array", b: "mx.array", u: int) -> "mx.array":
    """Exact ``ConvTranspose1d(k=2u, stride=u, padding=u//2)``: ``[1, T, Cin] -> [1, T*u, Cout]``."""
    B, T, _ = x.shape
    cout = b.shape[0]
    a = (x @ w).reshape(B, T, 2, u, cout)
    z = mx.zeros((B, 1, u, cout), dtype=a.dtype)
    y = mx.concatenate([a[:, :, 0], z], axis=1) + mx.concatenate([z, a[:, :, 1]], axis=1)  # [B, T+1, u, C]
    p = u // 2
    return y.reshape(B, (T + 1) * u, cout)[:, p:p + T * u] + b


def _noise_conv(har_pad: "mx.array", off: int, L: int, s: int, w: "mx.array", b: "mx.array") -> "mx.array":
    """``Conv1d(1, C, 2s, stride s, pad s/2)`` outputs ``[off, off + L)`` from ``har`` padded by ``s/2`` per side."""
    if s == 1:
        return har_pad[:, off:off + L, None] * w + b
    seg = har_pad[:, off * s:(off + L) * s + s].reshape(har_pad.shape[0], L + 1, s)
    win = mx.concatenate([seg[:, :-1], seg[:, 1:]], axis=-1)  # [B, L, 2s]
    return win @ w + b


def _mrf(st: dict, x: "mx.array") -> "mx.array":
    nb = len(RB_KERNELS)
    if "mrf" in st:
        kh = max(RB_KERNELS) // 2
        xr = mx.concatenate([x] * nb, axis=-1)
        for dil, ly in zip(RB_DILATIONS, st["mrf"]):
            xt = mx.conv1d(_lrelu(xr, LRELU_SLOPE), ly["c1_w"], padding=kh * dil, dilation=dil, groups=nb) + ly["c1_b"]
            xt = mx.conv1d(_lrelu(xt, LRELU_SLOPE), ly["c2_w"], padding=kh, groups=nb) + ly["c2_b"]
            xr = xr + xt
        B, T, _ = xr.shape
        return xr.reshape(B, T, nb, -1).sum(axis=2) * (1.0 / nb)
    acc = None
    i2c = st["rb"][0]["c1_w"][0].ndim == 2
    for rb, rk in zip(st["rb"], RB_KERNELS):
        h = x
        for di, dil in enumerate(RB_DILATIONS):
            if i2c:
                xt = _conv_i2c(_lrelu(h, LRELU_SLOPE), rb["c1_w"][di], rb["c1_b"][di], rk, (rk // 2) * dil, dil)
                xt = _conv_i2c(_lrelu(xt, LRELU_SLOPE), rb["c2_w"][di], rb["c2_b"][di], rk, rk // 2)
            else:
                xt = mx.conv1d(_lrelu(h, LRELU_SLOPE), rb["c1_w"][di], padding=(rk // 2) * dil, dilation=dil) + rb["c1_b"][di]
                xt = mx.conv1d(_lrelu(xt, LRELU_SLOPE), rb["c2_w"][di], padding=rk // 2) + rb["c2_b"][di]
            h = h + xt
        acc = h if acc is None else acc + h
    return acc * (1.0 / nb)


def _dec(p: dict, z: "mx.array", har: "mx.array", crop: Optional[Tuple[int, int]] = None,
         probe: Optional[List["mx.array"]] = None) -> Tuple["mx.array", int]:
    """``z [1, Td, 192]``, ``har [1, Td*480]`` -> ``(y [1, N], off)``; ``y[:, i]`` is window sample ``off + i``.

    ``crop=(a, b)`` (window samples) crops stages 1-3 to ``[a, b)`` + receptive-field margins (exact on ``[a, b)``).
    ``probe`` (eager diagnostics only) collects the peak ``|activation|`` after ``conv_pre`` and every stage.
    """
    dt = p["pre_w"].dtype
    x = _conv_i2c(z.astype(dt), p["pre_w"], p["pre_b"], 7, 3)
    if probe is not None:
        probe.append(mx.abs(x).max())
    har = har.astype(dt)
    rate, off = 1, 0  # samples per frame / window offset (current-rate samples) of x[:, 0]
    for si, st in enumerate(p["stages"]):
        u = UPS[si]
        if crop is not None and si in CROP_MARGIN_OUT:
            a, b = crop
            m = -(-CROP_MARGIN_OUT[si] * rate // HOP_48K)
            lo = max(off, a * rate // HOP_48K - m)
            hi = min(off + x.shape[1], -(-b * rate // HOP_48K) + m)
            if lo > off or hi < off + x.shape[1]:
                x = x[:, lo - off:hi - off]
                off = lo
        x = _conv_transpose_poly(_lrelu(x, LRELU_SLOPE), st["up_w"], st["up_b"], u)
        rate *= u
        off *= u
        s = NOISE_STRIDES[si]
        hp = har if s == 1 else mx.pad(har, [(0, 0), (s // 2, s // 2)])
        x = x + _noise_conv(hp, off, x.shape[1], s, st["nz_w"], st["nz_b"])
        if probe is not None:
            probe.append(mx.abs(x).max())
        x = _mrf(st, x)
        if probe is not None:
            probe.append(mx.abs(x).max())
    x = _lrelu(x.astype(mx.float32), POST_SLOPE)
    y = mx.tanh(mx.conv1d(x, p["post_w"], padding=3))
    return y[..., 0], off


# =========================================================================== runtime
class MVCV6Vits48MLX:
    """MVC v6 48 kHz VITS (enc_p + flow + 512ch NSF-HiFiGAN) on Apple Silicon MLX with ContPhase streaming."""

    def __init__(self, raw_state: Optional[Mapping[str, Any]], *, sid: int = 0,
                 g_override: Optional[np.ndarray] = None, dtype: str = "float16",
                 front_dtype: Optional[str] = "float32", compile_model: bool = True, past_ms: float = 600.0,
                 dec_left_frames: int = 8, mrf_modes: Sequence[str] = DEFAULT_MRF_MODES, noise_seed: int = 1234,
                 voice_name: str = "base", crop_stages: bool = True, z_scale: float = Z_SCALE,
                 prefolded: Optional[Tuple[dict, Tuple[float, float]]] = None):
        """``raw_state``: PyTorch state dict (folded here with ``sid`` / ``g_override``), or ``None`` together with
        ``prefolded=(params, src_lin)`` (e.g. parsed back from an exported ``.safetensors``)."""
        if mx is None:
            raise ImportError("mlx is required for MVCV6Vits48MLX")
        self.z_scale = float(z_scale)
        self.dtype = _dtype(dtype)
        self.front_dtype = _dtype(front_dtype) if front_dtype is not None else self.dtype
        self.compile_model = bool(compile_model)
        self.mrf_modes = tuple(mrf_modes)
        if len(self.mrf_modes) != len(UPS):
            raise ValueError(f"mrf_modes needs {len(UPS)} entries")
        self.crop_stages = bool(crop_stages)
        self.past_frames = max(0, int(round(float(past_ms) / 10.0)))
        self.dec_left_frames = max(0, int(dec_left_frames))
        self.noise_seed = int(noise_seed)
        self._fns: Dict[tuple, Any] = {}
        self._voices: Dict[str, Tuple[dict, Tuple[float, float]]] = {}
        if prefolded is not None:
            if raw_state is not None:
                raise ValueError("pass either raw_state or prefolded, not both")
            params, src = prefolded
            info = {"prefolded": True}
        else:
            if raw_state is None:
                raise ValueError("raw_state is required when prefolded is not given")
            params, src, info = extract_params(raw_state, sid=sid, g_override=g_override, front_dtype=self.front_dtype,
                                               dec_dtype=self.dtype, mrf_modes=self.mrf_modes)
        self.weight_info = info
        self._voices[voice_name] = (params, src)
        self.params, self.src_lin = params, src
        self.active_voice = voice_name
        self.reset()

    # ------------------------------------------------------------------ construction / voices
    @staticmethod
    def load_state(ckpt_path: "str | Path | Mapping[str, Any]") -> Mapping[str, Any]:
        if isinstance(ckpt_path, Mapping):
            ck = ckpt_path
        else:
            import torch

            ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        arch = ck.get("arch") if isinstance(ck, Mapping) else None
        if arch is not None and arch != "mvc_v6_vits48":
            raise ValueError(f"expected arch 'mvc_v6_vits48', got {arch!r}")
        for key in ("model", "weight", "state_dict"):
            if isinstance(ck.get(key), Mapping):
                return ck[key]
        return ck

    @classmethod
    def from_checkpoint(cls, ckpt_path: "str | Path", **kwargs) -> "MVCV6Vits48MLX":
        return cls(cls.load_state(ckpt_path), **kwargs)

    def preload_voice(self, name: str, ckpt_path: "str | Path | Mapping[str, Any]", *, sid: int = 0,
                      g_override: Optional[np.ndarray] = None) -> None:
        params, src, _ = extract_params(self.load_state(ckpt_path), sid=sid, g_override=g_override,
                                        front_dtype=self.front_dtype, dec_dtype=self.dtype, mrf_modes=self.mrf_modes)
        self._voices[name] = (params, src)

    def switch_voice(self, name: str) -> None:
        if name not in self._voices:
            raise KeyError(f"Unknown MVC v6 voice {name!r}; loaded: {sorted(self._voices)}")
        self.params, self.src_lin = self._voices[name]
        self.active_voice = name

    @property
    def voices(self) -> List[str]:
        return sorted(self._voices)

    def reset(self) -> None:
        self._hist_ph = np.zeros((0, EMB_DIM), np.float32)
        self._hist_f0 = np.zeros((0,), np.float32)  # f0_rvc of committed frames
        self._hist_uv = np.zeros((0,), np.float32)
        self._hist_zn = np.zeros((0, INTER), np.float32)
        self._hist_har = np.zeros((0,), np.float32)
        self._phase = 0.0
        self._frame_idx = 0
        self._tail: Optional["mx.array"] = None

    # ------------------------------------------------------------------ sub-graphs (parity / diagnostics)
    def _maybe_compile(self, key, fn):
        f = self._fns.get(key)
        if f is None:
            f = mx.compile(fn) if self.compile_model else fn
            self._fns[key] = f
        return f

    @staticmethod
    def _prep_inputs(ph, f0, uv) -> Tuple[np.ndarray, np.ndarray]:
        ph = np.asarray(ph, np.float32).reshape(-1, EMB_DIM)
        f0r = rvc_f0(np.asarray(f0).reshape(-1), np.asarray(uv).reshape(-1))
        if f0r.shape[0] != ph.shape[0]:
            raise ValueError(f"ph has {ph.shape[0]} frames but f0 has {f0r.shape[0]}")
        return ph, f0r

    def enc_p(self, ph, f0, uv) -> Tuple["mx.array", "mx.array"]:
        ph, f0r = self._prep_inputs(ph, f0, uv)
        return _enc_p(self.params["front"], mx.array(ph[None]), mx.array(f0_to_coarse_np(f0r)[None]))

    def flow_reverse(self, z_p) -> "mx.array":
        return _flow_reverse(self.params["front"], mx.array(np.asarray(z_p, np.float32).reshape(1, -1, INTER)))

    def har_source(self, f0_rvc, har_noise=None) -> np.ndarray:
        f0_rvc = np.asarray(f0_rvc, np.float32).reshape(-1)
        n = f0_rvc.shape[0] * HOP_48K
        nz = sample_noise(self.noise_seed, 0, n) if har_noise is None else np.asarray(har_noise, np.float32).reshape(-1)
        return har_source_torchlike(f0_rvc, nz, *self.src_lin)

    def dec(self, z, f0_rvc, har_noise=None) -> "mx.array":
        har = self.har_source(f0_rvc, har_noise)
        y, _ = _dec(self.params["dec"], mx.array(np.asarray(z, np.float32).reshape(1, -1, INTER)), mx.array(har[None]))
        return y

    # ------------------------------------------------------------------ offline
    def _noise_nlc(self, noise, T: int) -> np.ndarray:
        if noise is None:
            return frame_noise(self.noise_seed, 0, T)
        n = _to_np(noise).astype(np.float32)
        if n.ndim == 3:  # torch layout [1, 192, T]
            return n[0].T.copy()
        return n.reshape(T, INTER)

    def forward(self, ph, f0, uv, *, noise=None, har_noise=None, z_scale: Optional[float] = None) -> "mx.array":
        """Full-utterance ``Synthesizer.infer``: ``ph [T, 768]`` / ``f0, uv [T]`` -> ``[1, T * 480]`` float32.

        ``noise``: ``[1, 192, T]`` (torch ``randn_like(m_p)`` layout) or ``[T, 192]``; ``har_noise``: ``[T*480]`` or
        ``[1, T*480, 1]``. ``None`` -> the same keyed deterministic draws the streamer uses. ``z_scale`` overrides the
        instance latent-noise scale for this call (``None`` -> ``self.z_scale``).
        """
        zs = self.z_scale if z_scale is None else float(z_scale)
        ph, f0r = self._prep_inputs(ph, f0, uv)
        T = ph.shape[0]
        zn = self._noise_nlc(noise, T)
        har = self.har_source(f0r, None if har_noise is None else _to_np(har_noise))
        fn = self._maybe_compile(("fwd", T, zs), self._make_forward_graph(zs))
        return fn(self.params, mx.array(ph[None]), mx.array(f0_to_coarse_np(f0r)[None]), mx.array(zn[None]),
                  mx.array(har[None]))

    @staticmethod
    def _make_forward_graph(z_scale: float):
        def _forward_graph(p, ph, pitch, zn, har):
            m, logs = _enc_p(p["front"], ph, pitch)
            z_p = m + mx.exp(logs) * zn * z_scale
            z = _flow_reverse(p["front"], z_p)
            y, _ = _dec(p["dec"], z, har)
            return y

        return _forward_graph

    # ------------------------------------------------------------------ streaming
    def _get_step_fn(self, hist: int, skip_h: int, fresh: int, look: int, xf: int, do_xf: bool, z_scale: float):
        key = ("step", hist, skip_h, fresh, look, xf, do_xf, self.crop_stages, z_scale)
        fn = self._fns.get(key)
        if fn is not None:
            return fn
        a = (hist - skip_h) * HOP_48K
        b = a + fresh * HOP_48K
        crop = (a, b + xf) if self.crop_stages else None

        def _fn(p, ph, pitch, zn, har, prev_tail, xw):
            m, logs = _enc_p(p["front"], ph, pitch)
            z_p = m + mx.exp(logs) * zn * z_scale
            z = _flow_reverse(p["front"], z_p)
            y, off = _dec(p["dec"], z[:, skip_h:], har, crop=crop)
            out = y[:, a - off:b - off]
            tail = y[:, b - off:b - off + xf] if xf else mx.zeros((1, 0), mx.float32)
            if do_xf:
                out = mx.concatenate([out[:, :xf] * xw + prev_tail * (1.0 - xw), out[:, xf:]], axis=1)
            return out, tail

        fn = mx.compile(_fn) if self.compile_model else _fn
        self._fns[key] = fn
        return fn

    def warmup(self, fresh_frames: int = 2, lookahead_frames: int = 6, crossfade_ms: float = 5.0) -> float:
        """Trace / compile every history-length variant of ``step`` (stream start-up), then ``reset()``.

        Returns the elapsed seconds. Compiled graphs are cached per ``(hist, F, L)`` and shared by all voices.
        """
        t0 = time.perf_counter()
        n = int(fresh_frames) + int(lookahead_frames)
        ph = np.zeros((n, EMB_DIM), np.float32)
        f0 = np.full((n,), 200.0, np.float32)
        uv = np.ones((n,), np.float32)
        self.reset()
        for _ in range(self.past_frames // max(1, int(fresh_frames)) + 3):
            mx.eval(self.step(ph, f0, uv, lookahead_frames=lookahead_frames, crossfade_ms=crossfade_ms))
        self.reset()
        return time.perf_counter() - t0

    def step(self, ph_chunk, f0_chunk, uv_chunk, lookahead_frames: int = 6, crossfade_ms: float = 5.0,
             z_scale: Optional[float] = None) -> "mx.array":
        """``F + L`` frames in (``ph [F+L, 768]``, ``f0 / uv [F+L]``) -> ``[1, F * 480]`` float32 out.

        Only the first ``F`` frames are committed (history, phase, frame counter); the ``L`` lookahead frames are
        rendered and their first ``crossfade_ms`` kept as the seam tail for the next call. ``z_scale`` overrides
        ``self.z_scale`` for this chunk (keep it constant within a stream: history frames are re-synthesised).
        """
        zs = self.z_scale if z_scale is None else float(z_scale)
        ph, f0r = self._prep_inputs(ph_chunk, f0_chunk, uv_chunk)
        uv = (f0r > 0).astype(np.float32)
        look = int(lookahead_frames)
        n = ph.shape[0]
        fresh = n - look
        if fresh < 1 or look < 0:
            raise ValueError(f"step(): need F + L frames with F >= 1 (got {n} frames, L={look})")
        hist = self._hist_ph.shape[0]
        skip_h = max(0, hist - self.dec_left_frames)
        xf = min(int(round(crossfade_ms * SR_48K / 1000.0)), look * HOP_48K) if look > 0 else 0
        do_xf = bool(xf > 0 and self._tail is not None and int(self._tail.shape[1]) == xf)

        t0 = self._frame_idx
        zn_new = frame_noise(self.noise_seed, t0, n)
        hn = sample_noise(self.noise_seed, t0 * HOP_48K, n * HOP_48K)
        har_new, phase_c = har_source_contphase(f0r, hn, self._phase, *self.src_lin, commit_samples=fresh * HOP_48K)
        dec_hist = hist - skip_h
        har_win = np.concatenate([self._hist_har[self._hist_har.shape[0] - dec_hist * HOP_48K:], har_new])

        ph_win = np.concatenate([self._hist_ph, ph], axis=0)
        f0_win = np.concatenate([self._hist_f0, f0r], axis=0)
        zn_win = np.concatenate([self._hist_zn, zn_new], axis=0)
        if do_xf:
            xw = mx.array(((np.arange(xf, dtype=np.float32) + 0.5) / xf)[None])
            prev_tail = self._tail
        else:
            xw = mx.zeros((1, 0), mx.float32)
            prev_tail = mx.zeros((1, 0), mx.float32)
        fn = self._get_step_fn(hist, skip_h, fresh, look, xf, do_xf, zs)
        out, tail = fn(self.params, mx.array(ph_win[None]), mx.array(f0_to_coarse_np(f0_win)[None]),
                       mx.array(zn_win[None]), mx.array(har_win[None]), prev_tail, xw)

        # ---- commit F frames
        pf = self.past_frames
        nf = fresh * HOP_48K
        self._hist_ph = ph_win[:hist + fresh][-pf:] if pf else ph_win[:0]
        self._hist_f0 = f0_win[:hist + fresh][-pf:] if pf else f0_win[:0]
        self._hist_uv = np.concatenate([self._hist_uv, uv[:fresh]])[-pf:] if pf else uv[:0]
        self._hist_zn = zn_win[:hist + fresh][-pf:] if pf else zn_win[:0]
        keep = min(pf, self.dec_left_frames) * HOP_48K
        self._hist_har = np.concatenate([self._hist_har, har_new[:nf]])[-keep:] if keep else har_new[:0]
        self._phase = phase_c
        self._frame_idx += fresh
        self._tail = tail if xf > 0 else None
        return out
