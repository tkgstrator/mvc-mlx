"""Apple Silicon MLX runtime for MVC v5 ``Wavehax-48k`` (``neon_vc.mvc_wavehax48.Wavehax48k``).

* Exact FP32 port (FP16 compute for the 1D / 2D ConvNeXt stacks with ``dtype="float16"``); the harmonic prior,
  the unitary Hann STFT (``mx.fft.rfft``) and the iSTFT (``mx.fft.irfft`` + overlap-add + window-envelope
  normalisation, i.e. ``torch.istft(center=True, normalized=True, length=T*480)``) always run in FP32.
* Folded linear algebra (identical maths): ``stem_2d``'s 48 conditioning columns are folded into ``freq_lift``
  (64 coarse bins), the bilinear 64 -> 961 frequency lift is a constant ``[961, 64]`` matrix applied after the
  fold, the 4 constant ``freq_pos`` channels + stem bias are a precomputed ``[961, 48]`` map, every speaker FiLM is
  folded into its block's LayerNorm affine, and LoRA adapters are merged into dense weights per voice.
* ``forward(phone, f0, uv)``: offline synthesis (matches the PyTorch eval forward to < 1e-4 MAE in FP32).
* ``step(ph_chunk, f0_chunk, uv_chunk, lookahead_frames=4)``: stateful streaming. Phase-continuous float64
  phase accumulator (``_phase``), seam-exact f0 / uv up-sampling (``_last_f0`` / ``_last_uv``), committed
  prior history (+960 samples so the left STFT frames see real samples), a bounded past window
  (``past_ms``), exact in-window overlap-add iSTFT and an equal-gain (sin^2) crossfade into the previous
  chunk's look-ahead tail. With ``past_ms >= 250`` and ``lookahead_frames >= 26`` (the full receptive field)
  the stream equals the offline output; at the real-time setting (100 ms / 4 frames) it is click-free.
* ``preload_voice(name, ckpt)`` / ``switch_voice(name)`` for ``mode='full'`` and ``mode='lora'`` voices.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

try:
    import mlx.core as mx
except Exception:  # noqa: BLE001
    mx = None  # type: ignore[assignment]

from neon_vc.mvc_large48_mlx import _upsample_f0_uv_48k

SR_48K = 48000
HOP_48K = 480
N_FFT_48K = 1920
N_BINS_48K = 961
_HALF = N_FFT_48K // 2  # 960


def _to_np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float32)


def _dtype(name: str):
    return {"float32": mx.float32, "fp32": mx.float32, "float16": mx.float16, "fp16": mx.float16,
            "bfloat16": mx.bfloat16, "bf16": mx.bfloat16}[name]


@dataclass
class Wavehax48MLXConfig:
    arch: str = "wavehax48"
    num_speakers: int = 1
    spk_dim: int = 256
    in_dim: int = 768
    sr: int = SR_48K
    hop: int = HOP_48K
    n_fft: int = N_FFT_48K
    nh: int = 64
    cond_h: int = 512
    ctx_blocks: int = 4
    c_2d: int = 48
    f_coarse: int = 64
    blocks_2d: int = 8
    k_f: int = 9
    k_t: int = 3
    mult_2d: int = 3
    noise_v: float = 0.0003
    noise_uv: float = 0.008
    prior_scale_init: float = 0.1

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Wavehax48MLXConfig":
        return cls(**{k: v for k, v in dict(d).items() if k in cls.__dataclass_fields__})

    def __post_init__(self):
        if (self.sr, self.hop, self.n_fft) != (SR_48K, HOP_48K, N_FFT_48K):
            raise ValueError("Wavehax48MLX supports sr=48000, hop=480, n_fft=1920 only")


# ===================================================================================== numpy helpers
def bilinear_matrix(n_in: int, n_out: int) -> np.ndarray:
    """``[n_out, n_in]`` matrix of ``F.interpolate(mode='bilinear'|'linear', align_corners=False)`` on one axis."""
    m = np.zeros((n_out, n_in), np.float64)
    scale = n_in / n_out
    for d in range(n_out):
        src = max((d + 0.5) * scale - 0.5, 0.0)
        i0 = int(math.floor(src))
        i1 = i0 + 1 if i0 < n_in - 1 else i0
        l1 = src - i0
        m[d, i0] += 1.0 - l1
        m[d, i1] += l1
    return m


def freq_pos_np(n_bins: int) -> np.ndarray:
    f = np.linspace(0.0, 1.0, n_bins, dtype=np.float32).astype(np.float64)
    return np.stack([f, np.sin(np.pi * f), np.cos(np.pi * f), np.sin(2.0 * np.pi * f)], axis=0)  # [4, F]


def hann_periodic(n: int) -> np.ndarray:
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)).astype(np.float64)


def istft_envelope(n_frames: int) -> np.ndarray:
    """``OLA(window^2)`` over ``n_frames`` centred frames, trimmed to ``[960, 960 + n_frames*480)``."""
    w2 = hann_periodic(N_FFT_48K) ** 2
    buf = np.zeros((n_frames + 3) * HOP_48K, np.float64)
    for f in range(n_frames):
        buf[f * HOP_48K: f * HOP_48K + N_FFT_48K] += w2
    return buf[_HALF: _HALF + n_frames * HOP_48K].astype(np.float32)


def _lora_delta(A: np.ndarray, B: np.ndarray, alpha: float) -> np.ndarray:
    """Dense delta of LoRAConv1d (``A [r, in, K], B [out, r, 1]``) / LoRALinear / LoRAConv2d1x1 (``A [r, in], B [out, r]``)."""
    A64, B64 = A.astype(np.float64), B.astype(np.float64)
    r = A64.shape[0]
    scale = float(alpha) / float(r)
    if A64.ndim == 3:
        return scale * np.einsum("or,rik->oik", B64[:, :, 0], A64)
    return scale * (B64 @ A64)


# ===================================================================================== parameter extraction
def extract_wavehax_params(sd: Mapping[str, np.ndarray], cfg: Wavehax48MLXConfig, spk_emb: np.ndarray, dt,
                           lora_sd: Optional[Mapping[str, np.ndarray]] = None,
                           lora_alpha: float = 64.0) -> dict:
    """MLX parameter pytree (arrays only) for one voice, with LoRA merged and FiLM / stem folds applied."""
    lora_sd = lora_sd or {}
    sd = {k.replace(".base.", "."): v for k, v in sd.items()}

    def W(prefix: str) -> np.ndarray:
        w = np.asarray(sd[f"{prefix}.weight"], np.float64)
        a, b = lora_sd.get(f"{prefix}.A"), lora_sd.get(f"{prefix}.B")
        if a is not None and b is not None:
            w = w + _lora_delta(np.asarray(a), np.asarray(b), lora_alpha).reshape(w.shape)
        return w

    def get(key: str) -> np.ndarray:
        v = lora_sd.get(key)
        return np.asarray(sd[key] if v is None else v, np.float64)

    def arr(x: np.ndarray, d=None) -> "mx.array":
        return mx.array(np.ascontiguousarray(x, dtype=np.float32)).astype(d if d is not None else dt)

    C, nb, fc = cfg.c_2d, N_BINS_48K, cfg.f_coarse
    e = np.asarray(spk_emb, np.float64).reshape(-1)
    p: Dict[str, Any] = {}

    p["in_w"] = arr(np.transpose(W("in_proj"), (0, 2, 1)))          # [H, 7, in+2]
    p["in_b"] = arr(get("in_proj.bias") + (e @ get("cond_pre.weight").T + get("cond_pre.bias")))
    ctx = []
    for i in range(cfg.ctx_blocks):
        q = f"ctx.{i}"
        ctx.append({
            "dw_w": arr(np.transpose(get(f"{q}.dw.weight"), (0, 2, 1))),   # [H, 7, 1]
            "dw_b": arr(get(f"{q}.dw.bias")),
            "ln_w": arr(get(f"{q}.norm.weight")), "ln_b": arr(get(f"{q}.norm.bias")),
            "pw1_w": arr(W(f"{q}.pw1").T), "pw1_b": arr(get(f"{q}.pw1.bias")),
            "pw2_w": arr(W(f"{q}.pw2").T), "pw2_b": arr(get(f"{q}.pw2.bias")),
            "gamma": arr(get(f"{q}.gamma")),
        })
    p["ctx"] = ctx

    # ---- freq_lift (+ stem cond columns) folded; output ordered (f_coarse, C) so it reshapes to [.., fc, C]
    w_lift = W("freq_lift")[:, :, 0].reshape(C, fc, cfg.cond_h)              # [Cin2d, fc, H]
    b_lift = get("freq_lift.bias").reshape(C, fc)
    w_stem = W("stem_2d").reshape(C, C + 7)
    b_stem = get("stem_2d.bias")
    w_c = w_stem[:, :C]                                                       # [C_out, C_in]
    w_fold = np.einsum("oc,cfh->foh", w_c, w_lift).reshape(fc * C, cfg.cond_h)
    b_fold = np.einsum("oc,cf->fo", w_c, b_lift).reshape(fc * C)
    p["lift_w"] = arr(w_fold.T)                                               # [H, fc*C]
    p["lift_b"] = arr(b_fold)
    p["interp"] = arr(bilinear_matrix(fc, nb), mx.float32 if dt == mx.float32 else dt)  # [961, fc]
    pos = freq_pos_np(nb)                                                     # [4, F]
    p["pos_bias"] = arr((w_stem[:, C + 3:] @ pos).T + b_stem[None, :])        # [F, C]
    p["prior_w"] = arr(w_stem[:, C: C + 3].T)                                 # [3, C]

    blocks = []
    for i in range(cfg.blocks_2d):
        q = f"blocks.{i}"
        gb = e @ get(f"films.{i}.weight").T + get(f"films.{i}.bias")
        g, b = gb[:C], gb[C:]
        ln_w, ln_b = get(f"{q}.norm.weight"), get(f"{q}.norm.bias")
        blocks.append({
            "dw_w": arr(np.transpose(get(f"{q}.dw.weight"), (0, 2, 3, 1))),     # [C, kf, kt, 1]
            "dw_b": arr(get(f"{q}.dw.bias")),
            "ln_w": arr(ln_w * (1.0 + g)), "ln_b": arr(ln_b * (1.0 + g) + b),
            "pw1_w": arr(W(f"{q}.pw1").T), "pw1_b": arr(get(f"{q}.pw1.bias")),
            "pw2_w": arr(W(f"{q}.pw2").T), "pw2_b": arr(get(f"{q}.pw2.bias")),
            "gamma": arr(get(f"{q}.gamma")),
        })
    p["blocks"] = blocks
    p["head_ln_w"] = arr(get("head_norm.weight"))
    p["head_ln_b"] = arr(get("head_norm.bias"))
    p["out_w"] = arr(W("out_proj").reshape(2, C).T, mx.float32)               # [C, 2]
    p["out_b"] = arr(get("out_proj.bias"), mx.float32)
    p["prior_scale"] = arr(get("prior_scale").reshape(1, nb, 1), mx.float32)
    mx.eval(p)
    return p


# ===================================================================================== MLX graph pieces
def _gelu(x: "mx.array") -> "mx.array":
    return 0.5 * x * (1.0 + mx.erf(x * float(1.0 / math.sqrt(2.0))))


def _stft_frames(x_pad: "mx.array", n_frames: int, win: "mx.array") -> Tuple["mx.array", "mx.array"]:
    """``x_pad [B, (N+4)*480]`` (already centred-padded) -> unitary Hann STFT ``(re, im)`` each ``[B, 961, N]``."""
    B = x_pad.shape[0]
    blk = x_pad[:, : (n_frames + 4) * HOP_48K].reshape(B, n_frames + 4, HOP_48K)
    fr = mx.concatenate([blk[:, k: k + n_frames] for k in range(4)], axis=-1)       # [B, N, 1920]
    spec = mx.fft.rfft(fr * win, axis=-1) * float(1.0 / math.sqrt(N_FFT_48K))       # [B, N, 961]
    return mx.real(spec).transpose(0, 2, 1), mx.imag(spec).transpose(0, 2, 1)


def _istft(y_re: "mx.array", y_im: "mx.array", win: "mx.array", inv_env: "mx.array",
           f_start: int = 0, n_total: Optional[int] = None) -> "mx.array":
    """``(re, im) [B, 961, M]`` = frames ``f_start .. f_start+M-1`` of an ``n_total``-frame window ->
    ``torch.istft(center=True, normalized=True, length=n_total*480)`` samples ``[q0, n_total*480)`` where
    ``q0 = 0`` for ``f_start == 0`` (exact offline iSTFT) else ``(f_start + 1) * 480`` (first sample covered by
    all 4 overlapping frames). ``inv_env`` is ``1 / OLA(win^2)`` of the full ``n_total``-frame window.
    """
    B, _, M = y_re.shape
    n_total = f_start + M if n_total is None else n_total
    z = (y_re + 1j * y_im).transpose(0, 2, 1)                                         # [B, M, 961]
    fr = mx.fft.irfft(z, n=N_FFT_48K, axis=-1) * (win * float(math.sqrt(N_FFT_48K)))  # [B, M, 1920]
    fr = fr.reshape(B, M, 4, HOP_48K)
    acc = None
    for k in range(4):
        part = mx.pad(fr[:, :, k, :], [(0, 0), (k, 3 - k), (0, 0)])                  # [B, M+3, 480]
        acc = part if acc is None else acc + part
    flat = acc.reshape(B, (M + 3) * HOP_48K)
    q0 = 0 if f_start == 0 else (f_start + 1) * HOP_48K
    b0 = q0 - f_start * HOP_48K + _HALF
    y = flat[:, b0: b0 + n_total * HOP_48K - q0]
    return y * inv_env[:, q0:]


def _dw_conv2d_taps(x: "mx.array", w: "mx.array", b: "mx.array", pad_f: int, pad_t_l: int, pad_t_r: int,
                    ) -> "mx.array":
    """Depthwise conv2d on NHWC ``x [B, F, T, C]`` as a (compile-fused) sum of shifted taps; ``w [C, kf, kt, 1]``.

    Time padding is asymmetric (``pad_t_l`` may be 0 for the left-cropped streaming graph)."""
    _, nf, nt, _ = x.shape
    kf, kt = int(w.shape[1]), int(w.shape[2])
    xp = mx.pad(x, [(0, 0), (pad_f, pad_f), (pad_t_l, pad_t_r), (0, 0)])
    t_out = nt + pad_t_l + pad_t_r - kt + 1
    acc = None
    for i in range(kf):
        for j in range(kt):
            t = xp[:, i: i + nf, j: j + t_out, :] * w[:, i, j, 0]
            acc = t if acc is None else acc + t
    return acc + b


def _reflect_pad(x: "mx.array", left: int, right: int) -> "mx.array":
    parts = []
    if left > 0:
        parts.append(x[:, 1: left + 1][:, ::-1])
    parts.append(x)
    if right > 0:
        parts.append(x[:, -right - 1: -1][:, ::-1])
    return mx.concatenate(parts, axis=1)


class Wavehax48MLX:
    """MLX Wavehax-48k vocoder: offline ``forward`` + stateful streaming ``step`` + voice switching."""

    def __init__(self, raw_state: Mapping[str, Any], cfg: Wavehax48MLXConfig | Mapping[str, Any], *,
                 spk_emb: Optional[np.ndarray] = None, dtype: str = "float16", compile_model: bool = True,
                 past_ms: float = 100.0, dw_impl: str = "taps", crop: bool = True):
        if mx is None:
            raise ImportError("mlx is required for Wavehax48MLX")
        if not isinstance(cfg, Wavehax48MLXConfig):
            cfg = Wavehax48MLXConfig.from_dict(cfg)
        self.cfg = cfg
        self.raw_state = {k.replace(".base.", "."): _to_np(v) for k, v in raw_state.items()}
        self.dtype = _dtype(dtype)
        self.compile_model = bool(compile_model)
        self.dw_impl = str(dw_impl)
        self.crop = bool(crop)
        self.past_frames = max(2, int(round(past_ms / 10.0)))
        self._fns: Dict[tuple, Any] = {}
        self._env_cache: Dict[int, "mx.array"] = {}
        self._win = mx.array(hann_periodic(N_FFT_48K).astype(np.float32))
        h = np.arange(1, cfg.nh + 1, dtype=np.float32)
        self._h_idx = mx.array(h)
        self._amp = float(0.1 / math.sqrt(cfg.nh))
        emb = _to_np(spk_emb) if spk_emb is not None else self.raw_state["spk_emb.weight"][0]
        self._voices: Dict[str, dict] = {}
        self._voices["base"] = extract_wavehax_params(self.raw_state, cfg, emb, self.dtype)
        self.params = self._voices["base"]
        self.active_voice = "base"
        self.reset()

    # ------------------------------------------------------------------ loading / voices
    @classmethod
    def from_checkpoint(cls, ckpt_path: str | Path, *, spk_id: int = 0, dtype: str = "float16",
                        compile_model: bool = True, past_ms: float = 100.0) -> "Wavehax48MLX":
        import torch

        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = ck.get("ema", ck.get("gen", ck))
        emb = ck.get("spk_emb")
        if emb is None:
            emb = _to_np(sd["spk_emb.weight"])[int(spk_id)]
        return cls(sd, ck["config"], spk_emb=emb, dtype=dtype, compile_model=compile_model, past_ms=past_ms)

    def preload_voice(self, name: str, voice_ckpt: str | Path | Mapping[str, Any]) -> None:
        """``mode='full'`` (dense ``ema`` / ``gen`` state + ``spk_emb``) or ``mode='lora'`` (``state_dict`` of
        ``*.A`` / ``*.B`` / ``cond_pre.*`` / ``films.*`` + ``spk_emb``, ``lora_alpha``) voice checkpoints."""
        if isinstance(voice_ckpt, Mapping):
            ck = dict(voice_ckpt)
        else:
            import torch

            ck = torch.load(str(voice_ckpt), map_location="cpu", weights_only=False)
        mode = ck.get("mode", "lora")
        if mode == "full":
            sd = {k: _to_np(v) for k, v in ck.get("ema", ck.get("gen", {})).items()}
            emb = _to_np(ck["spk_emb"]) if ck.get("spk_emb") is not None else sd["spk_emb.weight"][0]
            self._voices[name] = extract_wavehax_params(sd, self.cfg, emb, self.dtype)
        elif mode == "lora":
            lsd = {k: _to_np(v) for k, v in ck["state_dict"].items()}
            alpha = float(ck.get("lora_alpha", ck.get("lora_r", 64)))
            self._voices[name] = extract_wavehax_params(self.raw_state, self.cfg, _to_np(ck["spk_emb"]),
                                                        self.dtype, lora_sd=lsd, lora_alpha=alpha)
        else:
            raise ValueError(f"unknown voice mode {mode!r}")

    def switch_voice(self, name: str) -> None:
        if name not in self._voices:
            raise KeyError(f"Unknown Wavehax-48k voice {name!r}; loaded: {sorted(self._voices)}")
        self.params = self._voices[name]
        self.active_voice = name

    # ------------------------------------------------------------------ state
    def reset(self, seed: int = 2026) -> None:
        self._rng = np.random.default_rng(int(seed))
        self._frames = 0
        self._phase = 0.0
        self._last_f0: Optional[float] = None
        self._last_uv: Optional[float] = None
        self._hist_phone = np.zeros((0, self.cfg.in_dim), np.float32)
        self._hist_f0 = np.zeros((0,), np.float32)
        self._hist_uv = np.zeros((0,), np.float32)
        self._hist_prior = mx.zeros((1, 0), mx.float32)
        self._noise_pending = np.zeros((0,), np.float32)
        self._tail: Optional["mx.array"] = None

    def _noise(self, n: int) -> np.ndarray:
        need = n - self._noise_pending.shape[0]
        if need > 0:
            self._noise_pending = np.concatenate(
                (self._noise_pending, self._rng.standard_normal(need, dtype=np.float32)))
        return self._noise_pending[:n]

    def _inv_env(self, n_frames: int) -> "mx.array":
        e = self._env_cache.get(n_frames)
        if e is None:
            e = mx.array((1.0 / istft_envelope(n_frames)).astype(np.float32))[None]
            self._env_cache[n_frames] = e
        return e

    # ------------------------------------------------------------------ graph
    def _prior_wave(self, frac: "mx.array", f0_up: "mx.array", uv_up: "mx.array", noise: "mx.array"):
        """MLX harmonic prior (FP32): ``frac`` = base phase mod 1 (float64-accumulated on the host)."""
        ang = frac[..., None] * self._h_idx
        ang = ang - mx.floor(ang)
        freqs = f0_up[..., None] * self._h_idx
        mask = mx.clip((self.cfg.sr * 0.458 - freqs) / 2500.0, 0.0, 1.0)
        harm = mx.sum(mx.sin((2.0 * math.pi) * ang) * mask, axis=-1) * self._amp
        std = uv_up * self.cfg.noise_v + (1.0 - uv_up) * self.cfg.noise_uv
        return harm * uv_up + noise * std

    def _core(self, p: dict, phone, f0, uv, prior_pad, inv_env, out_start: int = 0) -> "mx.array":
        """``phone [B,N,in]``, ``f0/uv [B,N]``, centred-padded prior ``[B,(N+4)*480]`` -> FP32 samples.

        ``out_start == 0``: the full ``[B, N*480]`` offline output. ``out_start > 0`` (streaming): only frames
        ``>= out_start`` are produced by the 2D stack (each block is cropped on the left to exactly what the
        next one needs -- identical values), and the result is window samples ``[(out_start+1)*480, N*480)``.
        """
        cfg, dt = self.cfg, self.dtype
        B, N = f0.shape
        C = cfg.c_2d
        pad_f, pad_t = cfg.k_f // 2, cfg.k_t // 2
        nblk = len(p["blocks"])
        s0 = max(0, out_start - pad_t * nblk)
        p_re, p_im = _stft_frames(prior_pad, N, self._win)                       # [B, F, N] fp32
        p_re, p_im = p_re[:, :, s0:], p_im[:, :, s0:]
        p_mag = mx.log1p(mx.sqrt(p_re * p_re + p_im * p_im))

        f0f, uvf = f0.astype(mx.float32), uv.astype(mx.float32)
        f0n = (mx.log(mx.maximum(f0f, 50.0)) - 5.4) * uvf
        x = mx.concatenate([phone.astype(mx.float32), f0n[..., None], uvf[..., None]], axis=-1).astype(dt)
        x = mx.conv1d(x, p["in_w"], padding=3) + p["in_b"]
        for blk in p["ctx"]:
            h = mx.conv1d(x, blk["dw_w"], padding=3, groups=cfg.cond_h) + blk["dw_b"]
            h = mx.fast.layer_norm(h, blk["ln_w"], blk["ln_b"], 1e-5)
            h = _gelu(h @ blk["pw1_w"] + blk["pw1_b"]) @ blk["pw2_w"] + blk["pw2_b"]
            x = x + blk["gamma"] * h
        x = x[:, s0:]
        n2 = N - s0

        lift = (x @ p["lift_w"] + p["lift_b"]).reshape(B, n2, cfg.f_coarse, C)   # [B, n2, fc, C]
        cond = (p["interp"] @ lift).transpose(0, 2, 1, 3)                        # [B, F, n2, C]
        pw = p["prior_w"]
        h = (cond + p["pos_bias"][None, :, None, :]
             + p_re.astype(dt)[..., None] * pw[0] + p_im.astype(dt)[..., None] * pw[1]
             + p_mag.astype(dt)[..., None] * pw[2])                              # NHWC [B, F, n2, C]
        a = s0
        for i, blk in enumerate(p["blocks"]):
            o = max(0, out_start - pad_t * (nblk - 1 - i))
            shrink = o - a
            if self.dw_impl == "grouped" and shrink == 0:
                r = mx.conv2d(h, blk["dw_w"], padding=(pad_f, pad_t), groups=C) + blk["dw_b"]
            else:
                r = _dw_conv2d_taps(h, blk["dw_w"], blk["dw_b"], pad_f, pad_t - shrink, pad_t)
            r = mx.fast.layer_norm(r, blk["ln_w"], blk["ln_b"], 1e-5)
            r = _gelu(r @ blk["pw1_w"] + blk["pw1_b"]) @ blk["pw2_w"] + blk["pw2_b"]
            h = h[:, :, shrink:] + blk["gamma"] * r
            a = o
        h = h[:, :, out_start - a:]                     # a == out_start whenever there is >= 1 block
        p_re, p_im = p_re[:, :, out_start - s0:], p_im[:, :, out_start - s0:]
        h = mx.fast.layer_norm(h, p["head_ln_w"], p["head_ln_b"], 1e-5).astype(mx.float32)
        res = h @ p["out_w"] + p["out_b"]                                        # [B, F, M, 2]
        s = p["prior_scale"]
        y_re = s * p_re + res[..., 0]
        y_im = s * p_im + res[..., 1]
        return mx.tanh(_istft(y_re, y_im, self._win, inv_env, f_start=out_start, n_total=N))

    # ------------------------------------------------------------------ host-side prior inputs
    def _prior_inputs(self, f0: np.ndarray, uv: np.ndarray, n_out: int, phase0: float, committed: int,
                      last_f0: Optional[float], last_uv: Optional[float]):
        f_up, uv_up = _upsample_f0_uv_48k(f0, uv, n_out, committed, last_f0, uv_linear=True, last_uv=last_uv)
        rad = np.cumsum(f_up.astype(np.float64) / self.cfg.sr) + phase0
        return np.mod(rad, 1.0).astype(np.float32), rad, f_up, uv_up

    # ------------------------------------------------------------------ offline
    def forward(self, phone, f0, uv, noise: Optional[np.ndarray] = None, phase0: float = 0.0) -> "mx.array":
        """Offline synthesis: ``phone [B, T, in]``, ``f0 / uv [B, T]`` -> ``[B, T*480]`` (``noise`` ``[B, T*480]``)."""
        ph = np.asarray(phone, np.float32)
        f0_np, uv_np = np.asarray(f0, np.float32), np.asarray(uv, np.float32)
        if ph.ndim == 2:
            ph, f0_np, uv_np = ph[None], f0_np[None], uv_np[None]
        B, T = f0_np.shape
        n = T * HOP_48K
        fr, fu, uu = [], [], []
        for i in range(B):
            frac, _, f_up, uv_up = self._prior_inputs(f0_np[i], uv_np[i], n, phase0, 0, None, None)
            fr.append(frac), fu.append(f_up), uu.append(uv_up)
        if noise is None:
            noise = np.stack([np.random.default_rng(2026 + i).standard_normal(n, dtype=np.float32) for i in range(B)])
        noise = np.asarray(noise, np.float32).reshape(B, n)

        key = ("fwd", B, T)
        fn = self._fns.get(key)
        if fn is None:
            def _fn(p, phone_, f0_, uv_, frac_, fu_, uu_, nz_, inv_env_):
                prior = self._prior_wave(frac_, fu_, uu_, nz_)
                return self._core(p, phone_, f0_, uv_, _reflect_pad(prior, _HALF, _HALF), inv_env_)

            fn = mx.compile(_fn) if self.compile_model else _fn
            self._fns[key] = fn
        return fn(self.params, mx.array(ph), mx.array(f0_np), mx.array(uv_np), mx.array(np.stack(fr)),
                  mx.array(np.stack(fu)), mx.array(np.stack(uu)), mx.array(noise), self._inv_env(T))

    # ------------------------------------------------------------------ streaming
    def _get_step_fn(self, hist: int, fresh: int, look: int, extra: int, xf: int, do_xf: bool):
        key = ("step", hist, fresh, look, extra, xf, do_xf)
        fn = self._fns.get(key)
        if fn is not None:
            return fn
        a, b = hist * HOP_48K, (hist + fresh) * HOP_48K
        # frames >= hist-1 reach the emitted samples; the 2D stack / iSTFT start there (exact, see _core)
        out_start = hist - 1 if (self.crop and hist >= 2) else 0
        q0 = (out_start + 1) * HOP_48K if out_start > 0 else 0

        def _fn(p, phone, f0, uv, hist_prior, frac, fu, uu, nz, prev_tail, xw, inv_env):
            new_prior = self._prior_wave(frac, fu, uu, nz)                         # [1, (F+L)*480]
            prior = mx.concatenate([hist_prior, new_prior], axis=1)                # [1, extra + N*480]
            if extra >= _HALF:
                prior_pad = _reflect_pad(prior, 0, _HALF)
            else:
                prior_pad = _reflect_pad(prior, _HALF, _HALF)
            y = self._core(p, phone, f0, uv, prior_pad, inv_env, out_start=out_start)
            out = y[:, a - q0: b - q0]
            tail = y[:, b - q0: b - q0 + xf] if xf else mx.zeros((1, 0), mx.float32)
            if do_xf:
                out = mx.concatenate([out[:, :xf] * xw + prev_tail * (1.0 - xw), out[:, xf:]], axis=1)
            return out, tail, new_prior[:, : fresh * HOP_48K]

        fn = mx.compile(_fn) if self.compile_model else _fn
        self._fns[key] = fn
        return fn

    def step(self, ph_chunk, f0_chunk, uv_chunk, lookahead_frames: int = 4,
             crossfade_ms: float = 5.0) -> "mx.array":
        """Stream ``F`` fresh + ``L`` look-ahead frames -> exactly ``[1, F*480]`` samples @ 48 kHz."""
        cfg = self.cfg
        ph = np.asarray(ph_chunk, np.float32).reshape(-1, cfg.in_dim)
        f0 = np.asarray(f0_chunk, np.float32).reshape(-1)
        uv = np.asarray(uv_chunk, np.float32).reshape(-1)
        look = int(lookahead_frames)
        n = ph.shape[0]
        fresh = n - look
        if fresh < 1 or look < 0:
            raise ValueError(f"step(): need F+L frames with F >= 1 (got n={n}, L={look})")
        hist = self._hist_f0.shape[0]
        hp_len = int(self._hist_prior.shape[1])
        extra = _HALF if hp_len >= hist * HOP_48K + _HALF else 0
        xf = min(int(round(crossfade_ms * cfg.sr / 1000.0)), look * HOP_48K) if look > 0 else 0
        do_xf = bool(xf > 0 and self._tail is not None and int(self._tail.shape[1]) == xf)

        frac, rad, f_up, uv_up = self._prior_inputs(f0, uv, n * HOP_48K, self._phase, self._frames,
                                                    self._last_f0, self._last_uv)
        nz = self._noise(n * HOP_48K)
        hist_prior = self._hist_prior[:, hp_len - (hist * HOP_48K + extra):] if (hist * HOP_48K + extra) > 0 \
            else mx.zeros((1, 0), mx.float32)
        if xf:
            t = (np.arange(xf, dtype=np.float64) + 0.5) / xf
            xw = mx.array(np.sin(0.5 * np.pi * t).astype(np.float32) ** 2)[None]
        else:
            xw = mx.zeros((1, 0), mx.float32)
        prev_tail = self._tail if do_xf else mx.zeros((1, 0), mx.float32)
        fn = self._get_step_fn(hist, fresh, look, extra, xf, do_xf)
        out, tail, prior_fresh = fn(
            self.params,
            mx.array(np.concatenate([self._hist_phone, ph], axis=0)[None]),
            mx.array(np.concatenate([self._hist_f0, f0])[None]),
            mx.array(np.concatenate([self._hist_uv, uv])[None]),
            hist_prior, mx.array(frac[None]), mx.array(f_up[None]), mx.array(uv_up[None]), mx.array(nz[None]),
            prev_tail, xw, self._inv_env(hist + n),
        )

        # ---- commit the fresh frames
        k = fresh * HOP_48K
        self._frames += fresh
        self._phase = float(np.mod(rad[k - 1], 1.0))
        self._last_f0, self._last_uv = float(f0[fresh - 1]), float(uv[fresh - 1])
        self._noise_pending = self._noise_pending[k:]
        P = self.past_frames
        self._hist_phone = np.concatenate([self._hist_phone, ph[:fresh]], axis=0)[-P:]
        self._hist_f0 = np.concatenate([self._hist_f0, f0[:fresh]])[-P:]
        self._hist_uv = np.concatenate([self._hist_uv, uv[:fresh]])[-P:]
        keep = P * HOP_48K + _HALF
        hp = mx.concatenate([self._hist_prior, prior_fresh], axis=1)
        self._hist_prior = hp[:, max(0, int(hp.shape[1]) - keep):]
        self._tail = tail if xf else None
        return out
