"""Apple Silicon MLX runtime for MVC v5 ``NSF-HiFiGAN-48k`` (Resize+Conv1d, pure LeakyReLU, flat NSF source).

Direct, torch-free (at import) port of ``neon_vc.mvc_nsfhifi48.NSFHiFiGAN48k``:

* ``F.interpolate(scale_factor=u, mode="linear", align_corners=False)`` is reproduced exactly (polyphase
  ``x + |c_p| * (neighbour - x)`` with replicate edges, ``c_p = (p + 0.5) / u - 0.5``) followed by a stride-1 Conv1d.
* ``SourceModuleHnNSF48k`` runs in NumPy (float64 continuous phase accumulator, float32 everything else, like
  PyTorch) — both ``f0`` and ``uv`` use PyTorch's float32 linear-interpolation arithmetic.
* Voices: ``preload_voice(name, path)`` accepts ``mode == "full"`` (dedicated checkpoint) or ``mode == "lora"``
  (Large-LoRA ``A`` / ``B`` folded algebraically into the dense weights, per-voice ``cond_pre`` / ``films``
  pre-projected from the speaker embedding), ``switch_voice(name)`` swaps the parameter pytree (same shapes ->
  no recompilation).
* ``step(ph, f0, uv, lookahead_frames=4)`` is a stateful overlap-save streamer (history ``past_ms``, continuous
  phase ``_phase`` / ``_last_f0`` / ``_last_uv``, RF-cropped high-rate stages, cosine cross-fade of the
  right-context-corrected seam) that emits exactly ``480 * fresh`` samples per call.

Receptive field (frames @ 100 Hz): ConvNeXt ctx = 3 + 4 * 3 = +-15; stage 0 MRF (k=11, 60 samples @ 8/frame) = 7.5;
stage 1 ~ 1.4; stages 2-3 < 0.5  =>  ~ +-24 frames. ``past_ms = 100`` / ``lookahead = 4`` is therefore a deliberate
latency / quality trade-off: the tails beyond it carry very little energy (the tests quantify the error).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

try:
    import mlx.core as mx
except Exception:  # noqa: BLE001
    mx = None  # type: ignore[assignment]

SR_48K = 48000
HOP_48K = 480
LRELU_SLOPE = 0.1
POST_SLOPE = 0.01
RB_DILATIONS: Tuple[int, ...] = (1, 3, 5)
#: frames kept around the target region before each high-rate stage (stage index -> margin in 10 ms frames)
STAGE_MARGINS: Dict[int, int] = {1: 3, 2: 2, 3: 1}


# ===================================================================================== helpers
def _to_np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float32)


def _dtype(name: str):
    return {
        "float32": mx.float32, "fp32": mx.float32,
        "float16": mx.float16, "fp16": mx.float16,
        "bfloat16": mx.bfloat16, "bf16": mx.bfloat16,
    }[name]


def _resolve_weight_norm(sd: Mapping[str, np.ndarray], prefix: str) -> np.ndarray:
    """PyTorch ``parametrizations.weight_norm`` (``original0 = g``, ``original1 = v``) or a dense ``weight``."""
    g_key = f"{prefix}.parametrizations.weight.original0"
    v_key = f"{prefix}.parametrizations.weight.original1"
    if g_key in sd and v_key in sd:
        g = np.asarray(sd[g_key], np.float64)
        v = np.asarray(sd[v_key], np.float64)
        dims = tuple(range(1, v.ndim))
        norm = np.sqrt(np.maximum(np.sum(v * v, axis=dims, keepdims=True), 1e-12))
        return (g * (v / norm)).astype(np.float32)
    return np.asarray(sd[f"{prefix}.weight"], np.float32)


def _merge_lora_weight(dense_w: np.ndarray, A: np.ndarray, B: np.ndarray, scale: float) -> np.ndarray:
    """Fold ``LoRAConv1d`` (``A [r, Cin, K]``, ``B [Cout, r, 1]``) into a dense ``[Cout, Cin, K]`` Conv1d weight."""
    dw = np.einsum("or,rik->oik", np.asarray(B, np.float64)[:, :, 0], np.asarray(A, np.float64))
    return (np.asarray(dense_w, np.float64) + float(scale) * dw).astype(np.float32)


def _f32_linear_resample(x: np.ndarray, n_out: int, scale_factor: int, last: Optional[float]) -> np.ndarray:
    """PyTorch CPU ``F.interpolate(mode='linear', align_corners=False, scale_factor)`` arithmetic in float32.

    ``last`` (the last *committed* frame of the previous chunk) is prepended when streaming so the seam is
    interpolated against the true neighbour instead of being clamped.
    """
    x = np.asarray(x, np.float32)
    scale = np.float32(1.0) / np.float32(scale_factor)
    src = scale * (np.arange(n_out, dtype=np.float32) + np.float32(0.5)) - np.float32(0.5)
    if last is not None:
        xe = np.concatenate((np.asarray([last], np.float32), x))
        src = src + np.float32(1.0)  # xe index = frame index + 1 (src >= 0.5 -> never negative)
    else:
        xe = x
        src = np.maximum(src, np.float32(0.0))
    i0 = np.floor(src).astype(np.int64)
    lam1 = (src - i0.astype(np.float32)).astype(np.float32)
    i0 = np.minimum(i0, xe.shape[0] - 1)
    i1 = np.minimum(i0 + (i0 < xe.shape[0] - 1), xe.shape[0] - 1)
    return ((np.float32(1.0) - lam1) * xe[i0] + lam1 * xe[i1]).astype(np.float32)


def upsample_f0_uv_48k(f0: np.ndarray, uv: np.ndarray, n_out: int, committed_frames: int,
                       last_f0: Optional[float], last_uv: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """``[F]`` 100 Hz ``f0`` / ``uv`` -> ``[n_out]`` 48 kHz, both linear; ``uv`` clamped to [0, 1]."""
    use_last = committed_frames > 0
    f_up = _f32_linear_resample(f0, n_out, HOP_48K, last_f0 if use_last and last_f0 is not None else None)
    u_up = _f32_linear_resample(uv, n_out, HOP_48K, last_uv if use_last and last_uv is not None else None)
    return f_up, np.clip(u_up, 0.0, 1.0).astype(np.float32)


def excitation_nsf_np(f0_up: np.ndarray, uv_up: np.ndarray, phase0: float, noise: np.ndarray,
                      merge_w: np.ndarray, merge_b: float, nh: int = 16, amp: float = 0.1,
                      noise_v: float = 0.002, noise_uv: float = 0.008,
                      end_index: Optional[int] = None) -> Tuple[np.ndarray, float]:
    """NumPy ``SourceModuleHnNSF48k`` (flat harmonics, taper, float64 phase). Returns ``(src [n], end_phase)``.

    ``end_phase`` is the (mod 1) phase after sample ``end_index - 1`` (default: the last sample) — the committed
    phase of a streaming chunk whose tail is look-ahead only.
    """
    rad = np.cumsum(f0_up.astype(np.float64) / SR_48K) + phase0
    e = rad.size if end_index is None else int(end_index)
    phase_end = float(rad[e - 1] % 1.0) if e > 0 else float(phase0)
    h_idx = np.arange(1, nh + 1, dtype=np.float32)
    freqs = f0_up[:, None].astype(np.float32) * h_idx[None, :]
    mask = np.clip((np.float32(SR_48K * 0.458) - freqs) / np.float32(2500.0), 0.0, 1.0).astype(np.float32)
    angles = np.mod(rad[:, None] * h_idx.astype(np.float64)[None, :], 1.0).astype(np.float32)
    sines = np.sin(np.float32(2.0 * np.pi) * angles).astype(np.float32)
    sines = sines * np.float32(amp) * mask * uv_up[:, None].astype(np.float32)
    noise_std = (uv_up * np.float32(noise_v) + (np.float32(1.0) - uv_up) * np.float32(noise_uv)).astype(np.float32)
    sines = sines + noise.astype(np.float32) * noise_std[:, None]
    out = np.tanh(sines @ np.asarray(merge_w, np.float32) + np.float32(merge_b)).astype(np.float32)
    return out, phase_end


# ===================================================================================== MLX ops (NLC layout)
def _lrelu(x: "mx.array", slope: float) -> "mx.array":
    return mx.maximum(x, x * slope)  # exact for 0 < slope < 1


def _resize_linear(x: "mx.array", u: int) -> "mx.array":
    """Exact ``F.interpolate(x, scale_factor=u, mode='linear', align_corners=False)`` on ``[B, T, C]``."""
    if u == 1:
        return x
    B, T, C = x.shape
    left = mx.concatenate([x[:, :1], x[:, :-1]], axis=1)
    right = mx.concatenate([x[:, 1:], x[:, -1:]], axis=1)
    c = (np.arange(u, dtype=np.float64) + 0.5) / u - 0.5
    use_left = mx.array((c < 0).reshape(1, 1, u, 1))
    a = mx.array(np.abs(c).astype(np.float32).reshape(1, 1, u, 1)).astype(x.dtype)
    xe = x[:, :, None, :]
    nb = mx.where(use_left, left[:, :, None, :], right[:, :, None, :])
    return (xe + a * (nb - xe)).reshape(B, T * u, C)


def _conv(x: "mx.array", w: "mx.array", b: "mx.array", pad: int, dil: int = 1, stride: int = 1, groups: int = 1):
    return mx.conv1d(x, w, stride=stride, padding=pad, dilation=dil, groups=groups) + b


def _gelu(x: "mx.array") -> "mx.array":
    return 0.5 * x * (1.0 + mx.erf(x * float(1.0 / math.sqrt(2.0))))


# ===================================================================================== config / params
@dataclass
class NSFHiFi48MLXConfig:
    arch: str = "nsfhifi48"
    num_speakers: int = 1
    spk_dim: int = 256
    in_dim: int = 768
    h: int = 512
    ctx_blocks: int = 4
    ups: Tuple[int, ...] = (8, 6, 5, 2)
    up_kernels: Tuple[int, ...] = (9, 9, 7, 5)
    resblock_kernels: Tuple[int, ...] = (3, 7, 11)
    sr: int = SR_48K
    hop: int = HOP_48K
    nh: int = 16
    noise_v: float = 0.002
    noise_uv: float = 0.008
    amp: float = 0.1

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "NSFHiFi48MLXConfig":
        dd = dict(d)
        for k in ("ups", "up_kernels", "resblock_kernels"):
            if k in dd:
                dd[k] = tuple(int(v) for v in dd[k])
        return cls(**{k: v for k, v in dd.items() if k in cls.__dataclass_fields__})


def _fused_mrf_params(conv_w, bias, cfg: "NSFHiFi48MLXConfig", si: int, dt) -> list:
    """Fuse the parallel ``resblock_kernels`` branches of stage ``si`` into ONE grouped conv per layer.

    Branch ``r`` (kernel ``k_r``) is zero-padded (centred) to ``k_max`` taps. With dilation ``d`` and padding
    ``(k_max // 2) * d`` the zero taps never contribute, so the result equals the three separate convs, but an
    MRF layer is a single ``groups = n_branches`` conv over ``[B, T, n * ch]`` (3x fewer kernel launches).
    """
    kmax = max(cfg.resblock_kernels)
    layers = []
    for di in range(len(RB_DILATIONS)):
        entry = {}
        for name in ("c1", "c2"):
            ws, bs = [], []
            for ri, rk in enumerate(cfg.resblock_kernels):
                bp = f"resblocks.{si}.{ri}.{name}.{di}"
                w = conv_w(bp)  # [Cout, K, Cin] (MLX layout)
                lo = (kmax - rk) // 2
                ws.append(mx.pad(w, [(0, 0), (lo, kmax - rk - lo), (0, 0)]))
                bs.append(bias(bp))
            entry[f"{name}_w"] = mx.concatenate(ws, axis=0)  # [n * ch, kmax, ch]
            entry[f"{name}_b"] = mx.concatenate(bs, axis=0)
        layers.append(entry)
    return layers


def _extract_params(sd: Mapping[str, np.ndarray], cfg: NSFHiFi48MLXConfig, spk_emb: np.ndarray, dt,
                    lora_sd: Optional[Mapping[str, np.ndarray]] = None, lora_scale: float = 1.0):
    """MLX parameter pytree (arrays only, NLC conv layouts) with optional folded Large-LoRA.

    Returns ``(params, (merge_w, merge_b))``. ``cond_pre`` / ``films`` are projected from ``spk_emb`` once.
    """
    lora_sd = lora_sd or {}

    def conv_w(prefix: str) -> "mx.array":
        w = _resolve_weight_norm(sd, prefix)
        if f"{prefix}.A" in lora_sd and f"{prefix}.B" in lora_sd:
            w = _merge_lora_weight(w, lora_sd[f"{prefix}.A"], lora_sd[f"{prefix}.B"], lora_scale)
        return mx.array(np.transpose(w, (0, 2, 1))).astype(dt)  # [Cout, Cin, K] -> [Cout, K, Cin]

    def bias(prefix: str) -> "mx.array":
        return mx.array(np.asarray(sd[f"{prefix}.bias"], np.float32)).astype(dt)

    e = np.asarray(spk_emb, np.float32).reshape(-1)

    def lin(prefix: str) -> Tuple[np.ndarray, np.ndarray]:
        w = np.asarray(lora_sd.get(f"{prefix}.weight", sd[f"{prefix}.weight"]), np.float32)
        b = np.asarray(lora_sd.get(f"{prefix}.bias", sd[f"{prefix}.bias"]), np.float32)
        return w, b

    cw, cb = lin("cond_pre")
    cond = mx.array((e @ cw.T + cb).reshape(1, 1, -1)).astype(dt)

    ctx = []
    for i in range(cfg.ctx_blocks):
        p = f"ctx.{i}"
        ctx.append({
            "dw_w": mx.array(np.transpose(np.asarray(sd[f"{p}.dw.weight"], np.float32), (0, 2, 1))).astype(dt),
            "dw_b": mx.array(np.asarray(sd[f"{p}.dw.bias"], np.float32)).astype(dt),
            "ln_w": mx.array(np.asarray(sd[f"{p}.norm.weight"], np.float32)).astype(dt),
            "ln_b": mx.array(np.asarray(sd[f"{p}.norm.bias"], np.float32)).astype(dt),
            "pw1_w": mx.array(np.asarray(sd[f"{p}.pw1.weight"], np.float32).T).astype(dt),
            "pw1_b": mx.array(np.asarray(sd[f"{p}.pw1.bias"], np.float32)).astype(dt),
            "pw2_w": mx.array(np.asarray(sd[f"{p}.pw2.weight"], np.float32).T).astype(dt),
            "pw2_b": mx.array(np.asarray(sd[f"{p}.pw2.bias"], np.float32)).astype(dt),
            "gamma": mx.array(np.asarray(sd[f"{p}.gamma"], np.float32).reshape(1, 1, -1)).astype(dt),
        })

    stages = []
    for si in range(len(cfg.ups)):
        fw, fb = lin(f"films.{si}")
        g, b_f = np.split(e @ fw.T + fb, 2)
        rbs = _fused_mrf_params(conv_w, bias, cfg, si, dt)
        stages.append({
            "up_w": conv_w(f"ups.{si}.conv"), "up_b": bias(f"ups.{si}.conv"),
            "src_w": conv_w(f"src_convs.{si}"), "src_b": bias(f"src_convs.{si}"),
            "film_g": mx.array((1.0 + g).reshape(1, 1, -1)).astype(dt),
            "film_b": mx.array(b_f.reshape(1, 1, -1)).astype(dt),
            "mrf": rbs,
        })
    params = {
        "in_w": conv_w("in_proj"), "in_b": bias("in_proj"), "cond": cond, "ctx": ctx, "stages": stages,
        "post_w": conv_w("post"), "post_b": bias("post"),
    }
    mx.eval(params)
    merge_w = np.asarray(sd["source.merge.weight"], np.float32).reshape(-1)
    merge_b = float(np.asarray(sd["source.merge.bias"], np.float32).reshape(()))
    return params, (merge_w, merge_b)


# ===================================================================================== runtime
class NSFHiFi48MLX:
    """Apple Silicon MLX 48 kHz streaming vocoder for ``NSFHiFiGAN48k`` (base / full / LoRA voices)."""

    def __init__(self, raw_state: Mapping[str, np.ndarray], cfg: NSFHiFi48MLXConfig, *,
                 spk_emb: Optional[np.ndarray] = None, dtype: str = "float16", compile_model: bool = True,
                 past_ms: float = 100.0):
        if mx is None:
            raise ImportError("mlx is required for NSFHiFi48MLX")
        self.raw_state = {k: _to_np(v) for k, v in raw_state.items()}
        mw = self.raw_state.get("source.merge.weight")
        if mw is not None and int(mw.size) != int(cfg.nh):
            cfg = replace(cfg, nh=int(mw.size))
        self.cfg = cfg
        self.dtype = _dtype(dtype)
        self.compile_model = bool(compile_model)
        self.past_frames = max(4, int(round(past_ms / 10.0)))
        self._voices: Dict[str, Tuple[dict, Tuple[np.ndarray, float]]] = {}
        self._fns: Dict[tuple, Any] = {}
        default_emb = _to_np(spk_emb) if spk_emb is not None else self.raw_state["spk_emb.weight"][0]
        self.params, (self.merge_w, self.merge_b) = _extract_params(self.raw_state, cfg, default_emb, self.dtype)
        self.active_voice = "base"
        self._voices["base"] = (self.params, (self.merge_w, self.merge_b))
        self.reset()

    # ------------------------------------------------------------------ construction / voices
    @classmethod
    def from_checkpoint(cls, ckpt_path: "str | Path", *, dtype: str = "float16", compile_model: bool = True,
                        past_ms: float = 100.0) -> "NSFHiFi48MLX":
        import torch

        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        cfg = NSFHiFi48MLXConfig.from_dict(ck["config"])
        sd = ck.get("ema", ck.get("gen", ck))
        return cls(sd, cfg, spk_emb=ck.get("spk_emb"), dtype=dtype, compile_model=compile_model, past_ms=past_ms)

    def preload_voice(self, name: str, voice_ckpt: "str | Path | Mapping[str, Any]") -> None:
        """``mode == 'full'`` (dedicated ema/gen state) or ``'lora'`` (``state_dict`` of ``A`` / ``B`` + cond/films)."""
        if isinstance(voice_ckpt, Mapping):
            ck = dict(voice_ckpt)
        else:
            import torch

            ck = torch.load(str(voice_ckpt), map_location="cpu", weights_only=False)
        mode = ck.get("mode", "lora")
        emb = _to_np(ck["spk_emb"])
        if mode == "full":
            sd = {k: _to_np(v) for k, v in ck.get("ema", ck.get("gen", ck)).items()}
            mw = sd.get("source.merge.weight")
            if mw is not None and int(np.asarray(mw).size) != self.cfg.nh:
                raise ValueError(f"Voice {name!r} has nh={int(np.asarray(mw).size)} but base nh={self.cfg.nh}")
            self._voices[name] = _extract_params(sd, self.cfg, emb, self.dtype)
        else:
            lsd = {k: _to_np(v) for k, v in ck["state_dict"].items()}
            r = float(ck.get("lora_r", 64))
            alpha = float(ck.get("lora_alpha", r))
            self._voices[name] = _extract_params(self.raw_state, self.cfg, emb, self.dtype,
                                                 lora_sd=lsd, lora_scale=alpha / r)

    def switch_voice(self, name: str) -> None:
        if name not in self._voices:
            raise KeyError(f"Unknown 48kHz voice {name!r}; loaded: {sorted(self._voices)}")
        self.params, (self.merge_w, self.merge_b) = self._voices[name]
        self.active_voice = name

    def reset(self, seed: int = 2026) -> None:
        self._rng = np.random.default_rng(int(seed))
        self._frames = 0
        self._phase = 0.0
        self._last_f0: Optional[float] = None
        self._last_uv: Optional[float] = None
        self._hist_phone = np.zeros((0, self.cfg.in_dim), np.float32)
        self._hist_f0 = np.zeros((0,), np.float32)
        self._hist_uv = np.zeros((0,), np.float32)
        self._hist_exc = np.zeros((0,), np.float32)
        self._noise_pending = np.zeros((0, self.cfg.nh), np.float32)
        self._tail: Optional["mx.array"] = None

    # ------------------------------------------------------------------ source
    def _exc_kwargs(self) -> dict:
        c = self.cfg
        return dict(nh=c.nh, amp=c.amp, noise_v=c.noise_v, noise_uv=c.noise_uv)

    def _noise(self, n_samples: int) -> np.ndarray:
        need = n_samples - self._noise_pending.shape[0]
        if need > 0:
            self._noise_pending = np.concatenate(
                (self._noise_pending, self._rng.standard_normal((need, self.cfg.nh), dtype=np.float32)))
        return self._noise_pending[:n_samples]

    # ------------------------------------------------------------------ network
    def _core(self, p: dict, phone: "mx.array", f0: "mx.array", uv: "mx.array", src: "mx.array",
              crop_frames: Optional[Tuple[int, int]] = None) -> Tuple["mx.array", int]:
        """``crop_frames=(f_start, f_end)`` crops the high-rate stages to the target region (+ margins).

        Returns ``(y [B, N], out_offset_samples)`` where ``y[:, i]`` is output sample ``out_offset + i``.
        """
        cfg, dt = self.cfg, self.dtype
        f0_norm = ((mx.log(mx.maximum(f0.astype(mx.float32), 50.0)) - 5.4) * uv.astype(mx.float32))[..., None]
        x = mx.concatenate([phone.astype(mx.float32), f0_norm, uv.astype(mx.float32)[..., None]], axis=-1).astype(dt)
        x = _conv(x, p["in_w"], p["in_b"], pad=3) + p["cond"]
        for blk in p["ctx"]:
            c = x.shape[-1]
            h = _conv(x, blk["dw_w"], blk["dw_b"], pad=3, groups=c)
            hf = h.astype(mx.float32)
            mu = mx.mean(hf, axis=-1, keepdims=True)
            var = mx.mean(mx.square(hf - mu), axis=-1, keepdims=True)
            h = ((hf - mu) * mx.rsqrt(var + 1e-5)).astype(dt) * blk["ln_w"] + blk["ln_b"]
            h = _gelu(h @ blk["pw1_w"] + blk["pw1_b"]) @ blk["pw2_w"] + blk["pw2_b"]
            x = x + blk["gamma"] * h

        src_nlc = src.astype(dt)[..., None]  # [B, T*hop, 1]
        cur_rate, cur_off = 1, 0  # samples per frame / absolute offset (current-rate samples) of x[:, 0]
        prod = cfg.hop
        for si, st in enumerate(p["stages"]):
            u, ku = cfg.ups[si], cfg.up_kernels[si]
            prod //= u
            if crop_frames is not None and si in STAGE_MARGINS:
                f0_c, f1_c = crop_frames
                m = STAGE_MARGINS[si]
                want_lo = max(0, (f0_c - m) * cur_rate)
                want_hi = min(cur_off + x.shape[1], (f1_c + m) * cur_rate)
                rel_lo = max(0, want_lo - cur_off)
                rel_hi = max(rel_lo + 1, want_hi - cur_off)
                if rel_lo > 0 or rel_hi < x.shape[1]:
                    x = x[:, rel_lo:rel_hi, :]
                    cur_off += rel_lo
            x = _conv(_resize_linear(_lrelu(x, LRELU_SLOPE), u), st["up_w"], st["up_b"], pad=ku // 2)
            cur_rate *= u
            cur_off *= u
            lo = cur_off * prod
            seg = src_nlc[:, lo: lo + x.shape[1] * prod, :]
            if prod > 1:
                ks = prod * 2 if prod % 2 == 0 else prod * 3
                s = _conv(seg, st["src_w"], st["src_b"], pad=(ks - prod) // 2, stride=prod)[:, : x.shape[1], :]
            else:
                s = _conv(seg, st["src_w"], st["src_b"], pad=0)[:, : x.shape[1], :]
            x = (x + s) * st["film_g"] + st["film_b"]
            n_br = len(cfg.resblock_kernels)
            kh = max(cfg.resblock_kernels) // 2
            xr = mx.concatenate([x] * n_br, axis=-1) if n_br > 1 else x
            for dil, ly in zip(RB_DILATIONS, st["mrf"]):
                xt = _conv(_lrelu(xr, LRELU_SLOPE), ly["c1_w"], ly["c1_b"], pad=kh * dil, dil=dil, groups=n_br)
                xt = _conv(_lrelu(xt, LRELU_SLOPE), ly["c2_w"], ly["c2_b"], pad=kh, groups=n_br)
                xr = xr + xt
            x = xr.reshape(xr.shape[0], xr.shape[1], n_br, -1).mean(axis=2) if n_br > 1 else xr
        y = mx.tanh(_conv(_lrelu(x, POST_SLOPE), p["post_w"], p["post_b"], pad=3))
        return y[..., 0].astype(mx.float32), cur_off

    def forward(self, phone, f0, uv, noise: Optional[np.ndarray] = None) -> "mx.array":
        """Full-utterance synthesis: ``phone [B, T, 768]``, ``f0 / uv [B, T]`` -> ``[B, 480 * T]``.

        ``noise`` (``[B, T * 480, nh]``) defaults to a fixed-seed Gaussian (parity tests pass PyTorch's draw).
        """
        ph = np.asarray(phone, np.float32)
        f0_np = np.asarray(f0, np.float32)
        uv_np = np.asarray(uv, np.float32)
        if ph.ndim == 2:
            ph, f0_np, uv_np = ph[None], f0_np[None], uv_np[None]
        B, T = f0_np.shape
        srcs = []
        for i in range(B):
            f_up, uv_up = upsample_f0_uv_48k(f0_np[i], uv_np[i], T * HOP_48K, 0, None)
            nz = (np.asarray(noise[i], np.float32) if noise is not None else
                  np.random.default_rng(2026 + i).standard_normal((T * HOP_48K, self.cfg.nh), dtype=np.float32))
            exc, _ = excitation_nsf_np(f_up, uv_up, 0.0, nz, self.merge_w, self.merge_b, **self._exc_kwargs())
            srcs.append(exc)
        y, _ = self._core(self.params, mx.array(ph), mx.array(f0_np), mx.array(uv_np), mx.array(np.stack(srcs)))
        return y

    # ------------------------------------------------------------------ streaming
    def _get_step_fn(self, hist: int, fresh: int, look: int, xf: int, do_xf: bool):
        key = ("step", hist, fresh, look, xf, do_xf)
        fn = self._fns.get(key)
        if fn is None:
            a, b = hist * HOP_48K, (hist + fresh) * HOP_48K
            f_end = hist + fresh + (1 if xf > 0 else 0)

            def _fn(p, phone, f0, uv, src, prev_tail, xw):
                y, off = self._core(p, phone, f0, uv, src, crop_frames=(hist, f_end))
                out = y[:, a - off: b - off]
                tail = y[:, b - off: b - off + xf] if xf else mx.zeros((1, 0), mx.float32)
                if do_xf and xf:
                    out = mx.concatenate([out[:, :xf] * xw + prev_tail * (1.0 - xw), out[:, xf:]], axis=1)
                return out, tail

            fn = mx.compile(_fn) if self.compile_model else _fn
            self._fns[key] = fn
        return fn

    def step(self, phone_chunk, f0_chunk, uv_chunk, lookahead_frames: int = 4, crossfade_ms: float = 2.5) -> "mx.array":
        """``F`` fresh + ``L`` lookahead frames in -> exactly ``[1, 480 * F]`` samples out (cosine seam cross-fade).

        The input holds ``F + L`` frames; only the first ``F`` are committed (history / phase / f0 / uv carry).
        """
        ph = np.asarray(phone_chunk, np.float32).reshape(-1, self.cfg.in_dim)
        f0 = np.asarray(f0_chunk, np.float32).reshape(-1)
        uv = np.asarray(uv_chunk, np.float32).reshape(-1)
        look = int(lookahead_frames)
        n = ph.shape[0]
        fresh = n - look
        if fresh < 1 or look < 0:
            raise ValueError(f"step(): need F+L frames with F >= 1 (got n={n}, L={look})")
        hist = self._hist_f0.shape[0]
        xf = min(int(round(crossfade_ms * SR_48K / 1000.0)), look * HOP_48K) if look > 0 else 0
        do_xf = bool(xf > 0 and self._tail is not None and self._tail.shape[1] == xf)

        f_up, uv_up = upsample_f0_uv_48k(f0, uv, n * HOP_48K, self._frames, self._last_f0, self._last_uv)
        nz = self._noise(n * HOP_48K)
        nf = fresh * HOP_48K
        exc_cur, phase_fresh = excitation_nsf_np(f_up, uv_up, self._phase, nz, self.merge_w, self.merge_b,
                                                 end_index=nf, **self._exc_kwargs())
        exc_fresh = exc_cur[:nf]

        ph_all = np.concatenate([self._hist_phone, ph], axis=0)[None]
        f0_all = np.concatenate([self._hist_f0, f0], axis=0)[None]
        uv_all = np.concatenate([self._hist_uv, uv], axis=0)[None]
        src_all = np.concatenate([self._hist_exc, exc_cur], axis=0)[None]

        if do_xf:
            xw = mx.array((0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, xf))).astype(np.float32)[None, :])
            prev_tail = self._tail
        else:
            xw = mx.zeros((1, 0), mx.float32)
            prev_tail = mx.zeros((1, 0), mx.float32)
        fn = self._get_step_fn(hist, fresh, look, xf, do_xf)
        out, tail = fn(self.params, mx.array(ph_all), mx.array(f0_all), mx.array(uv_all), mx.array(src_all),
                       prev_tail, xw)

        self._frames += fresh
        self._phase = phase_fresh
        self._last_f0 = float(f0[fresh - 1])
        self._last_uv = float(uv[fresh - 1])
        self._noise_pending = self._noise_pending[nf:]
        pf = self.past_frames
        self._hist_phone = np.concatenate([self._hist_phone, ph[:fresh]], axis=0)[-pf:]
        self._hist_f0 = np.concatenate([self._hist_f0, f0[:fresh]], axis=0)[-pf:]
        self._hist_uv = np.concatenate([self._hist_uv, uv[:fresh]], axis=0)[-pf:]
        self._hist_exc = np.concatenate([self._hist_exc, exc_fresh], axis=0)[-pf * HOP_48K:]
        self._tail = tail if look > 0 else None
        return out
