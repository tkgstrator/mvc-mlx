"""Apple Silicon MLX GPU Runtime for MVC v4 Large (48 kHz, Anti-Aliased Snake).

Direct MLX port of `neon_vc.mvc_large48.MVCBaseNet48k` supporting:
  * Both Voice Adaptation modes:
      - Mode A: Base + Large-LoRA (r=64) merged into dense MLX weights (`preload_voice` + 3 us switch)
      - Mode B: Full-Voice dedicated 48 kHz checkpoint
  * Exact Kaiser-sinc 2x AntiAliasedSnake1d in pure compiled MLX
  * Phase-continuous CleanSineGen48k (v4.0: 10 harmonics; v4.1: 32-harmonic wideband source + linear UV) (48,000 Hz, hop = 480 samples / 10 ms)
  * Bounded-lookahead overlap-save streaming `step(ph, f0, uv, lookahead_frames=4|6, crossfade_ms=2.5)`
    emitting exact `[1, 480 * F]` samples (960 samples per 20 ms chunk @ 48 kHz)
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
NH_48K = 10


def _to_np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float32)


def _dtype(name: str):
    return {
        "float32": mx.float32,
        "fp32": mx.float32,
        "float16": mx.float16,
        "fp16": mx.float16,
        "bfloat16": mx.bfloat16,
        "bf16": mx.bfloat16,
    }[name]


def _resolve_weight_norm(sd: Mapping[str, np.ndarray], prefix: str) -> np.ndarray:
    """Resolve PyTorch parametrizations.weight_norm (original0=g, original1=v) or dense weight."""
    g_key = f"{prefix}.parametrizations.weight.original0"
    v_key = f"{prefix}.parametrizations.weight.original1"
    if g_key in sd and v_key in sd:
        g = sd[g_key].astype(np.float64)
        v = sd[v_key].astype(np.float64)
        dims = tuple(range(1, v.ndim))
        norm = np.sqrt(np.maximum(np.sum(v * v, axis=dims, keepdims=True), 1e-12))
        return (g * (v / norm)).astype(np.float32)
    return sd[f"{prefix}.weight"].astype(np.float32)


def _merge_lora_weight(
    dense_w: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    scale: float,
    is_transpose: bool,
) -> np.ndarray:
    """Algebraically fold LoRAConv1d(A, B, scale) into dense Conv1d / ConvTranspose1d weights.

    Conv1d:          dense [Cout, Cin, K], A [r, Cin, K], B [Cout, r, 1] -> dW = einsum('or,rik->oik')
    ConvTranspose1d: dense [Cin, Cout, K], A [r, Cin, 1], B [Cout, r, K] -> dW = einsum('ri,ork->iok')
    """
    A64 = A.astype(np.float64)
    B64 = B.astype(np.float64)
    if is_transpose:
        # A: [r, Cin, 1], B: [Cout, r, K] -> [Cin, Cout, K]
        dw = np.einsum("ri,ork->iok", A64[:, :, 0], B64)
    else:
        # A: [r, Cin, K], B: [Cout, r, 1] -> [Cout, Cin, K]
        dw = np.einsum("or,rik->oik", B64[:, :, 0], A64)
    return (dense_w.astype(np.float64) + scale * dw).astype(np.float32)


def _upsample_f0_uv_48k(
    f0: np.ndarray,
    uv: np.ndarray,
    n_out: int,
    committed_frames: int,
    last_f0: Optional[float],
    uv_linear: bool = False,
    last_uv: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact match to PyTorch F.interpolate(scale_factor=480, mode='linear', align_corners=False).

    F0 is always linearly interpolated. UV is nearest-neighbour (v4.0, `uv_linear=False`) or linearly
    interpolated and clamped to [0, 1] (v4.1, `uv_linear=True`). When streaming (`committed_frames > 0`)
    the last committed frame's F0 / UV is carried across the chunk seam so the interpolation is
    seam-free and matches the offline result.
    """
    n_frames = len(f0)
    # Match PyTorch align_corners=False coordinate mapping on [0, n_frames - 1]
    coords = (np.arange(n_out, dtype=np.float64) + 0.5) / HOP_48K - 0.5

    def _lin(x: np.ndarray, last: Optional[float]) -> np.ndarray:
        if committed_frames > 0 and last is not None:
            xp = np.arange(-1, n_frames, dtype=np.float64)
            fp = np.concatenate(([float(last)], x.astype(np.float64)))
            return np.interp(coords, xp, fp).astype(np.float32)
        xp = np.arange(n_frames, dtype=np.float64)
        return np.interp(np.clip(coords, 0.0, max(0, n_frames - 1)), xp, x.astype(np.float64)).astype(np.float32)

    f_up = _lin(f0, last_f0)
    if uv_linear:
        uv_up = np.clip(_lin(uv, last_uv), 0.0, 1.0).astype(np.float32)
    else:
        idx = np.clip(np.arange(n_out) // HOP_48K, 0, n_frames - 1)
        uv_up = uv[idx].astype(np.float32)
    return f_up, uv_up


def excitation_48k_np(
    f0_up: np.ndarray,
    uv_up: np.ndarray,
    phase0: float,
    noise: np.ndarray,
    merge_w: np.ndarray,
    merge_b: float,
    nh: int = NH_48K,
    amp: float = 0.1,
    noise_v: float = 0.0015,
    noise_uv: float = 0.012,
    h_decay: float = 1.15,
) -> Tuple[np.ndarray, float]:
    """Exact NumPy phase-continuous CleanSineGen48k (arbitrary `nh`, `h_decay`, noise levels)."""
    rad = np.cumsum(f0_up.astype(np.float64) / SR_48K) + phase0
    phase_end = float(rad[-1] % 1.0) if len(rad) else phase0
    h_idx = np.arange(1, nh + 1, dtype=np.float64)
    h_amp = (amp / (h_idx ** h_decay)).astype(np.float32)
    freqs = f0_up[:, None].astype(np.float32) * h_idx[None, :].astype(np.float32)
    mask = np.clip((SR_48K * 0.458 - freqs) / 2500.0, 0.0, 1.0).astype(np.float32)
    angles = np.mod(rad[:, None] * h_idx[None, :], 1.0).astype(np.float32)
    sines = np.sin(2.0 * np.pi * angles) * h_amp[None, :] * mask * uv_up[:, None]
    noise_std = uv_up * noise_v + (1.0 - uv_up) * noise_uv
    sines = sines + noise * noise_std[:, None]
    out = np.tanh(sines @ merge_w + merge_b).astype(np.float32)
    return out, phase_end


def _snake_mlx(x: "mx.array", log_alpha: "mx.array") -> "mx.array":
    dt = x.dtype
    xf = x.astype(mx.float32)
    a = mx.clip(mx.exp(log_alpha.astype(mx.float32)), 0.05, 50.0)
    y = xf + mx.square(mx.sin(a * xf)) / a
    return y.astype(dt)


def _rep_pad_1d(x: "mx.array", left: int, right: int) -> "mx.array":
    """Replicate-pad along time axis=1 for NLC tensor [B, T, C]."""
    parts = []
    if left > 0:
        parts.append(mx.repeat(x[:, :1, :], left, axis=1))
    parts.append(x)
    if right > 0:
        parts.append(mx.repeat(x[:, -1:, :], right, axis=1))
    return mx.concatenate(parts, axis=1)


def _aa_snake_mlx(
    x: "mx.array",
    log_alpha: "mx.array",
    up_w: "mx.array",
    dn_w: "mx.array",
    kernel_size: int = 12,
) -> "mx.array":
    """Exact MLX port of AntiAliasedSnake1d on NLC [B, T, C].

    up_w: [C, K, 1] (grouped depthwise ConvTranspose1d equivalent via polyphase 2-branch conv1d!)
    dn_w: [C, K, 1] (grouped depthwise Conv1d stride=2)
    """
    B, T, C = x.shape
    kernel_size // 2 - 1  # 5 for K=12
    # Replicate pad 1 sample on each side -> length T+2
    xp = _rep_pad_1d(x, 1, 1)
    # Polyphase 2x upsample matching PyTorch conv_transpose1d(xp, up_filt, stride=2, padding=5, groups=C)[..., 2:2+2T]
    # Zero-insert xp -> [B, 2*(T+2)-1, C] then standard depthwise conv1d!
    # Even cleaner & faster in MLX: mx.conv_transpose1d supports groups=C directly? No, MLX conv_transpose1d
    # doesn't support groups>1, so use exact 2-phase depthwise conv1d (half the FLOPs, 100% MLX native!):
    # For conv_transpose1d(xp, h, stride=2, padding=5):
    #   y[m] = sum_{i} xp[i] * h[m + 5 - 2*i]
    # We want m = 2 .. 2*T + 1. Let m = 2*t + 2 + phase (t=0..T-1, phase in {0, 1}):
    #   phase=0: m+5 = 2*t + 7 -> odd filter taps h[1,3,5,7,9,11] for i = t+3, t+2, t+1, t, t-1, t-2
    #   phase=1: m+5 = 2*t + 8 -> even filter taps h[0,2,4,6,8,10] for i = t+4, t+3, t+2, t+1, t, t-1
    # Note: xp is indexed by i in [0, T+1] (where xp[1..T] = x[0..T-1], xp[0]=x[0], xp[T+1]=x[T-1]);
    # outside [0, T+1] conv_transpose1d uses zero-padding!
    # So zero-pad xp with (2, 2) -> length T+6; index j = i + 2 -> i=t-2..t+3 maps to j=t..t+5!
    xpz = mx.pad(xp, [(0, 0), (2, 2), (0, 0)])  # [B, T+6, C]
    # Phase 0 kernel: reversed odd taps h[11,9,7,5,3,1] (length 6) over xpz[:, t : t+6] -> length T+1 (take :T)
    # Phase 1 kernel: reversed even taps h[10,8,6,4,2,0] (length 6) over xpz[:, t+1 : t+7] -> length T
    h_even_rev = up_w[:, 0::2, :][:, ::-1, :]  # [C, 6, 1] -> h[10,8,6,4,2,0]
    h_odd_rev = up_w[:, 1::2, :][:, ::-1, :]   # [C, 6, 1] -> h[11,9,7,5,3,1]

    y_even = mx.conv1d(xpz[:, : T + 5, :], h_odd_rev.astype(x.dtype), stride=1, padding=0, groups=C)
    y_odd = mx.conv1d(xpz[:, 1 : T + 6, :], h_even_rev.astype(x.dtype), stride=1, padding=0, groups=C)
    # Interleave [y_even, y_odd] -> [B, 2*T, C]
    x2 = mx.stack([y_even, y_odd], axis=2).reshape(B, 2 * T, C)
    x2 = _snake_mlx(x2, log_alpha)

    # 2x anti-aliased decimation: replicate pad (5, 5) then depthwise conv1d stride=2 -> exact T
    pad_l = (kernel_size - 2) // 2
    pad_r = kernel_size - 2 - pad_l
    x2p = _rep_pad_1d(x2, pad_l, pad_r)
    out = mx.conv1d(x2p, dn_w.astype(x.dtype), stride=2, padding=0, groups=C)
    return out[:, :T, :]


def _conv1d_nlc(x: "mx.array", w: "mx.array", b: "mx.array", pad: int, dil: int = 1, stride: int = 1, groups: int = 1):
    return mx.conv1d(x, w, stride=stride, padding=pad, dilation=dil, groups=groups) + b


def _conv_transpose1d_nlc(x: "mx.array", w: "mx.array", b: "mx.array", stride: int, pad: int):
    # w is [Cout, K, Cin] in MLX conv_transpose1d
    return mx.conv_transpose1d(x, w, stride=stride, padding=pad) + b


def _gelu(x: "mx.array") -> "mx.array":
    return 0.5 * x * (1.0 + mx.erf(x * float(1.0 / math.sqrt(2.0))))


@dataclass
class MVCLarge48MLXConfig:
    num_speakers: int = 1
    spk_dim: int = 256
    in_dim: int = 768
    h: int = 640
    ctx_blocks: int = 6
    ups: Tuple[int, ...] = (8, 6, 5, 2)
    kernels: Tuple[int, ...] = (16, 12, 15, 4)
    resblock_kernels: Tuple[int, ...] = (3, 7, 11)
    anti_alias_from_stage: int = 2
    sr: int = SR_48K
    hop: int = HOP_48K
    nh: int = NH_48K
    # v4.1 Wideband Harmonic Source knobs. Defaults reproduce legacy v4.0 checkpoints exactly
    # (v4.1: nh=32, h_decay=0.35, uv_linear=True, noise_v=0.0004, noise_uv=0.006).
    h_decay: float = 1.15
    uv_linear: bool = False
    noise_v: float = 0.0015
    noise_uv: float = 0.012

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "MVCLarge48MLXConfig":
        dd = dict(d)
        for k in ("ups", "kernels", "resblock_kernels"):
            if k in dd:
                dd[k] = tuple(int(v) for v in dd[k])
        return cls(**{k: v for k, v in dd.items() if k in cls.__dataclass_fields__})


def _extract_params_from_dense(
    sd: Mapping[str, np.ndarray],
    cfg: MVCLarge48MLXConfig,
    spk_emb: np.ndarray,
    dt,
    lora_sd: Optional[Mapping[str, np.ndarray]] = None,
    lora_scale: float = 1.0,
) -> Tuple[dict, Tuple[np.ndarray, float]]:
    """Build MLX parameter pytree (channel-last NLC conv layouts) with optional folded Large-LoRA."""
    lora_sd = lora_sd or {}

    def _get_conv_w(prefix: str, is_transpose: bool = False) -> np.ndarray:
        w = _resolve_weight_norm(sd, prefix)
        a_key = f"{prefix}.A"
        b_key = f"{prefix}.B"
        if a_key in lora_sd and b_key in lora_sd:
            w = _merge_lora_weight(w, lora_sd[a_key], lora_sd[b_key], lora_scale, is_transpose=is_transpose)
        return w

    def _conv_w_mlx(w: np.ndarray) -> "mx.array":
        # PyTorch Conv1d [Cout, Cin, K] -> MLX [Cout, K, Cin]
        return mx.array(np.transpose(w, (0, 2, 1))).astype(dt)

    def _convt_w_mlx(w: np.ndarray) -> "mx.array":
        # PyTorch ConvTranspose1d [Cin, Cout, K] -> MLX conv_transpose1d [Cout, K, Cin]
        return mx.array(np.transpose(w, (1, 2, 0))).astype(dt)

    def _bias_mlx(key: str) -> "mx.array":
        return mx.array(sd[key]).astype(dt)

    def _act_params(prefix: str, anti_alias: bool) -> dict:
        if anti_alias:
            la = sd[f"{prefix}.act.log_alpha"].reshape(1, 1, -1)
            up = np.transpose(sd[f"{prefix}.up_filt"], (0, 2, 1))  # [C, K, 1]
            dn = np.transpose(sd[f"{prefix}.dn_filt"], (0, 2, 1))  # [C, K, 1]
            return {
                "aa": True,
                "la": mx.array(la).astype(mx.float32),
                "up": mx.array(up).astype(dt),
                "dn": mx.array(dn).astype(dt),
            }
        la = sd[f"{prefix}.log_alpha"].reshape(1, 1, -1)
        return {"aa": False, "la": mx.array(la).astype(mx.float32)}

    # Precompute speaker conditioning projections (exact static bias/scale per voice!)
    e = spk_emb.astype(np.float32).reshape(-1)
    cp_w = lora_sd.get("cond_pre.weight", sd["cond_pre.weight"]).astype(np.float32)
    cp_b = lora_sd.get("cond_pre.bias", sd["cond_pre.bias"]).astype(np.float32)
    cond_pre_vec = mx.array((e @ cp_w.T + cp_b).reshape(1, 1, -1)).astype(dt)

    ctx_list = []
    for i in range(cfg.ctx_blocks):
        p = f"ctx.{i}"
        ctx_list.append({
            "dw_w": _conv_w_mlx(sd[f"{p}.dw.weight"]),
            "dw_b": _bias_mlx(f"{p}.dw.bias"),
            "ln_w": mx.array(sd[f"{p}.norm.weight"]).astype(dt),
            "ln_b": mx.array(sd[f"{p}.norm.bias"]).astype(dt),
            "pw1_w": mx.array(sd[f"{p}.pw1.weight"].T).astype(dt),
            "pw1_b": _bias_mlx(f"{p}.pw1.bias"),
            "pw2_w": mx.array(sd[f"{p}.pw2.weight"].T).astype(dt),
            "pw2_b": _bias_mlx(f"{p}.pw2.bias"),
            "gamma": mx.array(sd[f"{p}.gamma"].reshape(1, 1, -1)).astype(dt),
        })

    stages = []
    prod = cfg.hop
    for si, (u, ku) in enumerate(zip(cfg.ups, cfg.kernels)):
        prod //= u
        aa = si >= cfg.anti_alias_from_stage
        fw = lora_sd.get(f"films.{si}.weight", sd[f"films.{si}.weight"]).astype(np.float32)
        fb = lora_sd.get(f"films.{si}.bias", sd[f"films.{si}.bias"]).astype(np.float32)
        gb = e @ fw.T + fb
        g, b_f = np.split(gb, 2)
        rbs = []
        for ri, rk in enumerate(cfg.resblock_kernels):
            layers = []
            for di, dil in enumerate((1, 3, 5)):
                base_p = f"resblocks.{si}.{ri}"
                layers.append({
                    "a1": _act_params(f"{base_p}.a1.{di}", aa),
                    "c1_w": _conv_w_mlx(_get_conv_w(f"{base_p}.c1.{di}", False)),
                    "c1_b": _bias_mlx(f"{base_p}.c1.{di}.bias"),
                    "c1_pad": (rk * dil - dil) // 2,
                    "c1_dil": dil,
                    "a2": _act_params(f"{base_p}.a2.{di}", aa),
                    "c2_w": _conv_w_mlx(_get_conv_w(f"{base_p}.c2.{di}", False)),
                    "c2_b": _bias_mlx(f"{base_p}.c2.{di}.bias"),
                    "c2_pad": (rk - 1) // 2,
                })
            rbs.append(layers)
        stages.append({
            "u": u,
            "ku": ku,
            "pu": (ku - u) // 2,
            "prod": prod,
            "src_pad": ((prod * 2 if prod % 2 == 0 else prod * 3) - prod) // 2 if prod > 1 else 0,
            "up_act": _act_params(f"up_acts.{si}", aa),
            "up_w": _convt_w_mlx(_get_conv_w(f"ups.{si}", True)),
            "up_b": _bias_mlx(f"ups.{si}.bias"),
            "src_w": _conv_w_mlx(_resolve_weight_norm(sd, f"src_convs.{si}")),
            "src_b": _bias_mlx(f"src_convs.{si}.bias"),
            "film_g": mx.array((1.0 + g).reshape(1, 1, -1)).astype(dt),
            "film_b": mx.array(b_f.reshape(1, 1, -1)).astype(dt),
            "rbs": rbs,
        })

    post_aa = cfg.anti_alias_from_stage <= len(cfg.ups)
    params = {
        "in_proj_w": _conv_w_mlx(_get_conv_w("in_proj", False)),
        "in_proj_b": _bias_mlx("in_proj.bias"),
        "cond_pre": cond_pre_vec,
        "ctx": ctx_list,
        "stages": stages,
        "post_act": _act_params("post_act", post_aa),
        "post_w": _conv_w_mlx(_get_conv_w("post", False)),
        "post_b": _bias_mlx("post.bias"),
    }
    mx.eval(params)
    merge_w = sd["sine.merge.weight"].astype(np.float32).reshape(-1)
    merge_b = float(sd["sine.merge.bias"].astype(np.float32).reshape(()))
    return params, (merge_w, merge_b)


class MVCBase48MLX:
    """Apple Silicon MLX 48 kHz streaming vocoder (supports both Large-LoRA & Full-Voice)."""

    def __init__(
        self,
        raw_state: Mapping[str, np.ndarray],
        cfg: MVCLarge48MLXConfig,
        *,
        spk_emb: Optional[np.ndarray] = None,
        dtype: str = "float16",
        compile_model: bool = True,
        past_ms: float = 200.0,
    ):
        if mx is None:
            raise ImportError("mlx is required for MVCBase48MLX")
        self.raw_state = {k: _to_np(v) for k, v in raw_state.items()}
        # `sine.merge.weight` is the ground truth for nh (covers configs lacking an explicit `nh`).
        mw = self.raw_state.get("sine.merge.weight")
        if mw is not None and int(mw.size) != int(cfg.nh):
            cfg = replace(cfg, nh=int(mw.size))
        self.cfg = cfg
        self.dtype = _dtype(dtype)
        self.compile_model = compile_model
        self.past_frames = max(4, int(round(past_ms / 10.0)))
        self._voices: Dict[str, Tuple[dict, Tuple[np.ndarray, float]]] = {}
        self._fns: Dict[tuple, Any] = {}

        default_emb = (
            _to_np(spk_emb)
            if spk_emb is not None
            else self.raw_state["spk_emb.weight"][0]
        )
        self.params, (self.merge_w, self.merge_b) = _extract_params_from_dense(
            self.raw_state, cfg, default_emb, self.dtype
        )
        self.active_voice = "base"
        self._voices["base"] = (self.params, (self.merge_w, self.merge_b))
        self.reset()

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        *,
        dtype: str = "float16",
        compile_model: bool = True,
        past_ms: float = 200.0,
    ) -> "MVCBase48MLX":
        import torch

        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        cfg = MVCLarge48MLXConfig.from_dict(ck["config"])
        sd = ck.get("ema", ck.get("gen", ck))
        spk_emb = ck.get("spk_emb", None)
        return cls(sd, cfg, spk_emb=spk_emb, dtype=dtype, compile_model=compile_model, past_ms=past_ms)

    def preload_voice(self, name: str, voice_ckpt: str | Path) -> None:
        """Preload either a Large-LoRA (.pt mode=='lora') or Full-Voice (.pt mode=='full') voice."""
        import torch

        ck = torch.load(str(voice_ckpt), map_location="cpu", weights_only=False)
        mode = ck.get("mode", "lora")
        emb = _to_np(ck["spk_emb"])
        if mode == "full":
            sd = {k: _to_np(v) for k, v in ck.get("ema", ck.get("gen", ck)).items()}
            if "sine.merge.weight" in sd and int(np.asarray(sd["sine.merge.weight"]).size) != self.cfg.nh:
                raise ValueError(
                    f"Voice {name!r} has nh={int(np.asarray(sd['sine.merge.weight']).size)} but base model nh={self.cfg.nh}"
                )
            self._voices[name] = _extract_params_from_dense(sd, self.cfg, emb, self.dtype)
        else:
            lsd = {k: _to_np(v) for k, v in ck["state_dict"].items()}
            r = float(ck.get("lora_r", 64))
            alpha = float(ck.get("lora_alpha", r))
            self._voices[name] = _extract_params_from_dense(
                self.raw_state, self.cfg, emb, self.dtype, lora_sd=lsd, lora_scale=alpha / r
            )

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

    def _exc_kwargs(self) -> dict:
        c = self.cfg
        return dict(nh=c.nh, noise_v=c.noise_v, noise_uv=c.noise_uv, h_decay=c.h_decay)

    def _noise(self, n_samples: int) -> np.ndarray:
        need = n_samples - self._noise_pending.shape[0]
        if need > 0:
            self._noise_pending = np.concatenate(
                (self._noise_pending, self._rng.standard_normal((need, self.cfg.nh), dtype=np.float32))
            )
        return self._noise_pending[:n_samples]

    def _run_act(self, x: "mx.array", ap: dict) -> "mx.array":
        if ap["aa"]:
            return _aa_snake_mlx(x, ap["la"], ap["up"], ap["dn"])
        return _snake_mlx(x, ap["la"])

    def _core(
        self,
        p: dict,
        phone: "mx.array",
        f0: "mx.array",
        uv: "mx.array",
        src: "mx.array",
        crop_frames: Optional[Tuple[int, int]] = None,
    ) -> Tuple["mx.array", int]:
        """Forward pass; when ``crop_frames=(f_start, f_end)`` is given, crops redundant past/future
        samples before high-rate Stages 2 (24 kHz) & 3 (48 kHz) with generous RF margins (> 6x exact RF).
        Returns ``(y, out_offset_samples)``.
        """
        dt = self.dtype
        f0_norm = ((mx.log(mx.maximum(f0.astype(mx.float32), 50.0)) - 5.4) * uv.astype(mx.float32))[..., None]
        x = mx.concatenate([phone.astype(mx.float32), f0_norm, uv.astype(mx.float32)[..., None]], axis=-1).astype(dt)
        x = _conv1d_nlc(x, p["in_proj_w"], p["in_proj_b"], pad=3) + p["cond_pre"]

        for blk in p["ctx"]:
            c = x.shape[-1]
            h = _conv1d_nlc(x, blk["dw_w"], blk["dw_b"], pad=3, groups=c)
            hf = h.astype(mx.float32)
            mu = mx.mean(hf, axis=-1, keepdims=True)
            var = mx.mean(mx.square(hf - mu), axis=-1, keepdims=True)
            h = ((hf - mu) * mx.rsqrt(var + 1e-5)).astype(dt) * blk["ln_w"] + blk["ln_b"]
            h = _gelu(h @ blk["pw1_w"] + blk["pw1_b"]) @ blk["pw2_w"] + blk["pw2_b"]
            x = x + blk["gamma"] * h

        src_nlc = src.astype(dt)[..., None]  # [B, T*480, 1]
        cur_rate = 1   # samples per 10ms frame in current `x`
        cur_off = 0    # absolute offset (in current-rate samples) of x[:, 0]
        # Generous RF margins (in frames): Stage 2 (24 kHz) needs ~0.7 fr -> keep 3 fr; Stage 3 (48 kHz) needs ~0.25 fr -> keep 2 fr
        stage_margins = {2: 3, 3: 2}

        for si, st in enumerate(p["stages"]):
            if crop_frames is not None and si in stage_margins:
                f0_c, f1_c = crop_frames
                m = stage_margins[si]
                want_lo = max(0, (f0_c - m) * cur_rate)
                want_hi = min(cur_off + x.shape[1], (f1_c + m) * cur_rate)
                rel_lo = max(0, want_lo - cur_off)
                rel_hi = max(rel_lo + 1, want_hi - cur_off)
                if rel_lo > 0 or rel_hi < x.shape[1]:
                    x = x[:, rel_lo:rel_hi, :]
                    cur_off += rel_lo

            x = _conv_transpose1d_nlc(self._run_act(x, st["up_act"]), st["up_w"], st["up_b"], stride=st["u"], pad=st["pu"])
            cur_rate *= st["u"]
            cur_off *= st["u"]

            # Slice matching excitation segment in 48 kHz space before strided src_conv
            src_lo_48 = cur_off * st["prod"]
            src_hi_48 = src_lo_48 + x.shape[1] * st["prod"]
            src_seg = src_nlc[:, src_lo_48:src_hi_48, :]
            if st["prod"] > 1:
                s = _conv1d_nlc(src_seg, st["src_w"], st["src_b"], pad=st["src_pad"], stride=st["prod"])[:, : x.shape[1], :]
            else:
                s = _conv1d_nlc(src_seg, st["src_w"], st["src_b"], pad=0, stride=1)[:, : x.shape[1], :]
            x = (x + s) * st["film_g"] + st["film_b"]
            acc = None
            for rb in st["rbs"]:
                xr = x
                for ly in rb:
                    xt = _conv1d_nlc(self._run_act(xr, ly["a1"]), ly["c1_w"], ly["c1_b"], pad=ly["c1_pad"], dil=ly["c1_dil"])
                    xt = _conv1d_nlc(self._run_act(xt, ly["a2"]), ly["c2_w"], ly["c2_b"], pad=ly["c2_pad"], dil=1)
                    xr = xr + xt
                acc = xr if acc is None else (acc + xr)
            x = acc * (1.0 / len(st["rbs"]))

        y = mx.tanh(_conv1d_nlc(self._run_act(x, p["post_act"]), p["post_w"], p["post_b"], pad=3))
        return y[..., 0].astype(mx.float32), cur_off

    def _get_step_fn(self, hist: int, fresh: int, look: int, xf: int, do_xf: bool):
        key = ("step", hist, fresh, look, xf, do_xf)
        fn = self._fns.get(key)
        if fn is None:
            a, b = hist * HOP_48K, (hist + fresh) * HOP_48K
            # Include 1 extra frame on right when crossfade tail extends past `b`
            f_end = hist + fresh + (1 if xf > 0 else 0)

            def _fn(p, phone, f0, uv, src, prev_tail, xw):
                y, off = self._core(p, phone, f0, uv, src, crop_frames=(hist, f_end))
                out = y[:, a - off : b - off]
                tail = y[:, b - off : b - off + xf] if xf else mx.zeros((1, 0), mx.float32)
                if do_xf and xf:
                    out = mx.concatenate([out[:, :xf] * xw + prev_tail * (1.0 - xw), out[:, xf:]], axis=1)
                return out, tail

            fn = mx.compile(_fn) if self.compile_model else _fn
            self._fns[key] = fn
        return fn

    def forward(self, phone, f0, uv, noise: Optional[np.ndarray] = None) -> "mx.array":
        """Full-utterance 48 kHz synthesis: phone [B, T, 768], f0/uv [B, T] -> [B, 480*T]."""
        ph = np.asarray(phone, np.float32)
        f0_np = np.asarray(f0, np.float32)
        uv_np = np.asarray(uv, np.float32)
        if ph.ndim == 2:
            ph, f0_np, uv_np = ph[None], f0_np[None], uv_np[None]
        B, T = f0_np.shape
        srcs = []
        for i in range(B):
            f_up, uv_up = _upsample_f0_uv_48k(
                f0_np[i], uv_np[i], T * HOP_48K, 0, None, uv_linear=self.cfg.uv_linear
            )
            nz = (
                np.asarray(noise[i], np.float32)
                if noise is not None
                else np.random.default_rng(2026 + i).standard_normal((T * HOP_48K, self.cfg.nh), dtype=np.float32)
            )
            exc, _ = excitation_48k_np(f_up, uv_up, 0.0, nz, self.merge_w, self.merge_b, **self._exc_kwargs())
            srcs.append(exc)
        src = np.stack(srcs, axis=0)
        y, _ = self._core(self.params, mx.array(ph), mx.array(f0_np), mx.array(uv_np), mx.array(src), crop_frames=None)
        return y

    def step(
        self,
        phone_chunk,
        f0_chunk,
        uv_chunk,
        lookahead_frames: int = 4,
        crossfade_ms: float = 2.5,
    ) -> "mx.array":
        """Stream F fresh + L lookahead frames -> emit exact [1, 480*F] samples @ 48 kHz."""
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

        f_up, uv_up = _upsample_f0_uv_48k(
            f0, uv, n * HOP_48K, self._frames, self._last_f0,
            uv_linear=self.cfg.uv_linear, last_uv=self._last_uv,
        )
        nz = self._noise(n * HOP_48K)
        exc_fresh, phase_fresh = excitation_48k_np(
            f_up[: fresh * HOP_48K], uv_up[: fresh * HOP_48K], self._phase,
            nz[: fresh * HOP_48K], self.merge_w, self.merge_b, **self._exc_kwargs(),
        )
        if look > 0:
            exc_look, _ = excitation_48k_np(
                f_up[fresh * HOP_48K :], uv_up[fresh * HOP_48K :], phase_fresh,
                nz[fresh * HOP_48K :], self.merge_w, self.merge_b, **self._exc_kwargs(),
            )
            exc_cur = np.concatenate([exc_fresh, exc_look])
        else:
            exc_cur = exc_fresh

        ph_all = np.concatenate([self._hist_phone, ph], axis=0)[None]
        f0_all = np.concatenate([self._hist_f0, f0], axis=0)[None]
        uv_all = np.concatenate([self._hist_uv, uv], axis=0)[None]
        src_all = np.concatenate([self._hist_exc, exc_cur], axis=0)[None]

        xw = mx.array(np.linspace(0.0, 1.0, xf, dtype=np.float32)[None, :]) if do_xf else mx.zeros((1, 0), mx.float32)
        prev_tail = self._tail if do_xf else mx.zeros((1, 0), mx.float32)
        fn = self._get_step_fn(hist, fresh, look, xf, do_xf)
        out, tail = fn(self.params, mx.array(ph_all), mx.array(f0_all), mx.array(uv_all), mx.array(src_all), prev_tail, xw)

        # Advance committed history
        self._frames += fresh
        self._phase = phase_fresh
        self._last_f0 = float(f0[fresh - 1])
        self._last_uv = float(uv[fresh - 1])
        self._noise_pending = self._noise_pending[fresh * HOP_48K :]
        self._hist_phone = np.concatenate([self._hist_phone, ph[:fresh]], axis=0)[-self.past_frames :]
        self._hist_f0 = np.concatenate([self._hist_f0, f0[:fresh]], axis=0)[-self.past_frames :]
        self._hist_uv = np.concatenate([self._hist_uv, uv[:fresh]], axis=0)[-self.past_frames :]
        self._hist_exc = np.concatenate([self._hist_exc, exc_fresh], axis=0)[-self.past_frames * HOP_48K :]
        self._tail = tail if look > 0 else None
        return out
