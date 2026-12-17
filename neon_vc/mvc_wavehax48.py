"""MVC v5 ``Wavehax-48k`` — alias-free complex-STFT harmonic vocoder (48 kHz, hop 480, n_fft 1920).

Architecture (no ``ConvTranspose1d``, no ``Snake1d`` -> no up-sampling lattice, no 100 Hz stride comb)::

    f0, uv (100 Hz) --WavehaxHarmonicPrior48k--> p_wav [B, T*480] --unitary Hann STFT--> P [B, 961, T]
    phone, f0_norm, uv --in_proj(7) + cond_pre(spk)--> 4x ConvNeXt1d (512) --freq_lift--> [B, 48, 64, T]
        --bilinear (64 -> 961 bins)--> cond_2d [B, 48, 961, T]
    cat(cond_2d, Re P, Im P, log1p|P|, freq_pos(4)) --stem_2d--> 8x ConvNeXt2d (9x3 dw, x3 MLP, speaker FiLM)
        --head_norm, out_proj--> (res_re, res_im);  Y = prior_scale * P + res
    y = tanh(istft(Y))    # exact unitary iSTFT (4x COLA), length T*480

STFT: ``n_fft = 1920`` (40 ms periodic Hann), ``hop = 480`` (10 ms), 961 bins at exactly 25 Hz/bin, every
multiple of 100 Hz lands on bin ``4k``. Both transforms run in FP32 (outside any autocast region); the 1D/2D
ConvNeXt stacks run under CUDA bf16 autocast.

Zero-initialised parts (the generator starts as ``y = tanh(istft(0.1 * P))``, i.e. a scaled harmonic+noise prior):
``out_proj`` (residual head) and every speaker FiLM.

``uv_nosrc_comb100_db`` (:func:`measure_wavehax_comb100_db`): constant unvoiced ``ph``, ``f0 = 0``, ``uv = 0``
(no harmonic source; the prior is only the seeded unvoiced noise floor). Any deterministic, time-invariant
component of ``Y`` is a hop-periodic (100 Hz) waveform after the iSTFT, so this reads ~0 dB only while the
generator keeps unvoiced frames noise-like.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from neon_vc.mvc_large48 import HOP_48K, SR_48K, ConvNeXt1dBlock, LoRAConv1d, comb100_db

N_FFT_48K = 1920
N_BINS_48K = N_FFT_48K // 2 + 1  # 961


# ===================================================================================== config
@dataclass
class Wavehax48Config:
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
    # ---- prior (excitation) knobs
    noise_v: float = 0.0003
    noise_uv: float = 0.008
    prior_scale_init: float = 0.1

    @property
    def n_bins(self) -> int:
        return self.n_fft // 2 + 1

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Wavehax48Config":
        """Missing keys take the defaults; unknown keys (newer exporters) are ignored."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in dict(d).items() if k in known})


# ===================================================================================== harmonic prior
class WavehaxHarmonicPrior48k(nn.Module):
    """Phase-locked flat ``nh``-harmonic pulse train + Gaussian noise, and its unitary Hann STFT.

    * ``f0`` / ``uv`` are linearly up-sampled by ``hop`` (``align_corners=False``; ``uv`` clamped to [0, 1]).
    * phase ``rad = cumsum(f0 / sr)`` in float64 (+ uniform random offset in train mode, or ``phase0``).
    * harmonics ``h = 1..nh`` with flat amplitude ``amp = 0.1 / sqrt(nh)`` (RMS ~0.07) and the smooth
      19.5-22 kHz Nyquist taper ``clamp((0.458 sr - h f0) / 2500, 0, 1)`` (no partial can alias).
    * ``p = uv * sum_h(...) + noise * (uv * noise_v + (1 - uv) * noise_uv)``.
    """

    def __init__(self, sr: int = SR_48K, hop: int = HOP_48K, n_fft: int = N_FFT_48K, nh: int = 64,
                 amp: Optional[float] = None, noise_v: float = 0.0003, noise_uv: float = 0.008):
        super().__init__()
        self.sr, self.hop, self.n_fft, self.nh = int(sr), int(hop), int(n_fft), int(nh)
        self.amp = float(0.1 / math.sqrt(nh) if amp is None else amp)
        self.noise_v, self.noise_uv = float(noise_v), float(noise_uv)
        self.register_buffer("h_idx", torch.arange(1, nh + 1, dtype=torch.float32), persistent=False)
        self.register_buffer("window", torch.hann_window(self.n_fft, periodic=True, dtype=torch.float32),
                             persistent=False)

    def upsample(self, f0_100hz: torch.Tensor, uv_100hz: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f0 = F.interpolate(f0_100hz.unsqueeze(1).float(), scale_factor=self.hop, mode="linear",
                           align_corners=False).squeeze(1)
        uv = F.interpolate(uv_100hz.unsqueeze(1).float(), scale_factor=self.hop, mode="linear",
                           align_corners=False).squeeze(1).clamp(0.0, 1.0)
        return f0, uv

    def waveform(self, f0_100hz: torch.Tensor, uv_100hz: torch.Tensor, noise: Optional[torch.Tensor] = None,
                 phase0: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Time-domain prior ``p_wav [B, T*hop]`` (FP32). ``noise`` is unit-variance ``[B, T*hop]``."""
        with torch.autocast(f0_100hz.device.type if f0_100hz.device.type in ("cuda", "cpu") else "cpu",
                            enabled=False):
            f0, uv = self.upsample(f0_100hz, uv_100hz)
            rad = (f0.double() / self.sr).cumsum(dim=1)
            if phase0 is not None:
                rad = rad + phase0.reshape(-1, 1).to(rad)
            elif self.training:
                rad = rad + torch.rand(f0.size(0), 1, device=f0.device, dtype=torch.float64)
            frac = rad.remainder(1.0)
            ang = (frac.unsqueeze(-1) * self.h_idx.double()).remainder(1.0).float()
            freqs = f0.unsqueeze(-1) * self.h_idx
            mask = ((self.sr * 0.458 - freqs) / 2500.0).clamp(0.0, 1.0)
            harm = (torch.sin(2.0 * math.pi * ang) * mask).sum(dim=-1) * self.amp
            if noise is None:
                noise = torch.randn_like(f0)
            noise_std = uv * self.noise_v + (1.0 - uv) * self.noise_uv
            return harm * uv + noise.reshape_as(f0).float() * noise_std

    def stft(self, p_wav: torch.Tensor, frames: int) -> torch.Tensor:
        """Unitary (``normalized=True``) centred Hann STFT, first ``frames`` frames -> complex ``[B, 961, T]``."""
        with torch.autocast(p_wav.device.type if p_wav.device.type in ("cuda", "cpu") else "cpu", enabled=False):
            spec = torch.stft(p_wav.float().reshape(-1, p_wav.size(-1)), self.n_fft, hop_length=self.hop,
                              win_length=self.n_fft, window=self.window, center=True, pad_mode="reflect",
                              normalized=True, onesided=True, return_complex=True)
        return spec[..., :frames]

    def forward(self, f0_100hz: torch.Tensor, uv_100hz: torch.Tensor, noise: Optional[torch.Tensor] = None,
                phase0: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        p = self.waveform(f0_100hz, uv_100hz, noise=noise, phase0=phase0)
        return p, self.stft(p, f0_100hz.size(-1))


# ===================================================================================== 2D ConvNeXt
class ConvNeXt2dBlock(nn.Module):
    """Depthwise (k_f x k_t) -> channel-last LayerNorm -> (speaker FiLM) -> Linear x mult -> GELU -> Linear."""

    def __init__(self, dim: int, k_f: int = 9, k_t: int = 3, mult: int = 3):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, (k_f, k_t), padding=(k_f // 2, k_t // 2), groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, dim * mult)
        self.pw2 = nn.Linear(dim * mult, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 1e-2))

    def forward(self, x: torch.Tensor, film_gb: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: [B, C, F, T] (any memory format; channels_last makes both permutes free)
        h = self.norm(self.dw(x).permute(0, 2, 3, 1))
        if film_gb is not None:
            g, b = film_gb.chunk(2, dim=-1)
            h = h * (1.0 + g[:, None, None, :].to(h.dtype)) + b[:, None, None, :].to(h.dtype)
        h = self.pw2(F.gelu(self.pw1(h)))
        return x + (self.gamma.to(h.dtype) * h).permute(0, 3, 1, 2)


def _freq_pos(n_bins: int) -> torch.Tensor:
    f = torch.linspace(0.0, 1.0, n_bins, dtype=torch.float32)
    pos = torch.stack([f, torch.sin(math.pi * f), torch.cos(math.pi * f), torch.sin(2.0 * math.pi * f)], dim=0)
    return pos.view(1, 4, n_bins, 1)


def _stack2d_impl(blocks: nn.ModuleList, h: torch.Tensor, film_gbs: List[torch.Tensor]) -> torch.Tensor:
    for blk, gb in zip(blocks, film_gbs):
        h = blk(h, gb)
    return h


# ===================================================================================== LoRA (2D / Linear)
class LoRALinear(nn.Module):
    """Zero-initialised low-rank adapter for ``nn.Linear`` (``r`` capped at ``min(in, out)``)."""

    def __init__(self, base: nn.Linear, r: int = 64, alpha: float = 64.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = int(max(1, min(r, base.in_features, base.out_features)))
        self.scale = float(alpha) / float(self.r)
        dev = base.weight.device
        self.A = nn.Parameter(torch.randn(self.r, base.in_features, device=dev) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, self.r, device=dev))

    def delta(self) -> torch.Tensor:
        return (self.B @ self.A) * self.scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        return y + F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype)) * self.scale


class LoRAConv2d1x1(nn.Module):
    """Zero-initialised low-rank adapter for a 1x1 ``nn.Conv2d`` (weights ``[out, in, 1, 1]``)."""

    def __init__(self, base: nn.Conv2d, r: int = 64, alpha: float = 64.0):
        super().__init__()
        assert tuple(base.kernel_size) == (1, 1) and base.groups == 1
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = int(max(1, min(r, base.in_channels, base.out_channels)))
        self.scale = float(alpha) / float(self.r)
        dev = base.weight.device
        self.A = nn.Parameter(torch.randn(self.r, base.in_channels, device=dev) / math.sqrt(base.in_channels))
        self.B = nn.Parameter(torch.zeros(base.out_channels, self.r, device=dev))

    def delta(self) -> torch.Tensor:
        return (self.B @ self.A) * self.scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w, b = _eff_1x1(self)
        return F.conv2d(x, w.to(x.dtype).view(w.size(0), w.size(1), 1, 1), b.to(x.dtype) if b is not None else None)


def _eff_1x1(mod: nn.Module) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Effective ``([out, in], bias)`` of a 1x1 ``Conv2d`` or its :class:`LoRAConv2d1x1` wrapper."""
    if isinstance(mod, LoRAConv2d1x1):
        base = mod.base
        w = base.weight.view(base.out_channels, base.in_channels) + mod.delta().to(base.weight.dtype)
        return w, base.bias
    return mod.weight.view(mod.out_channels, mod.in_channels), mod.bias


# ===================================================================================== generator
class Wavehax48k(nn.Module):
    """MVC v5 Wavehax-48k generator (~9.0M params at the default config with one speaker)."""

    def __init__(self, cfg: Optional[Wavehax48Config] = None, **kwargs):
        super().__init__()
        if cfg is None:
            cfg = Wavehax48Config(**kwargs)
        self.cfg = cfg
        nb = cfg.n_bins
        self.spk_emb = nn.Embedding(cfg.num_speakers, cfg.spk_dim)
        nn.init.normal_(self.spk_emb.weight, std=0.05)
        self.cond_pre = nn.Linear(cfg.spk_dim, cfg.cond_h)
        self.prior = WavehaxHarmonicPrior48k(sr=cfg.sr, hop=cfg.hop, n_fft=cfg.n_fft, nh=cfg.nh,
                                             noise_v=cfg.noise_v, noise_uv=cfg.noise_uv)
        self.in_proj = nn.Conv1d(cfg.in_dim + 2, cfg.cond_h, 7, padding=3)
        self.ctx = nn.Sequential(*[ConvNeXt1dBlock(cfg.cond_h, k=7, mult=2) for _ in range(cfg.ctx_blocks)])
        self.freq_lift = nn.Conv1d(cfg.cond_h, cfg.c_2d * cfg.f_coarse, 1)
        self.stem_2d = nn.Conv2d(cfg.c_2d + 7, cfg.c_2d, 1)
        self.blocks = nn.ModuleList([
            ConvNeXt2dBlock(cfg.c_2d, k_f=cfg.k_f, k_t=cfg.k_t, mult=cfg.mult_2d) for _ in range(cfg.blocks_2d)
        ])
        self.films = nn.ModuleList()
        for _ in range(cfg.blocks_2d):
            film = nn.Linear(cfg.spk_dim, cfg.c_2d * 2)
            nn.init.zeros_(film.weight)
            nn.init.zeros_(film.bias)
            self.films.append(film)
        self.head_norm = nn.LayerNorm(cfg.c_2d)
        self.out_proj = nn.Conv2d(cfg.c_2d, 2, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.prior_scale = nn.Parameter(torch.full((1, 1, nb, 1), float(cfg.prior_scale_init)))
        self.register_buffer("freq_pos", _freq_pos(nb), persistent=False)
        self.use_amp = True          # CUDA bf16 autocast around the ConvNeXt stacks
        self._stack2d_fn = None       # set by compile_2d()

    # ------------------------------------------------------------------ fast-path switches
    def compile_2d(self, **compile_kwargs) -> bool:
        """``torch.compile`` the 8-block 2D stack (CUDA training fast path). Returns True on success."""
        if not hasattr(torch, "compile"):
            return False
        kw = dict(dynamic=False, fullgraph=False)
        kw.update(compile_kwargs)
        try:
            blocks = self.blocks

            def _run(h: torch.Tensor, film_gbs: List[torch.Tensor]) -> torch.Tensor:
                return _stack2d_impl(blocks, h, film_gbs)

            self._stack2d_fn = torch.compile(_run, **kw)
            return True
        except Exception:  # pragma: no cover
            self._stack2d_fn = None
            return False

    def _stack2d(self, h: torch.Tensor, film_gbs: List[torch.Tensor]) -> torch.Tensor:
        if self._stack2d_fn is not None and h.is_cuda:
            try:
                return self._stack2d_fn(h, film_gbs)
            except Exception as e:  # pragma: no cover - compile / lowering failure: stay alive on eager
                print(f"[wavehax48] WARNING: compiled 2D stack failed ({e!r}); using eager", flush=True)
                self._stack2d_fn = None
        return _stack2d_impl(self.blocks, h, film_gbs)

    # ------------------------------------------------------------------ forward
    def prior_spec(self, f0: torch.Tensor, uv: torch.Tensor, src_prior: Optional[torch.Tensor] = None,
                   noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Complex prior ``P [B, 961, T]`` (from ``src_prior`` ``[B, T*hop]`` if given)."""
        p = self.prior.waveform(f0, uv, noise=noise) if src_prior is None else src_prior
        return self.prior.stft(p.reshape(f0.size(0), -1), f0.size(-1))

    def forward_with_emb(self, phone: torch.Tensor, f0: torch.Tensor, uv: torch.Tensor, emb: torch.Tensor,
                         src_prior: Optional[torch.Tensor] = None, noise: Optional[torch.Tensor] = None
                         ) -> torch.Tensor:
        """``phone [B, T, in_dim]``, ``f0 / uv [B, T]``, ``emb [B, spk_dim]`` -> ``[B, T*hop]`` FP32.

        ``src_prior`` (``[B, T*hop]``) replaces the internal prior waveform (parity tests / diagnostics);
        ``noise`` (``[B, T*hop]``, unit variance) seeds the internal prior's noise.
        """
        cfg = self.cfg
        B, T = f0.shape
        nb = cfg.n_bins
        dev_type = f0.device.type if f0.device.type in ("cuda", "cpu") else "cpu"
        with torch.autocast(dev_type, enabled=False):
            P = self.prior_spec(f0, uv, src_prior=src_prior, noise=noise)  # [B, F, T] complex64
            p_re, p_im = P.real.float(), P.imag.float()
            p_mag = torch.log1p(P.abs().float())
        f0_norm = ((f0.float().clamp_min(50.0).log() - 5.4) * uv.float()).unsqueeze(-1)
        x = torch.cat((phone.float(), f0_norm, uv.float().unsqueeze(-1)), dim=-1).transpose(1, 2)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(self.use_amp and f0.is_cuda)):
            c = self.ctx(self.in_proj(x) + self.cond_pre(emb).unsqueeze(-1))           # [B, H, T]
            c2 = self.freq_lift(c).view(B, cfg.c_2d, cfg.f_coarse, T)
            c2 = F.interpolate(c2, size=(nb, T), mode="bilinear", align_corners=False)  # [B, C, F, T]
            dt = c2.dtype
            feats = torch.cat([
                c2, p_re.unsqueeze(1).to(dt), p_im.unsqueeze(1).to(dt), p_mag.unsqueeze(1).to(dt),
                self.freq_pos.to(dt).expand(B, 4, nb, T),
            ], dim=1)
            w, b = _eff_1x1(self.stem_2d)
            h = F.conv2d(feats, w.to(dt).view(w.size(0), w.size(1), 1, 1), None if b is None else b.to(dt))
            if h.is_cuda:
                h = h.contiguous(memory_format=torch.channels_last)
            film_gbs = [film(emb) for film in self.films]
            h = self._stack2d(h, film_gbs)
            h = self.head_norm(h.permute(0, 2, 3, 1))                                  # [B, F, T, C]
            wo, bo = _eff_1x1(self.out_proj)
            res = F.linear(h, wo.to(h.dtype), None if bo is None else bo.to(h.dtype))   # [B, F, T, 2]

        with torch.autocast(dev_type, enabled=False):
            res = res.float()
            s = self.prior_scale.view(1, nb, 1).float()
            y_re = s * p_re + res[..., 0]
            y_im = s * p_im + res[..., 1]
            # Exact CUDA-graph-safe unitary Hann iSTFT (zero host .item() sync unlike torch.istft!)
            win = self.prior.window
            frames = torch.fft.irfft(torch.complex(y_re, y_im), n=cfg.n_fft, dim=1, norm="ortho") * win.view(1, cfg.n_fft, 1)
            out_len = (T - 1) * cfg.hop + cfg.n_fft
            y_full = F.fold(frames, output_size=(1, out_len), kernel_size=(1, cfg.n_fft), stride=(1, cfg.hop)).squeeze(1).squeeze(1)
            win_sq = (win * win).view(1, cfg.n_fft, 1).expand(1, cfg.n_fft, T)
            env = F.fold(win_sq, output_size=(1, out_len), kernel_size=(1, cfg.n_fft), stride=(1, cfg.hop)).squeeze(1).squeeze(1).clamp_min(1e-8)
            pad_c = cfg.n_fft // 2
            y = (y_full / env)[:, pad_c : pad_c + T * cfg.hop]
            return torch.tanh(y)

    def forward(self, phone: torch.Tensor, f0: torch.Tensor, uv: torch.Tensor, spk_id: torch.Tensor,
                src_prior: Optional[torch.Tensor] = None, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.forward_with_emb(phone, f0, uv, self.spk_emb(spk_id), src_prior=src_prior, noise=noise)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# ===================================================================================== LoRA injection
def inject_wavehax_lora(gen: Wavehax48k, r: int = 64, alpha: float = 64.0) -> List[nn.Parameter]:
    """Freeze ``gen`` and add zero-initialised LoRA (``in_proj``, ``freq_lift``, ``stem_2d``, every ``pw1`` /
    ``pw2`` of the 1D and 2D ConvNeXt stacks, ``out_proj``); ``cond_pre`` and ``films`` are unfrozen.

    Returns the trainable parameters. Per-layer scale is ``alpha / r_layer`` (``r`` capped by the layer dims;
    ``r_layer == A.shape[0]``, which exporters / the MLX merger rely on).
    """
    for p in gen.parameters():
        p.requires_grad_(False)
    trainable: List[nn.Parameter] = []

    gen.in_proj = LoRAConv1d(gen.in_proj, r=r, alpha=alpha)
    trainable += [gen.in_proj.A, gen.in_proj.B]
    gen.freq_lift = LoRAConv1d(gen.freq_lift, r=r, alpha=alpha)
    trainable += [gen.freq_lift.A, gen.freq_lift.B]
    gen.stem_2d = LoRAConv2d1x1(gen.stem_2d, r=r, alpha=alpha)
    trainable += [gen.stem_2d.A, gen.stem_2d.B]
    for blk in list(gen.ctx) + list(gen.blocks):
        for name in ("pw1", "pw2"):
            wrapped = LoRALinear(getattr(blk, name), r=r, alpha=alpha)
            setattr(blk, name, wrapped)
            trainable += [wrapped.A, wrapped.B]
    gen.out_proj = LoRAConv2d1x1(gen.out_proj, r=r, alpha=alpha)
    trainable += [gen.out_proj.A, gen.out_proj.B]
    for mod in (gen.cond_pre, *gen.films):
        for p in mod.parameters():
            p.requires_grad_(True)
            trainable.append(p)
    return trainable


def wavehax_lora_state(gen: Wavehax48k) -> Dict[str, torch.Tensor]:
    """Trainable LoRA-voice tensors (``*.A`` / ``*.B`` / ``cond_pre.*`` / ``films.*``), CPU FP32."""
    out: Dict[str, torch.Tensor] = {}
    for name, p in gen.named_parameters():
        if p.requires_grad:
            out[name] = p.detach().float().cpu().clone()
    return out


def export_wavehax_voice(gen: Wavehax48k, spk_emb: torch.Tensor, mode: str = "lora",
                         r: int = 64, alpha: float = 64.0) -> dict:
    """Voice checkpoint for ``Wavehax48MLX.preload_voice``: ``mode='lora'`` (adapter only) or ``'full'``."""
    ck = {"arch": "wavehax48", "mode": mode, "config": gen.cfg.to_dict(),
          "spk_emb": spk_emb.detach().float().reshape(-1).cpu()}
    if mode == "lora":
        ck.update(state_dict=wavehax_lora_state(gen), lora_r=int(r), lora_alpha=float(alpha))
    else:
        ck["ema"] = {k: v.detach().float().cpu() for k, v in merged_dense_state(gen).items()}
    return ck


def merged_dense_state(gen: Wavehax48k) -> Dict[str, torch.Tensor]:
    """``state_dict`` with every LoRA wrapper folded back into plain dense keys (``x.base.weight`` -> ``x.weight``)."""
    sd = gen.state_dict()
    out: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.endswith(".A") or k.endswith(".B"):
            continue
        out[k.replace(".base.", ".")] = v.detach().clone()
    for name, mod in gen.named_modules():
        if isinstance(mod, LoRAConv1d):
            delta = torch.einsum("or,rik->oik", mod.B[:, :, 0], mod.A) * mod.scale
            out[f"{name}.weight"] = out[f"{name}.weight"] + delta.to(out[f"{name}.weight"].dtype)
        elif isinstance(mod, LoRALinear):
            out[f"{name}.weight"] = out[f"{name}.weight"] + mod.delta().to(out[f"{name}.weight"].dtype)
        elif isinstance(mod, LoRAConv2d1x1):
            w = out[f"{name}.weight"]
            out[f"{name}.weight"] = w + mod.delta().view_as(w).to(w.dtype)
    return out


# ===================================================================================== diagnostics
@torch.no_grad()
def measure_wavehax_comb100_db(gen: Wavehax48k, device: Optional[torch.device] = None, frames: int = 128,
                               skip: int = 32, spk_id: int = 0, seed: int = 0, floor_dbfs: float = -100.0,
                               zero_prior: bool = False) -> float:
    """``uv_nosrc_comb100_db``: constant unvoiced ``ph``, ``f0 = uv = 0`` (no harmonic source).

    The prior is the seeded unvoiced noise floor (``zero_prior=True``: an all-zero prior, which isolates the
    purely deterministic part of the output). Returns :func:`comb100_db` over the interior
    (``frames - 2 * skip`` periods as one segment).
    """
    if device is None:
        device = next(gen.parameters()).device
    device = torch.device(device)
    cfg = gen.cfg
    was_training = gen.training
    gen.eval()
    try:
        g = torch.Generator().manual_seed(int(seed))
        ph_vec = torch.randn(cfg.in_dim, generator=g)
        ph = ph_vec.view(1, 1, -1).expand(1, frames, cfg.in_dim).contiguous().to(device)
        f0 = torch.zeros(1, frames, device=device)
        uv = torch.zeros(1, frames, device=device)
        spk = torch.tensor([int(spk_id) % gen.spk_emb.num_embeddings], device=device)
        if zero_prior:
            src = torch.zeros(1, frames * cfg.hop, device=device)
        else:
            noise = torch.randn(1, frames * cfg.hop, generator=g).to(device)
            src = gen.prior.waveform(f0, uv, noise=noise)
        y = gen.forward_with_emb(ph, f0, uv, gen.spk_emb(spk), src_prior=src)[0].float()
        n_per = frames - 2 * skip
        return comb100_db(y, sr=cfg.sr, period=cfg.hop, seg_periods=n_per, starts=[skip * cfg.hop],
                          floor_dbfs=floor_dbfs)
    finally:
        gen.train(was_training)


if __name__ == "__main__":  # pragma: no cover
    m = Wavehax48k()
    print(f"Wavehax48k params: {count_params(m):,} ({count_params(m) / 1e6:.3f}M)")
