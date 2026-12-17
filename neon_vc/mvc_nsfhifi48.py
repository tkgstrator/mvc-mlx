"""MVC v5 ``NSF-HiFiGAN-48k`` — zero-comb RVC-style 48 kHz neural vocoder (Arm 2).

Why this exists (vs. v4.0 / v4.1 ``MVCBaseNet48k``)
---------------------------------------------------
v4.x stacks ``ConvTranspose1d`` up-samplers (8*6*5*2 = 480 stride lattice) and Snake / anti-aliased Snake
activations. A DC (silent / constant) feature then leaks a 100 Hz frame-rate comb (+50.4 dB peak-to-valley in v4.0).
NSF-HiFiGAN-48k removes every source of it:

* **ZERO** ``Snake1d`` / ``AntiAliasedSnake1d`` / ``ConvTranspose1d``.
* :class:`ResizeConv1d` = ``F.interpolate(linear) -> stride-1 Conv1d``. Linear interpolation of a constant is that
  constant and a stride-1 ``Conv1d`` of a constant is a constant, so a time-invariant input gives a time-invariant
  output: ``uv_nosrc_comb100_db`` is mathematically ~0 dB.
* :class:`HiFiResBlock1d` — exact HiFi-GAN v1 / RVC MRF block with a pure ``LeakyReLU(0.1)``.
* :class:`SourceModuleHnNSF48k` — RVC-style *strong flat* harmonic source (``nh = 16`` partials, flat ``amp = 0.1``,
  no ``1/h^x`` roll-off, smooth 22 kHz Nyquist taper) injected at EVERY up-sampling stage through strided
  ``src_convs``.

The public surface mirrors ``mvc_large48.MVCBaseNet48k`` (``forward`` / ``forward_with_emb`` / ``spk_emb`` / ``cfg``)
so ``measure_comb100_db`` / ``MVCGANStepGraph48k`` / ``FastBalancedCritics48k`` work unchanged.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm

from .mvc_large48 import (  # noqa: F401  (re-exported for trainers / tests)
    HOP_48K,
    SR_48K,
    ConvNeXt1dBlock,
    LoRAConv1d,
    comb100_db,
    measure_comb100_db,
)

LRELU_SLOPE = 0.1
POST_SLOPE = 0.01
RB_DILATIONS: Tuple[int, ...] = (1, 3, 5)


# ===================================================================================== source
class SourceModuleHnNSF48k(nn.Module):
    """RVC-style strong flat harmonic + noise source at 48 kHz (``[B, T] 100 Hz -> [B, 1, T*hop]``).

    * ``nh = 16`` harmonics with FLAT amplitude ``amp = 0.1`` (no ``1/h^x`` decay).
    * Smooth Nyquist taper ``mask = ((sr * 0.458 - h * f0) / 2500).clamp(0, 1)`` — zero for every partial at or above
      21.98 kHz, so nothing folds back below Nyquist.
    * ``f0`` AND ``uv`` are linearly interpolated (``align_corners=False``); ``uv`` is clamped to [0, 1].
    * Phase accumulates in float64 (``cumsum(f0 / sr)``); training adds a random phase offset in [0, 1).
    * ``sines = sin * amp * mask * uv + randn * (uv * noise_v + (1 - uv) * noise_uv)``, merged by ``Linear(nh, 1)``
      (init ``1 / nh`` / 0) and squashed by ``tanh``.
    """

    def __init__(self, sr: int = SR_48K, hop: int = HOP_48K, nh: int = 16, amp: float = 0.1,
                 noise_v: float = 0.002, noise_uv: float = 0.008):
        super().__init__()
        self.sr, self.hop, self.nh = int(sr), int(hop), int(nh)
        self.amp = float(amp)
        self.noise_v, self.noise_uv = float(noise_v), float(noise_uv)
        self.register_buffer("h_idx", torch.arange(1, self.nh + 1, dtype=torch.float32), persistent=False)
        self.merge = nn.Linear(self.nh, 1)
        nn.init.constant_(self.merge.weight, 1.0 / self.nh)
        nn.init.zeros_(self.merge.bias)

    def upsample_f0_uv(self, f0_100hz: torch.Tensor, uv_100hz: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f0 = F.interpolate(f0_100hz.unsqueeze(1).float(), scale_factor=self.hop,
                           mode="linear", align_corners=False).squeeze(1)
        uv = F.interpolate(uv_100hz.unsqueeze(1).float(), scale_factor=self.hop,
                           mode="linear", align_corners=False).squeeze(1).clamp(0.0, 1.0)
        return f0, uv

    def forward(self, f0_100hz: torch.Tensor, uv_100hz: torch.Tensor, noise: Optional[torch.Tensor] = None,
                phase_offset: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``noise`` (``[B, T*hop, nh]``) / ``phase_offset`` (``[B, 1]``) override the RNG draws (parity tests)."""
        f0, uv = self.upsample_f0_uv(f0_100hz, uv_100hz)
        rad = (f0.double() / self.sr).cumsum(dim=1)
        if phase_offset is not None:
            rad = rad + phase_offset.to(rad.dtype)
        elif self.training:
            rad = rad + torch.rand(f0.size(0), 1, device=f0.device, dtype=torch.float64)
        freqs = f0.unsqueeze(-1) * self.h_idx
        mask = ((self.sr * 0.458 - freqs) / 2500.0).clamp(0.0, 1.0)
        sines = torch.sin(2.0 * math.pi * (rad.unsqueeze(-1) * self.h_idx.double()).remainder(1.0).float())
        sines = sines * self.amp * mask * uv.unsqueeze(-1)
        noise_std = uv * self.noise_v + (1.0 - uv) * self.noise_uv
        if noise is None:
            noise = torch.randn_like(sines)
        sines = sines + noise.to(sines.dtype) * noise_std.unsqueeze(-1)
        return torch.tanh(self.merge(sines)).transpose(1, 2)


# ===================================================================================== blocks
class ResizeConv1d(nn.Module):
    """Mathematically zero-comb up-sampler: linear ``Resize`` by ``u`` then a stride-1 ``Conv1d`` (odd kernel)."""

    def __init__(self, c_in: int, c_out: int, scale: int, kernel: int):
        super().__init__()
        assert kernel % 2 == 1, f"ResizeConv1d needs an odd kernel (got {kernel})"
        self.scale = int(scale)
        self.conv = weight_norm(nn.Conv1d(c_in, c_out, kernel, padding=kernel // 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=self.scale, mode="linear", align_corners=False)
        return self.conv(x)


class HiFiResBlock1d(nn.Module):
    """HiFi-GAN v1 / RVC MRF residual block: ``x += conv2(lrelu(conv1_d(lrelu(x))))`` for ``dilations = (1, 3, 5)``."""

    def __init__(self, ch: int, k: int = 3, dilations: Tuple[int, ...] = RB_DILATIONS):
        super().__init__()
        assert k % 2 == 1
        self.c1 = nn.ModuleList([
            weight_norm(nn.Conv1d(ch, ch, k, dilation=d, padding=(k * d - d) // 2)) for d in dilations
        ])
        self.c2 = nn.ModuleList([
            weight_norm(nn.Conv1d(ch, ch, k, dilation=1, padding=(k - 1) // 2)) for _ in dilations
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.c1, self.c2):
            xt = c1(F.leaky_relu(x, LRELU_SLOPE))
            xt = c2(F.leaky_relu(xt, LRELU_SLOPE))
            x = x + xt
        return x


def resblock_radius(k: int, dilations: Tuple[int, ...] = RB_DILATIONS) -> int:
    """Receptive-field radius (samples) of one :class:`HiFiResBlock1d`."""
    return sum((k * d - d) // 2 + (k - 1) // 2 for d in dilations)


# ===================================================================================== config
@dataclass
class NSFHiFi48Config:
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

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("ups", "up_kernels", "resblock_kernels"):
            d[k] = list(d[k])
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "NSFHiFi48Config":
        """Missing keys take the defaults; unknown keys from newer exporters are ignored."""
        known = {f.name for f in fields(cls)}
        dd = {k: v for k, v in dict(d).items() if k in known}
        for k in ("ups", "up_kernels", "resblock_kernels"):
            if k in dd:
                dd[k] = tuple(int(v) for v in dd[k])
        return cls(**dd)


# ===================================================================================== generator
class NSFHiFiGAN48k(nn.Module):
    """MVC v5 NSF-HiFiGAN-48k (~19.5M params at h=512, ctx=4)."""

    def __init__(self, cfg: Optional[NSFHiFi48Config] = None, **kwargs):
        super().__init__()
        if cfg is None:
            cfg = NSFHiFi48Config(**kwargs)
        self.cfg = cfg
        prod_check = 1
        for u in cfg.ups:
            prod_check *= u
        assert prod_check == cfg.hop, f"prod(ups)={prod_check} != hop={cfg.hop}"
        assert len(cfg.ups) == len(cfg.up_kernels)
        assert cfg.h % (2 ** len(cfg.ups)) == 0

        self.spk_emb = nn.Embedding(cfg.num_speakers, cfg.spk_dim)
        nn.init.normal_(self.spk_emb.weight, std=0.05)
        self.cond_pre = nn.Linear(cfg.spk_dim, cfg.h)
        self.source = SourceModuleHnNSF48k(sr=cfg.sr, hop=cfg.hop, nh=cfg.nh, amp=cfg.amp,
                                           noise_v=cfg.noise_v, noise_uv=cfg.noise_uv)
        self.in_proj = weight_norm(nn.Conv1d(cfg.in_dim + 2, cfg.h, 7, padding=3))
        self.ctx = nn.Sequential(*[ConvNeXt1dBlock(cfg.h, k=7, mult=2) for _ in range(cfg.ctx_blocks)])

        self.ups = nn.ModuleList()
        self.src_convs = nn.ModuleList()
        self.films = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        ch = cfg.h
        prod = cfg.hop
        for u, ku in zip(cfg.ups, cfg.up_kernels):
            prod //= u
            self.ups.append(ResizeConv1d(ch, ch // 2, u, ku))
            ch //= 2
            if prod > 1:
                ks = prod * 2 if prod % 2 == 0 else prod * 3
                ps = (ks - prod) // 2
                self.src_convs.append(weight_norm(nn.Conv1d(1, ch, ks, stride=prod, padding=ps)))
            else:
                self.src_convs.append(weight_norm(nn.Conv1d(1, ch, 1)))
            film = nn.Linear(cfg.spk_dim, ch * 2)
            nn.init.zeros_(film.weight)
            nn.init.zeros_(film.bias)
            self.films.append(film)
            self.resblocks.append(nn.ModuleList([HiFiResBlock1d(ch, k) for k in cfg.resblock_kernels]))
        self.post = weight_norm(nn.Conv1d(ch, 1, 7, padding=3))

    def forward_with_emb(self, phone: torch.Tensor, f0: torch.Tensor, uv: torch.Tensor, emb: torch.Tensor,
                         src: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``phone [B, T, in_dim]``, ``f0 / uv [B, T]``, ``emb [B, spk_dim]`` -> ``[B, T*hop]`` (FP32).

        ``src`` (``[B, 1, T*hop]``) overrides the internal excitation (diagnostics: ``measure_comb100_db``).
        """
        f0_norm = ((f0.clamp_min(50.0).log() - 5.4) * uv).unsqueeze(-1)
        x = torch.cat((phone, f0_norm, uv.unsqueeze(-1)), dim=-1).transpose(1, 2)
        if src is None:
            src = self.source(f0, uv)
        use_amp = x.is_cuda
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            x = self.ctx(self.in_proj(x) + self.cond_pre(emb).unsqueeze(-1))
            for up, sc, film, rbs in zip(self.ups, self.src_convs, self.films, self.resblocks):
                x = up(F.leaky_relu(x, LRELU_SLOPE))
                s = sc(src)[..., : x.size(-1)]
                g, b = film(emb).chunk(2, dim=-1)
                x = (x + s) * (1.0 + g.unsqueeze(-1)) + b.unsqueeze(-1)
                x = sum(rb(x) for rb in rbs) / len(rbs)
            y = torch.tanh(self.post(F.leaky_relu(x, POST_SLOPE))).squeeze(1)
        return y.float()

    def forward(self, phone: torch.Tensor, f0: torch.Tensor, uv: torch.Tensor, spk_id: torch.Tensor) -> torch.Tensor:
        return self.forward_with_emb(phone, f0, uv, self.spk_emb(spk_id))


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))


# ===================================================================================== LoRA (Mode A)
def inject_nsfhifi_lora(model: NSFHiFiGAN48k, r: int = 64, alpha: float = 64.0) -> List[nn.Parameter]:
    """Large-LoRA (rank ``r``) on ``in_proj``, ``ups.*.conv``, ``src_convs``, every resblock conv and ``post``.

    Everything else is frozen except ``cond_pre`` and ``films`` (trained densely). Returns the trainable parameters.
    The adapters are exactly mergeable (``dW = scale * B @ A``), see ``mvc_nsfhifi48_mlx``.
    """
    for p in model.parameters():
        p.requires_grad_(False)
    trainable: List[nn.Parameter] = []

    def _wrap(parent, name_or_idx) -> None:
        layer = parent[name_or_idx] if isinstance(name_or_idx, int) else getattr(parent, name_or_idx)
        wrapped = LoRAConv1d(layer, r=r, alpha=alpha)
        if isinstance(name_or_idx, int):
            parent[name_or_idx] = wrapped
        else:
            setattr(parent, name_or_idx, wrapped)
        trainable.extend([wrapped.A, wrapped.B])

    _wrap(model, "in_proj")
    for up in model.ups:
        _wrap(up, "conv")
    for i in range(len(model.src_convs)):
        _wrap(model.src_convs, i)
    for stage_rbs in model.resblocks:
        for rb in stage_rbs:
            for seq_name in ("c1", "c2"):
                seq = getattr(rb, seq_name)
                for idx in range(len(seq)):
                    _wrap(seq, idx)
    _wrap(model, "post")

    for mod in (model.cond_pre, *model.films):
        for p in mod.parameters():
            p.requires_grad_(True)
            trainable.append(p)
    return trainable


def lora_state_dict(model: NSFHiFiGAN48k) -> dict:
    """The adapter-only state (``*.A`` / ``*.B`` + dense ``cond_pre`` / ``films``) of an injected generator."""
    out = {}
    for k, v in model.state_dict().items():
        if k.endswith(".A") or k.endswith(".B") or k.startswith("cond_pre.") or k.startswith("films."):
            out[k] = v.detach().cpu()
    return out


# ===================================================================================== diagnostics
def nosrc_comb100_db(gen: NSFHiFiGAN48k, **kwargs) -> float:
    """``uv_nosrc_comb100_db``: constant unvoiced phones, ``f0 = uv = 0`` and ``src = 0`` (see ``measure_comb100_db``)."""
    return float(measure_comb100_db(gen, **kwargs))
