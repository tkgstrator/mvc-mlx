"""MVC v4 Large (48 kHz) — High-Fidelity Anti-Aliased Neural Vocoder & Critics.

Designed as the high-quality "Large" tier alongside MVC-Small (24 kHz Stage 3.5),
sharing the exact same 16 kHz causal frontends (ContentStudent-v3 + RMVPEStudent):
  * Output rate: 48,000 Hz, hop = 480 samples (10 ms/frame), ups = (8, 6, 5, 2), kernels = (16, 12, 15, 4)
  * Capacity   : h = 640 (640 -> 320 -> 160 -> 80 -> 40), 6 ConvNeXt context blocks
  * High-freq  : BigVGAN-style Anti-Aliased Snake1d (2x Kaiser-sinc up -> Snake -> 2x down) on
                 upper acoustic stages + post activation to eliminate metallic aliasing above 6 kHz
  * Excitation : CleanSineGen48k (v4.0: 10 harmonics, 1/h^1.15; v4.1: 32 harmonics, 1/h^0.35, linear uv,
                 all with a smooth 22 kHz Nyquist taper so no harmonic ever aliases)
  * Critics    : MPD (5 periods) + Multi-Band Complex STFT Discriminator covering 0-24 kHz sub-bands
  * Losses     : 5-scale 48 kHz Multi-Resolution Log-Mel (supports band-limited f_max for 24 kHz speakers)

MVC v4.1 (100 Hz comb removal + full-band harmonic restoration):
  * ``conv_transpose_phase_balance_loss`` — zero-mean polyphase-sum penalty on every ``ups`` ConvTranspose1d
    (a DC input then yields a DC output: no 100 Hz frame-rate comb from the 8*6*5*2 = 480 stride lattice)
  * ``HighResLinearSTFTLoss48k`` — 1024/2048/4096-pt linear-frequency STFT loss (2x weight on 3-16 kHz)
  * ``measure_comb100_db`` — no-grad 100 Hz comb diagnostic (constant unvoiced ``ph``, ``src = 0``)
  * ``load_v40_to_v41`` — warm-start an ``nh=32`` v4.1 generator from an ``nh=10`` v4.0 checkpoint
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm, weight_norm
from torchaudio.transforms import MelSpectrogram

SR_48K = 48000
HOP_48K = 480


def _kaiser_sinc_filter1d(cutoff: float, half_width: float, kernel_size: int) -> torch.Tensor:
    """Normalized low-pass windowed-sinc FIR kernel for 2x anti-aliased activation."""
    even = kernel_size % 2 == 0
    half_size = kernel_size // 2
    delta_f = 4.0 * half_width
    A = 2.285 * (half_size - 1) * math.pi * delta_f + 7.95
    if A > 50.0:
        beta = 0.1102 * (A - 8.7)
    elif A >= 21.0:
        beta = 0.5842 * (A - 21.0) ** 0.4 + 0.07886 * (A - 21.0)
    else:
        beta = 0.0
    window = torch.kaiser_window(kernel_size, beta=beta, periodic=False, dtype=torch.float64)
    if even:
        t = torch.arange(-half_size, half_size, dtype=torch.float64) + 0.5
    else:
        t = torch.arange(-half_size, half_size + 1, dtype=torch.float64)
    if cutoff == 0.0:
        return torch.zeros(kernel_size, dtype=torch.float32)
    # torch.sinc(x) = sin(pi * x) / (pi * x)
    filt = 2.0 * cutoff * window * torch.sinc(2.0 * cutoff * t)
    filt = filt / filt.sum().clamp_min(1e-12)
    return filt.to(torch.float32)


class Snake1d(nn.Module):
    """Per-channel learnable periodic Snake activation: x + sin^2(alpha * x) / alpha."""

    def __init__(self, channels: int):
        super().__init__()
        self.log_alpha = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.log_alpha.exp().clamp(0.05, 50.0)
        return x + (torch.sin(a * x) ** 2) / a


class AntiAliasedSnake1d(nn.Module):
    """BigVGAN-style 2x upsampled Snake activation with fixed Kaiser-sinc anti-aliasing FIR filters.

    Uses pure depthwise ConvTranspose1d / Conv1d so it maps 1-to-1 to MLX GPU kernels.
    """

    def __init__(self, channels: int, kernel_size: int = 12):
        super().__init__()
        assert kernel_size % 2 == 0 and kernel_size >= 6
        self.channels = channels
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2 - 1
        self.act = Snake1d(channels)
        filt = _kaiser_sinc_filter1d(cutoff=0.25, half_width=0.15, kernel_size=kernel_size)
        # Depthwise [C, 1, K] buffers (not trained; fixed linear-phase anti-aliasing filter)
        self.register_buffer("up_filt", (filt * 2.0).view(1, 1, kernel_size).repeat(channels, 1, 1))
        self.register_buffer("dn_filt", filt.view(1, 1, kernel_size).repeat(channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 2x zero-stuffing + sinc low-pass via conv_transpose1d (exact length 2*T)
        t_in = x.size(-1)
        up_w = self.up_filt.to(dtype=x.dtype)
        dn_w = self.dn_filt.to(dtype=x.dtype)
        # Pad 1 sample on each side to preserve boundary amplitude cleanly
        xp = F.pad(x, (1, 1), mode="replicate")
        x2 = F.conv_transpose1d(xp, up_w, stride=2, padding=self.pad, groups=self.channels)
        # Trim the 2 extra samples from each boundary -> exact 2*t_in
        x2 = x2[..., 2 : 2 + 2 * t_in]
        x2 = self.act(x2)
        # 2x anti-aliased decimation (exact length t_in)
        pad_l = (self.kernel_size - 2) // 2
        pad_r = self.kernel_size - 2 - pad_l
        x2p = F.pad(x2, (pad_l, pad_r), mode="replicate")
        out = F.conv1d(x2p, dn_w, stride=2, groups=self.channels)
        return out[..., :t_in]


class ConvNeXt1dBlock(nn.Module):
    """Linear-phase ConvNeXt1d context block (matches Stage-1/3.5 architecture)."""

    def __init__(self, dim: int, k: int = 7, mult: int = 2):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, k, padding=k // 2, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, dim * mult)
        self.pw2 = nn.Linear(dim * mult, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 1e-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x).transpose(1, 2)
        h = self.pw2(F.gelu(self.pw1(self.norm(h))))
        return x + (self.gamma * h).transpose(1, 2)


class CleanSineGen48k(nn.Module):
    """48 kHz phase-continuous harmonic + noise excitation with a smooth 19.5-22 kHz Nyquist taper.

    v4.0 defaults: ``nh=10, h_decay=1.15, uv_linear=False`` (no phase-locked harmonics above ~3 kHz).
    v4.1: ``nh=32, h_decay=0.35, uv_linear=True, noise_v=0.0004, noise_uv=0.006`` — full-band harmonics; the
    taper still zeroes every harmonic above 21.98 kHz, so no partial can fold back below Nyquist. ``uv_linear``
    replaces the 10 ms ``nearest`` voicing steps (a 100 Hz-periodic switching artefact) with a linear ramp.
    """

    def __init__(self, sr: int = SR_48K, hop: int = HOP_48K, nh: int = 10, amp: float = 0.1,
                 noise_v: float = 0.0015, noise_uv: float = 0.012, h_decay: float = 1.15,
                 uv_linear: bool = False):
        super().__init__()
        self.sr, self.hop, self.nh = sr, hop, nh
        self.noise_v, self.noise_uv = float(noise_v), float(noise_uv)
        self.h_decay = float(h_decay)
        self.uv_linear = bool(uv_linear)
        h = torch.arange(1, nh + 1, dtype=torch.float32)
        self.register_buffer("h_idx", h, persistent=False)
        self.register_buffer("h_amp", amp / (h ** self.h_decay), persistent=False)
        self.merge = nn.Linear(nh, 1)
        nn.init.constant_(self.merge.weight, 1.0 / nh)
        nn.init.zeros_(self.merge.bias)

    def forward(self, f0_100hz: torch.Tensor, uv_100hz: torch.Tensor) -> torch.Tensor:
        f0 = F.interpolate(f0_100hz.unsqueeze(1).float(), scale_factor=self.hop,
                           mode="linear", align_corners=False).squeeze(1)
        if self.uv_linear:
            uv = F.interpolate(uv_100hz.unsqueeze(1).float(), scale_factor=self.hop,
                               mode="linear", align_corners=False).squeeze(1).clamp(0.0, 1.0)
        else:
            uv = F.interpolate(uv_100hz.unsqueeze(1).float(), scale_factor=self.hop,
                               mode="nearest").squeeze(1)
        rad = (f0.double() / self.sr).cumsum(dim=1)
        if self.training:
            rad = rad + torch.rand(f0.size(0), 1, device=f0.device, dtype=torch.float64)
        freqs = f0.unsqueeze(-1) * self.h_idx
        # Smooth Nyquist taper between 19.5 kHz and 22.0 kHz (zero for every harmonic >= 21.98 kHz -> no aliasing)
        mask = ((self.sr * 0.458 - freqs) / 2500.0).clamp(0.0, 1.0)
        sines = torch.sin(2.0 * math.pi * (rad.unsqueeze(-1) * self.h_idx.double()).remainder(1.0).float())
        sines = sines * self.h_amp * mask * uv.unsqueeze(-1)
        noise_std = uv * self.noise_v + (1.0 - uv) * self.noise_uv
        sines = sines + torch.randn_like(sines) * noise_std.unsqueeze(-1)
        return torch.tanh(self.merge(sines)).transpose(1, 2)


class SnakeResBlockWN48k(nn.Module):
    """Multi-dilation residual block with optional Anti-Aliased Snake1d."""

    def __init__(self, ch: int, k: int = 3, dilations: Tuple[int, ...] = (1, 3, 5), anti_alias: bool = False):
        super().__init__()
        act_cls = AntiAliasedSnake1d if anti_alias else Snake1d
        self.a1 = nn.ModuleList([act_cls(ch) for _ in dilations])
        self.c1 = nn.ModuleList([
            weight_norm(nn.Conv1d(ch, ch, k, dilation=d, padding=(k * d - d) // 2)) for d in dilations
        ])
        self.a2 = nn.ModuleList([act_cls(ch) for _ in dilations])
        self.c2 = nn.ModuleList([
            weight_norm(nn.Conv1d(ch, ch, k, dilation=1, padding=(k - 1) // 2)) for _ in dilations
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for act1, c1, act2, c2 in zip(self.a1, self.c1, self.a2, self.c2):
            xt = c1(act1(x))
            xt = c2(act2(xt))
            x = x + xt
        return x


@dataclass
class MVCLarge48Config:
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
    # ---- excitation (defaults == v4.0, so v4.0 checkpoints without these keys rebuild identically)
    nh: int = 10              # v4.1: 32
    h_decay: float = 1.15     # v4.1: 0.35
    uv_linear: bool = False   # v4.1: True
    noise_v: float = 0.0015   # v4.1: 0.0004
    noise_uv: float = 0.012   # v4.1: 0.006

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("ups", "kernels", "resblock_kernels"):
            d[k] = list(d[k])
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "MVCLarge48Config":
        """Missing keys take the (v4.0) defaults; unknown keys from newer exporters are ignored."""
        known = {f.name for f in fields(cls)}
        dd = {k: v for k, v in dict(d).items() if k in known}
        for k in ("ups", "kernels", "resblock_kernels"):
            if k in dd:
                dd[k] = tuple(dd[k])
        return cls(**dd)

    @classmethod
    def v41(cls, **kwargs) -> "MVCLarge48Config":
        """v4.1 excitation preset (``nh=32, h_decay=0.35, uv_linear=True, noise_v=4e-4, noise_uv=6e-3``)."""
        base = dict(nh=32, h_decay=0.35, uv_linear=True, noise_v=0.0004, noise_uv=0.006)
        base.update(kwargs)
        return cls(**base)


class MVCBaseNet48k(nn.Module):
    """MVC-Large 48 kHz neural vocoder (~27M params at h=640, ctx=6)."""

    def __init__(self, cfg: MVCLarge48Config | None = None, **kwargs):
        super().__init__()
        if cfg is None:
            cfg = MVCLarge48Config(**kwargs)
        self.cfg = cfg
        prod_check = 1
        for u in cfg.ups:
            prod_check *= u
        assert prod_check == cfg.hop, f"prod(ups)={prod_check} != hop={cfg.hop}"

        self.spk_emb = nn.Embedding(cfg.num_speakers, cfg.spk_dim)
        nn.init.normal_(self.spk_emb.weight, std=0.05)
        self.cond_pre = nn.Linear(cfg.spk_dim, cfg.h)
        self.sine = CleanSineGen48k(sr=cfg.sr, hop=cfg.hop, nh=cfg.nh, noise_v=cfg.noise_v,
                                    noise_uv=cfg.noise_uv, h_decay=cfg.h_decay, uv_linear=cfg.uv_linear)
        self.in_proj = weight_norm(nn.Conv1d(cfg.in_dim + 2, cfg.h, 7, padding=3))
        self.ctx = nn.Sequential(*[ConvNeXt1dBlock(cfg.h, k=7, mult=2) for _ in range(cfg.ctx_blocks)])

        self.ups = nn.ModuleList()
        self.up_acts = nn.ModuleList()
        self.src_convs = nn.ModuleList()
        self.films = nn.ModuleList()
        self.resblocks = nn.ModuleList()

        ch = cfg.h
        prod = cfg.hop
        for stage_idx, (u, ku) in enumerate(zip(cfg.ups, cfg.kernels)):
            assert ku % u == 0 and (ku - u) % 2 == 0, f"bad kernel/stride: {ku}/{u}"
            prod //= u
            pu = (ku - u) // 2
            aa_up = stage_idx >= cfg.anti_alias_from_stage
            self.up_acts.append(AntiAliasedSnake1d(ch) if aa_up else Snake1d(ch))
            self.ups.append(weight_norm(nn.ConvTranspose1d(ch, ch // 2, ku, stride=u, padding=pu)))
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
            aa_rb = stage_idx >= cfg.anti_alias_from_stage
            self.resblocks.append(nn.ModuleList([
                SnakeResBlockWN48k(ch, k, anti_alias=aa_rb) for k in cfg.resblock_kernels
            ]))

        self.post_act = AntiAliasedSnake1d(ch) if cfg.anti_alias_from_stage <= len(cfg.ups) else Snake1d(ch)
        self.post = weight_norm(nn.Conv1d(ch, 1, 7, padding=3))

    def forward_with_emb(
        self,
        phone: torch.Tensor,
        f0: torch.Tensor,
        uv: torch.Tensor,
        emb: torch.Tensor,
        src: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """``src`` (``[B, 1, T*hop]``) overrides the internal excitation (diagnostics: ``measure_comb100_db``)."""
        f0_norm = ((f0.clamp_min(50.0).log() - 5.4) * uv).unsqueeze(-1)
        x = torch.cat((phone, f0_norm, uv.unsqueeze(-1)), dim=-1).transpose(1, 2)
        if src is None:
            src = self.sine(f0, uv)
        use_amp = x.is_cuda
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            x = self.ctx(self.in_proj(x) + self.cond_pre(emb).unsqueeze(-1))
            for act, up, sc, film, rbs in zip(self.up_acts, self.ups, self.src_convs, self.films, self.resblocks):
                x = up(act(x))
                s = sc(src)[..., : x.size(-1)]
                g, b = film(emb).chunk(2, dim=-1)
                x = (x + s) * (1.0 + g.unsqueeze(-1)) + b.unsqueeze(-1)
                x = sum(rb(x) for rb in rbs) / len(rbs)
            y = torch.tanh(self.post(self.post_act(x))).squeeze(1)
        return y.float()

    def forward(
        self,
        phone: torch.Tensor,
        f0: torch.Tensor,
        uv: torch.Tensor,
        spk_id: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward_with_emb(phone, f0, uv, self.spk_emb(spk_id))


# ===================================================================================== v4.1: comb removal + HF
def load_v40_to_v41(gen_v41: MVCBaseNet48k, v40_state: Dict[str, torch.Tensor], new_merge_w: float = 0.02) -> None:
    """Load an ``nh=10`` v4.0 state_dict into an ``nh>=10`` v4.1 generator (in place, strict).

    Every key must match by name and shape except ``sine.merge.weight`` ``[1, old_nh] -> [1, new_nh]``: the old
    columns are copied, the new harmonic columns start at ``new_merge_w`` (0.02); ``sine.merge.bias`` is kept.
    """
    own = gen_v41.state_dict()
    missing = sorted(set(own) - set(v40_state))
    unexpected = sorted(set(v40_state) - set(own))
    assert not missing and not unexpected, f"v4.0 -> v4.1 key mismatch: missing={missing} unexpected={unexpected}"
    merged: Dict[str, torch.Tensor] = {}
    for k, v in v40_state.items():
        tgt = own[k]
        if tuple(v.shape) == tuple(tgt.shape):
            merged[k] = v
            continue
        if k == "sine.merge.weight" and v.dim() == 2 and tgt.dim() == 2 and v.size(0) == tgt.size(0) \
                and v.size(1) <= tgt.size(1):
            w = torch.full(tuple(tgt.shape), float(new_merge_w), dtype=tgt.dtype)
            w[:, : v.size(1)] = v.to(dtype=tgt.dtype, device="cpu")
            merged[k] = w
            continue
        raise AssertionError(f"v4.0 -> v4.1 shape mismatch at {k}: {tuple(v.shape)} vs {tuple(tgt.shape)}")
    gen_v41.load_state_dict(merged, strict=True)


def _effective_up(up: nn.Module) -> Tuple[torch.Tensor, int]:
    """Effective ``[C_in, C_out, K]`` ConvTranspose1d weight (weight-norm resolved; Large-LoRA delta merged)."""
    base = getattr(up, "base", None)
    if base is not None and hasattr(up, "A") and hasattr(up, "B"):  # LoRAConv1d around a ConvTranspose1d
        delta = torch.einsum("ri,ork->iok", up.A[:, :, 0], up.B) * up.scale
        return base.weight + delta.to(base.weight.dtype), int(base.stride[0])
    return up.weight, int(up.stride[0])


def conv_transpose_phase_balance_loss(gen: MVCBaseNet48k) -> torch.Tensor:
    """Scale-invariant polyphase imbalance of every ``gen.ups`` ConvTranspose1d (mean over stages).

    For stride ``u`` and ``K = m*u`` the output phase ``p`` of a DC input is ``sum_j w[..., j*u + p]``. Unequal
    phase sums turn a constant (e.g. silent / unvoiced) feature into a stride-periodic ripple; through
    ``ups = (8, 6, 5, 2)`` these stack into the 480-sample = 100 Hz frame-rate comb. Zero iff all phase sums are
    equal for every (C_in, C_out). Static shapes, no host sync: CUDA-graph safe.
    """
    total = None
    n = 0
    for up in gen.ups:
        w, u = _effective_up(up)
        cin, cout, k = w.shape
        m = k // u
        w_r = w.float()[..., : m * u].reshape(cin, cout, m, u)
        phase_sum = w_r.sum(dim=2)  # [C_in, C_out, u]
        var = (phase_sum - phase_sum.mean(dim=-1, keepdim=True)).pow(2).mean()
        term = var / phase_sum.detach().pow(2).mean().clamp_min(1e-6)
        total = term if total is None else total + term
        n += 1
    return total / max(1, n)


class HighResLinearSTFTLoss48k(nn.Module):
    """Multi-resolution linear-frequency STFT loss @ 48 kHz (FP32, CUDA-graph safe).

    Per resolution: frequency-weighted log-magnitude L1 + relative linear-magnitude L1 (``|W(P-T)|_1 / |W T|_1``),
    with weight ``hf_weight`` (2.0) on ``hf_band`` (3-16 kHz) and 1.0 elsewhere. Linear bins (up to 11.7 Hz at
    n_fft=4096) resolve individual harmonics, so harmonic peaks / valleys and 100 Hz comb sidebands are scored
    directly (mel bands average them away).
    """

    RES: Tuple[Tuple[int, int], ...] = ((1024, 256), (2048, 480), (4096, 480))

    def __init__(self, sr: int = SR_48K, resolutions: Sequence[Tuple[int, int]] = RES,
                 hf_band: Tuple[float, float] = (3000.0, 16000.0), hf_weight: float = 2.0,
                 log_w: float = 1.0, lin_w: float = 1.0):
        super().__init__()
        self.resolutions = tuple((int(n), int(h)) for n, h in resolutions)
        self.log_w, self.lin_w = float(log_w), float(lin_w)
        for i, (n_fft, _) in enumerate(self.resolutions):
            self.register_buffer(f"win{i}", torch.hann_window(n_fft, dtype=torch.float32), persistent=False)
            f = torch.arange(n_fft // 2 + 1, dtype=torch.float32) * (sr / n_fft)
            w = torch.where((f >= hf_band[0]) & (f <= hf_band[1]), torch.full_like(f, float(hf_weight)),
                            torch.ones_like(f))
            self.register_buffer(f"fw{i}", (w / w.mean()).view(1, -1, 1), persistent=False)

    @staticmethod
    def _mag(x: torch.Tensor, n_fft: int, hop: int, win: torch.Tensor) -> torch.Tensor:
        spec = torch.stft(x, n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
        return torch.view_as_real(spec).pow(2).sum(-1).add(1e-9).sqrt()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        dev_type = pred.device.type if pred.device.type in ("cuda", "cpu") else "cpu"
        with torch.autocast(dev_type, enabled=False):
            p = pred.float().reshape(-1, pred.size(-1))
            t = target.float().reshape(-1, target.size(-1))
            loss = p.new_zeros(())
            for i, (n_fft, hop) in enumerate(self.resolutions):
                win = getattr(self, f"win{i}")
                fw = getattr(self, f"fw{i}")
                mp = self._mag(p, n_fft, hop, win)
                with torch.no_grad():
                    mt = self._mag(t, n_fft, hop, win)
                log_l = (fw * (mp.clamp_min(1e-5).log() - mt.clamp_min(1e-5).log()).abs()).mean()
                lin_l = (fw * (mp - mt).abs()).sum() / (fw * mt).sum().clamp_min(1e-6)
                loss = loss + self.log_w * log_l + self.lin_w * lin_l
            return loss / len(self.resolutions)


def comb100_db(y: torch.Tensor, sr: int = SR_48K, period: int = HOP_48K, seg_periods: int = 10,
               starts: Optional[Sequence[int]] = None, f_max: float = 20000.0, floor_dbfs: float = -100.0) -> float:
    """100 Hz (frame-rate) comb peak-to-valley ratio in dB of a mono waveform ``y``.

    Averages Hann power spectra of ``seg_periods * period``-sample segments (``starts`` default: every
    non-overlapping segment), so every multiple of ``sr / period`` (100 Hz) falls exactly on a bin. Peak = mean
    power on the 100 Hz-harmonic bins up to ``f_max``; valley = mean power half-way between them. Both get a
    ``floor_dbfs`` sinusoid-equivalent floor (default -100 dBFS), so a ripple below that floor reads ~0 dB and a
    perfectly periodic (noise-free) diagnostic signal still gives a finite, comparable number.
    """
    y = y.detach().float().flatten().cpu()
    n = int(seg_periods) * int(period)
    if starts is None:
        starts = list(range(0, max(0, y.numel() - n + 1), n))
    segs = [y[s : s + n] for s in starts if s >= 0 and s + n <= y.numel()]
    if not segs:
        return float("nan")
    x = torch.stack(segs).double()
    x = x - x.mean(dim=-1, keepdim=True)
    win = torch.hann_window(n, periodic=True, dtype=torch.float64)
    pw = (torch.fft.rfft(x * win, dim=-1).abs() / win.sum()).pow(2).mean(dim=0)  # sinusoid A -> (A/2)^2
    step = int(seg_periods)  # bins per 100 Hz
    k_max = int(min(f_max, sr / 2.0 - sr / period) // (sr / period))
    harm = torch.arange(1, k_max + 1) * step
    if step >= 2:
        valley = harm + step // 2
    else:
        raise ValueError("seg_periods must be >= 2")
    floor = (10.0 ** (floor_dbfs / 20.0) / 2.0) ** 2
    p_h = float(pw[harm].mean()) + floor
    p_v = float(pw[valley.clamp_max(pw.numel() - 1)].mean()) + floor
    return 10.0 * math.log10(p_h / p_v)


@torch.no_grad()
def measure_comb100_db(gen: MVCBaseNet48k, device: Optional[torch.device] = None, frames: int = 128,
                       skip: int = 32, spk_id: int = 0, seed: int = 0, floor_dbfs: float = -100.0) -> float:
    """No-grad 100 Hz comb diagnostic: constant unvoiced ``ph``, ``f0 = 0``, ``uv = 0`` and a zeroed ``src``.

    The input is time-invariant, so any 100 Hz-periodic structure in the interior (``skip`` frames trimmed per
    side, beyond the ConvNeXt / up-sampling receptive field) is the generator's own frame-rate comb.
    Returns :func:`comb100_db` over the interior (``frames - 2 * skip`` periods as one segment).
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
        src = torch.zeros(1, 1, frames * cfg.hop, device=device)
        y = gen.forward_with_emb(ph, f0, uv, gen.spk_emb(spk), src=src)[0].float()
        n_per = frames - 2 * skip
        return comb100_db(y, sr=cfg.sr, period=cfg.hop, seg_periods=n_per, starts=[skip * cfg.hop],
                          floor_dbfs=floor_dbfs)
    finally:
        gen.train(was_training)


# ===================================================================================== Critics (48 kHz)
class PeriodDiscriminator(nn.Module):
    def __init__(self, period: int):
        super().__init__()
        self.period = period
        chs = [1, 32, 128, 512, 1024, 1024]
        strides = [3, 3, 3, 3, 1]
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(chs[i], chs[i + 1], (5, 1), (strides[i], 1), padding=(2, 0)))
            for i in range(5)
        ])
        self.post = weight_norm(nn.Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        b, c, t = x.shape
        if t % self.period != 0:
            x = F.pad(x, (0, self.period - t % self.period), mode="reflect")
            t = x.size(-1)
        h = x.view(b, c, t // self.period, self.period)
        fmap: List[torch.Tensor] = []
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.1)
            fmap.append(h)
        h = self.post(h)
        fmap.append(h)
        return h.flatten(1, -1), fmap


class MultiBandSTFTSubDisc(nn.Module):
    """Complex STFT discriminator split into 5 frequency sub-bands (0-24 kHz @ 48 kHz)."""

    # Normalized frequency bin fractions covering:
    #   0.0-2.4 kHz, 2.4-6.0 kHz, 6.0-12.0 kHz, 12.0-18.0 kHz, 18.0-24.0 kHz
    BANDS: Tuple[Tuple[float, float], ...] = (
        (0.00, 0.10),
        (0.10, 0.25),
        (0.25, 0.50),
        (0.50, 0.75),
        (0.75, 1.00),
    )

    def __init__(self, n_fft: int, hop: int, win: int, ch: int = 32):
        super().__init__()
        self.n_fft, self.hop, self.win = n_fft, hop, win
        self.register_buffer("window", torch.hann_window(win), persistent=False)
        n_bins = n_fft // 2 + 1
        self.band_slices = [
            (int(round(lo * n_bins)), max(int(round(lo * n_bins)) + 2, int(round(hi * n_bins))))
            for lo, hi in self.BANDS
        ]
        self.band_convs = nn.ModuleList([
            nn.ModuleList([
                spectral_norm(nn.Conv2d(2, ch, (3, 7), padding=(1, 3))),
                spectral_norm(nn.Conv2d(ch, ch, (3, 7), stride=(1, 2), padding=(1, 3))),
                spectral_norm(nn.Conv2d(ch, ch, (3, 7), stride=(1, 2), padding=(1, 3))),
                spectral_norm(nn.Conv2d(ch, ch, (3, 5), stride=(1, 2), padding=(1, 2))),
                spectral_norm(nn.Conv2d(ch, ch, (3, 3), padding=(1, 1))),
            ])
            for _ in self.band_slices
        ])
        self.post = spectral_norm(nn.Conv2d(ch, 1, (3, 3), padding=(1, 1)))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        # x: [B, 1, T]
        spec = torch.stft(
            x.squeeze(1).float(),
            self.n_fft,
            hop_length=self.hop,
            win_length=self.win,
            window=self.window,
            return_complex=True,
        )
        # [B, 2, F, T_frames] -> [B, 2, T_frames, F]
        ri = torch.view_as_real(spec).permute(0, 3, 2, 1).contiguous()
        fmap: List[torch.Tensor] = []
        outs: List[torch.Tensor] = []
        for (b0, b1), tower in zip(self.band_slices, self.band_convs):
            h = ri[..., b0:b1]
            for conv in tower:
                h = F.leaky_relu(conv(h), 0.1)
                fmap.append(h)
            outs.append(h)
        cat = torch.cat(outs, dim=-1)
        out = self.post(cat)
        fmap.append(out)
        return out.flatten(1, -1), fmap


class BalancedCritics48k(nn.Module):
    """MPD (5 periods) + Multi-Band Complex STFT Discriminator (5 scales @ 48 kHz)."""

    def __init__(self):
        super().__init__()
        self.mpd = nn.ModuleList([PeriodDiscriminator(p) for p in (2, 3, 5, 7, 11)])
        self.mbstft = nn.ModuleList([
            MultiBandSTFTSubDisc(2048, 512, 2048, ch=32),
            MultiBandSTFTSubDisc(1024, 256, 1024, ch=32),
            MultiBandSTFTSubDisc(512, 128, 512, ch=32),
            MultiBandSTFTSubDisc(256, 64, 256, ch=24),
            MultiBandSTFTSubDisc(128, 32, 128, ch=24),
        ])

    def _run(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], List[List[torch.Tensor]]]:
        outs, fmaps = [], []
        for d in self.mpd:
            o, f = d(x)
            outs.append(o)
            fmaps.append(f)
        for d in self.mbstft:
            o, f = d(x)
            outs.append(o)
            fmaps.append(f)
        return outs, fmaps

    def d_loss(self, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
        r_outs, _ = self._run(real)
        f_outs, _ = self._run(fake.detach())
        loss = real.new_zeros(())
        for ro, fo in zip(r_outs, f_outs):
            loss = loss + F.mse_loss(ro, torch.ones_like(ro)) + F.mse_loss(fo, torch.zeros_like(fo))
        return loss / len(r_outs)

    def g_loss(self, real: torch.Tensor, fake: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            _, r_fmaps = self._run(real)
        f_outs, f_fmaps = self._run(fake)
        adv = real.new_zeros(())
        fm = real.new_zeros(())
        for fo, rfm, ffm in zip(f_outs, r_fmaps, f_fmaps):
            adv = adv + F.mse_loss(fo, torch.ones_like(fo))
            for rf, ff in zip(rfm, ffm):
                fm = fm + F.l1_loss(ff, rf.detach())
        n = len(f_outs)
        return adv / n, fm / n

    def forward(self, real: torch.Tensor, fake: torch.Tensor, mode: str = "d"):
        """DDP-safe entry point so all discriminator gradients AllReduce properly."""
        if mode == "d":
            return self.d_loss(real, fake)
        if mode == "g":
            return self.g_loss(real, fake)
        raise ValueError(f"Unknown mode={mode!r}")


class MultiResMel48k(nn.Module):
    """5-scale 48 kHz Multi-Resolution Log-Mel loss (supports band-limited f_max for 24 kHz targets)."""

    SCALES: Tuple[Tuple[int, int, int, int], ...] = (
        (4096, 480, 4096, 128),
        (2048, 240, 2048, 80),
        (1024, 120, 1024, 64),
        (512, 60, 512, 40),
        (256, 32, 256, 24),
    )

    def __init__(self, sr: int = SR_48K, f_max: float = 24000.0):
        super().__init__()
        self.mels = nn.ModuleList([
            MelSpectrogram(
                sample_rate=sr,
                n_fft=n_fft,
                win_length=win,
                hop_length=hop,
                f_min=20.0,
                f_max=min(f_max, sr / 2.0),
                n_mels=n_mels,
                power=1.0,
                normalized=False,
            )
            for n_fft, hop, win, n_mels in self.SCALES
        ])

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.float()
        t = target.float()
        loss = p.new_zeros(())
        for m in self.mels:
            mp = torch.log(m(p).clamp_min(1e-5))
            mt = torch.log(m(t).clamp_min(1e-5))
            loss = loss + F.l1_loss(mp, mt)
        return loss / len(self.mels)


# ===================================================================================== Large-LoRA (Mode A)
class LoRAConv1d(nn.Module):
    """Zero-initialized low-rank adapter for Conv1d / ConvTranspose1d (exact drop-in mergeable)."""

    def __init__(self, base: nn.Module, r: int = 64, alpha: float = 64.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = alpha / float(r)
        self.is_transpose = isinstance(base, nn.ConvTranspose1d)
        k = base.kernel_size[0]
        dev = next(base.parameters()).device
        if self.is_transpose:
            # base: [C_in, C_out, K]
            self.A = nn.Parameter(torch.randn(r, base.in_channels, 1, device=dev) * (1.0 / math.sqrt(base.in_channels)))
            self.B = nn.Parameter(torch.zeros(base.out_channels, r, k, device=dev))
        else:
            # base: [C_out, C_in, K]
            self.A = nn.Parameter(torch.randn(r, base.in_channels, k, device=dev) * (1.0 / math.sqrt(base.in_channels * k)))
            self.B = nn.Parameter(torch.zeros(base.out_channels, r, 1, device=dev))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self.is_transpose:
            h = F.conv1d(x, self.A.to(x.dtype))
            dy = F.conv_transpose1d(
                h,
                self.B.transpose(0, 1).to(x.dtype),
                stride=self.base.stride,
                padding=self.base.padding,
                output_padding=self.base.output_padding,
                dilation=self.base.dilation,
            )
        else:
            h = F.conv1d(
                x,
                self.A.to(x.dtype),
                stride=self.base.stride,
                padding=self.base.padding,
                dilation=self.base.dilation,
            )
            dy = F.conv1d(h, self.B.to(x.dtype))
        return y + dy * self.scale


def inject_large_lora(model: MVCBaseNet48k, r: int = 64, alpha: float = 64.0) -> List[nn.Parameter]:
    """Inject Large-LoRA (r=64) across in_proj, ups, all resblocks, post, plus trainable FiLMs & cond_pre."""
    for p in model.parameters():
        p.requires_grad_(False)
    trainable: List[nn.Parameter] = []

    def _wrap_conv(parent: nn.Module, name: str) -> None:
        layer = getattr(parent, name)
        if isinstance(layer, (nn.Conv1d, nn.ConvTranspose1d)) and layer.groups == 1:
            wrapped = LoRAConv1d(layer, r=r, alpha=alpha)
            setattr(parent, name, wrapped)
            trainable.extend([wrapped.A, wrapped.B])

    _wrap_conv(model, "in_proj")
    for i in range(len(model.ups)):
        wrapped = LoRAConv1d(model.ups[i], r=r, alpha=alpha)
        model.ups[i] = wrapped
        trainable.extend([wrapped.A, wrapped.B])
    for stage_rbs in model.resblocks:
        for rb in stage_rbs:
            for seq_name in ("c1", "c2"):
                seq = getattr(rb, seq_name)
                for idx in range(len(seq)):
                    wrapped = LoRAConv1d(seq[idx], r=r, alpha=alpha)
                    seq[idx] = wrapped
                    trainable.extend([wrapped.A, wrapped.B])
    _wrap_conv(model, "post")

    for mod in (model.cond_pre, *model.films):
        for p in mod.parameters():
            p.requires_grad_(True)
            trainable.append(p)
    return trainable
