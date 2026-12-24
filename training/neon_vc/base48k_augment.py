"""Frontend-only augmentation of ``w16_content`` (design v2 §3.3). Targets / spec / pitch stay 100 % clean.

Per sample, an explicit mutually exclusive mixture:

* Branch A (``p_clean``, default 0.45): sinc 48 k -> 16 k, untouched.
* Branch B: (1) Swift linear decimation instead of sinc (``p_linear``), (2) Cepstral-envelope VTLP formant warp
  (``p_vtlp``), (3) 6-knot mic EQ +- optional 1st-order HPF (``p_eq``), (4) gain jitter (``p_gain``), (5) pink / white
  noise at 18-35 dB SNR (``p_noise``), (6) light early reflections RT60 0.05-0.18 s (``p_reverb``), then a peak
  safety guard (rescale to 0.99 if the peak exceeds 1) and ``clamp(-1, 1)``.

Every transform is length-, time- and F0-preserving (no resampling-based "formant jitter", no ``pitchf`` jitter).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Dict, Optional, Tuple

import torch
from torch.nn import functional as F

from neon_vc.base48k_frontend import SR16, sinc_48k_to_16k, swift_linear_resample

EQ_KNOTS_HZ = (80.0, 250.0, 800.0, 2000.0, 4500.0, 7500.0)


@dataclass
class AugConfig:
    p_clean: float = 0.45
    p_linear: float = 0.45
    p_vtlp: float = 0.65
    p_eq: float = 0.55
    p_gain: float = 0.65
    p_noise: float = 0.36
    p_reverb: float = 0.18
    vtlp_alpha: Tuple[float, float] = (0.85, 1.15)
    vtlp_knee_hz: float = 6800.0
    vtlp_lifter: int = 24
    eq_db: float = 5.0
    p_hpf: float = 0.5
    hpf_hz: Tuple[float, float] = (60.0, 140.0)
    gain_db: Tuple[float, float] = (-12.0, 6.0)
    snr_db: Tuple[float, float] = (18.0, 35.0)
    rt60_s: Tuple[float, float] = (0.05, 0.18)
    drr_db: Tuple[float, float] = (10.0, 20.0)

    @classmethod
    def disabled(cls) -> "AugConfig":
        return cls(p_clean=1.0)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    @classmethod
    def field_names(cls):
        return [f.name for f in fields(cls)]


def _u(g: torch.Generator, lo: float, hi: float) -> float:
    return lo + (hi - lo) * float(torch.rand((), generator=g))


def _p(g: torch.Generator, p: float) -> bool:
    return p > 0 and float(torch.rand((), generator=g)) < p


# --------------------------------------------------------------------------------------------- transforms (1-D, 16 kHz)


def vtlp_cepstral(x: torch.Tensor, alpha: float, knee_hz: float = 6800.0, lifter: int = 24, n_fft: int = 512,
                  hop: int = 160, win: int = 400, sr: int = SR16) -> torch.Tensor:
    """Warp the cepstrally-smoothed spectral envelope by ``alpha`` while keeping the fine (harmonic) structure and the
    phase -> vocal-tract-length shift with identical length, timing and F0."""
    n = x.shape[-1]
    window = torch.hann_window(win, device=x.device)
    X = torch.stft(x.float(), n_fft, hop, win, window=window, center=True, return_complex=True)  # [F, T]
    mag = X.abs()
    logm = torch.log(mag + 1e-7)
    cep = torch.fft.irfft(logm, n=n_fft, dim=0)  # real cepstrum per frame
    lift = torch.zeros(n_fft, device=x.device)
    lift[:lifter] = 1.0
    lift[n_fft - lifter + 1:] = 1.0
    env = torch.exp(torch.fft.rfft(cep * lift[:, None], dim=0).real)  # [F, T]
    fine = mag / (env + 1e-7)
    nyq = sr / 2.0
    freqs = torch.linspace(0.0, nyq, env.shape[0], device=x.device)
    f0 = min(knee_hz, nyq * 0.95)
    src = torch.where(freqs <= f0, alpha * freqs, alpha * f0 + (nyq - alpha * f0) * (freqs - f0) / (nyq - f0))
    pos = (src / nyq * (env.shape[0] - 1)).clamp(0, env.shape[0] - 1)
    lo = pos.floor().long()
    hi = (lo + 1).clamp(max=env.shape[0] - 1)
    w = (pos - lo.float())[:, None]
    env_w = env[lo] * (1.0 - w) + env[hi] * w
    Y = torch.polar(fine * env_w, torch.angle(X))
    return torch.istft(Y, n_fft, hop, win, window=window, center=True, length=n)


def _fft_filter(x: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    """Zero-phase FFT filter (2N zero padding, no circular wrap). ``gain`` is the magnitude at ``rfftfreq(2N)``."""
    n = x.shape[-1]
    X = torch.fft.rfft(x, n=2 * n)
    return torch.fft.irfft(X * gain, n=2 * n)[..., :n]


def mic_eq(x: torch.Tensor, g: torch.Generator, eq_db: float = 5.0, p_hpf: float = 0.5,
           hpf_hz: Tuple[float, float] = (60.0, 140.0), sr: int = SR16) -> torch.Tensor:
    n = x.shape[-1]
    freqs = torch.fft.rfftfreq(2 * n, 1.0 / sr).to(x.device)
    knots = torch.tensor(EQ_KNOTS_HZ, device=x.device)
    gains_db = (torch.rand(len(EQ_KNOTS_HZ), generator=g) * 2.0 - 1.0).to(x.device) * eq_db
    lf = torch.log(freqs.clamp_min(knots[0]))
    lk = torch.log(knots)
    idx = torch.searchsorted(lk, lf).clamp(1, len(EQ_KNOTS_HZ) - 1)
    w = ((lf - lk[idx - 1]) / (lk[idx] - lk[idx - 1])).clamp(0.0, 1.0)
    gdb = gains_db[idx - 1] * (1.0 - w) + gains_db[idx] * w
    gain = 10.0 ** (gdb / 20.0)
    if _p(g, p_hpf):
        fc = _u(g, *hpf_hz)
        gain = gain * freqs / torch.sqrt(freqs ** 2 + fc ** 2)
    return _fft_filter(x, gain)


def colored_noise(n: int, g: torch.Generator, pink_mix: float, device) -> torch.Tensor:
    white = torch.randn(n, generator=g).to(device)
    W = torch.fft.rfft(white)
    f = torch.arange(W.shape[0], device=device).clamp_min(1).float()
    pink = torch.fft.irfft(W / torch.sqrt(f), n=n)
    pink = pink / (pink.std() + 1e-9)
    white = white / (white.std() + 1e-9)
    return pink_mix * pink + (1.0 - pink_mix) * white


def add_noise(x: torch.Tensor, g: torch.Generator, snr_db: float) -> torch.Tensor:
    p_sig = x.pow(2).mean().clamp_min(1e-10)
    nz = colored_noise(x.shape[-1], g, _u(g, 0.0, 1.0), x.device)
    return x + nz * torch.sqrt(p_sig / (10.0 ** (snr_db / 10.0)) / nz.pow(2).mean().clamp_min(1e-12))


def early_reflections(x: torch.Tensor, g: torch.Generator, rt60: float, drr_db: float, sr: int = SR16) -> torch.Tensor:
    """Direct path (unit, zero delay -> no time shift) + exponentially decaying noise tail at the requested DRR."""
    n_ir = max(2, int(rt60 * sr))
    t = torch.arange(n_ir, dtype=torch.float32) / sr
    tail = torch.randn(n_ir, generator=g) * torch.exp(-6.9078 * t / rt60)
    tail[0] = 0.0
    tail = tail * math.sqrt(10.0 ** (-drr_db / 10.0) / float(tail.pow(2).sum().clamp_min(1e-12)))
    ir = tail.to(x.device)
    ir[0] = 1.0
    n = x.shape[-1]
    m = n + n_ir
    return torch.fft.irfft(torch.fft.rfft(x, n=m) * torch.fft.rfft(ir, n=m), n=m)[:n]


# --------------------------------------------------------------------------------------------- mixture


def augment_w16(w48: torch.Tensor, cfg: AugConfig, g: torch.Generator,
                log: Optional[Dict[str, int]] = None) -> torch.Tensor:
    """One 48 kHz window ``[N48]`` -> augmented 16 kHz content input ``[N48 // 3]`` (same length, time-aligned)."""
    n16 = w48.shape[-1] // 3

    def _mark(k: str) -> None:
        if log is not None:
            log[k] = log.get(k, 0) + 1

    if _p(g, cfg.p_clean):
        _mark("clean")
        return sinc_48k_to_16k(w48)
    _mark("perturbed")
    if _p(g, cfg.p_linear):
        _mark("linear")
        x = swift_linear_resample(w48.float())[:n16]
        x = F.pad(x, (0, n16 - x.shape[-1]))
    else:
        x = sinc_48k_to_16k(w48)
    if _p(g, cfg.p_vtlp):
        _mark("vtlp")
        x = vtlp_cepstral(x, _u(g, *cfg.vtlp_alpha), cfg.vtlp_knee_hz, cfg.vtlp_lifter)
    if _p(g, cfg.p_eq):
        _mark("eq")
        x = mic_eq(x, g, cfg.eq_db, cfg.p_hpf, cfg.hpf_hz)
    if _p(g, cfg.p_gain):
        _mark("gain")
        x = x * (10.0 ** (_u(g, *cfg.gain_db) / 20.0))
    if _p(g, cfg.p_noise):
        _mark("noise")
        x = add_noise(x, g, _u(g, *cfg.snr_db))
    if _p(g, cfg.p_reverb):
        _mark("reverb")
        x = early_reflections(x, g, _u(g, *cfg.rt60_s), _u(g, *cfg.drr_db))
    pk = float(x.abs().max())
    if pk > 1.0:  # peak safety guard before the final clamp
        _mark("peak_guard")
        x = x * (0.99 / pk)
    return x.clamp(-1.0, 1.0).contiguous()


def add_aug_args(ap) -> None:
    d = AugConfig()
    for name in ("p_clean", "p_linear", "p_vtlp", "p_eq", "p_gain", "p_noise", "p_reverb"):
        ap.add_argument(f"--aug-{name.replace('_', '-')}", type=float, default=getattr(d, name))
    ap.add_argument("--aug-gain-db", type=float, nargs=2, default=list(d.gain_db))
    ap.add_argument("--no-aug", action="store_true", help="disable every augmentation (100 %% clean branch)")
    ap.add_argument("--no-vtlp", action="store_true", help="VTLP off (pilot ablation)")
    ap.add_argument("--no-linear-decimation", action="store_true")
    ap.add_argument("--no-reverb", action="store_true")
    ap.add_argument("--no-noise", action="store_true")


def aug_config_from_args(args) -> AugConfig:
    if args.no_aug:
        return AugConfig.disabled()
    cfg = AugConfig(p_clean=args.aug_p_clean, p_linear=args.aug_p_linear, p_vtlp=args.aug_p_vtlp, p_eq=args.aug_p_eq,
                    p_gain=args.aug_p_gain, p_noise=args.aug_p_noise, p_reverb=args.aug_p_reverb,
                    gain_db=tuple(args.aug_gain_db))
    if args.no_vtlp:
        cfg.p_vtlp = 0.0
    if args.no_linear_decimation:
        cfg.p_linear = 0.0
    if args.no_reverb:
        cfg.p_reverb = 0.0
    if args.no_noise:
        cfg.p_noise = 0.0
    return cfg
