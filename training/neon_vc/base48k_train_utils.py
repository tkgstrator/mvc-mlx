"""Model-side helpers for ``scripts/train_mvc_v6_base_jp.py`` (design v2 §2.2, §4).

Applio import, empirical-shell ``emb_g`` init + Step-0 audit, Phase 0 / Phase 1 parameter groups and schedules, FP32
EMA, D-branch statistics, ``val_seen`` evaluation (posterior / prior mel L1 at ``z_scale = 0.35``, KL, standardised
residual, 3-10 kHz SFM) and exporter-compatible checkpoint I/O.
"""
from __future__ import annotations

import copy
import math
import sys
import types
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch
from torch.nn import functional as F

SR48, HOP48 = 48000, 480
SEG_SLICE = 36
COND_LAYERS = ("enc_q.enc.cond_layer", "flow.flows.0.enc.cond_layer", "flow.flows.2.enc.cond_layer",
               "flow.flows.4.enc.cond_layer", "flow.flows.6.enc.cond_layer", "dec.cond")
PHASE0_TRAINABLE = ("emb_g.", "enc_p.", "enc_q.", "flow.", "dec.cond.")


# --------------------------------------------------------------------------------------------- Applio


def import_applio(applio_root: str) -> types.SimpleNamespace:
    """Import the Applio modules used for training from ``applio_root`` (no hardcoded paths)."""
    root = str(Path(applio_root).resolve())
    if not (Path(root) / "rvc" / "lib" / "algorithm" / "synthesizers.py").is_file():
        raise FileNotFoundError(f"--applio-root {root} does not contain rvc/lib/algorithm/synthesizers.py")
    if root not in sys.path:
        sys.path.insert(0, root)
    from neon_vc.mvc_rmvpe import _ensure_librosa_mel_shim

    _ensure_librosa_mel_shim()
    for name in ("script", "export", "ignore", "unused"):  # TorchScript decorators removed in recent torch builds
        if not hasattr(torch.jit, name):
            setattr(torch.jit, name, lambda fn=None, *a, **k: fn if fn is not None else (lambda f: f))
    from rvc.lib.algorithm.commons import slice_segments
    from rvc.lib.algorithm.discriminators import MultiPeriodDiscriminator
    from rvc.lib.algorithm.synthesizers import Synthesizer
    from rvc.train.losses import discriminator_loss, feature_loss, generator_loss, kl_loss
    from rvc.train.mel_processing import mel_spectrogram_torch, spectrogram_torch

    return types.SimpleNamespace(Synthesizer=Synthesizer, MultiPeriodDiscriminator=MultiPeriodDiscriminator,
                                 slice_segments=slice_segments, discriminator_loss=discriminator_loss,
                                 feature_loss=feature_loss, generator_loss=generator_loss, kl_loss=kl_loss,
                                 mel=mel_spectrogram_torch, spec=spectrogram_torch)


def build_synthesizer(ap, n_spk: int, upsample_initial_channel: int = 512):
    return ap.Synthesizer(1025, SEG_SLICE, 192, 192, 768, 2, 6, 3, 0, "1", [3, 7, 11], [[1, 3, 5]] * 3,
                          [12, 10, 2, 2], upsample_initial_channel, [24, 20, 4, 4], n_spk, 256, sr=SR48, use_f0=True,
                          text_enc_hidden_dim=768, vocoder="HiFi-GAN")


def load_discriminator(ap, state: Optional[Mapping], versions: Sequence[str] = ("v2", "v1", "v3")):
    """Build ``MultiPeriodDiscriminator`` whose topology matches ``state`` (strict load); random init if ``None``."""
    errors = []
    for v in versions:
        net_d = ap.MultiPeriodDiscriminator(use_spectral_norm=False, version=v)
        if state is None:
            return net_d
        try:
            net_d.load_state_dict(state, strict=True)
            return net_d
        except RuntimeError as e:
            errors.append(f"{v}: {str(e)[:120]}")
    raise RuntimeError("f0D48k does not match any MultiPeriodDiscriminator version: " + " | ".join(errors))


def strip_prefixes(sd: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    from neon_vc.mvc_v6_vits48_mlx import normalize_state_keys

    return normalize_state_keys(sd)


# --------------------------------------------------------------------------------------------- emb_g shell init


def shell_init_emb_g(w_pre: torch.Tensor, n_spk: int, gen: torch.Generator, eps_scale: float = 0.05,
                     min_norm: float = 1.0) -> Dict[str, torch.Tensor]:
    """Round-robin real pretrained rows + ``eps_scale * sigma_g * N(0, I)``, renormalised to the source row norm."""
    w_pre = w_pre.detach().double().cpu()
    valid = w_pre[w_pre.norm(dim=1) >= min_norm]
    if valid.shape[0] == 0:
        raise ValueError("no pretrained emb_g rows with norm >= min_norm")
    sigma = valid.std(dim=0)
    reps = -(-n_spk // valid.shape[0])
    perm = torch.cat([torch.randperm(valid.shape[0], generator=gen) for _ in range(reps)])[:n_spk]
    src = valid[perm]
    eps = torch.randn(n_spk, w_pre.shape[1], generator=gen, dtype=torch.float64)
    e = src + eps_scale * sigma[None] * eps
    e = e / e.norm(dim=1, keepdim=True) * src.norm(dim=1, keepdim=True)
    return {"weight": e.float(), "source_rows": perm, "valid_rows": valid.float()}


def _cond_out_norm(net_g, name: str, g: torch.Tensor) -> torch.Tensor:
    mod = net_g.get_submodule(name)
    with torch.no_grad():
        return mod(g.unsqueeze(-1).to(next(mod.parameters()).device)).squeeze(-1).norm(dim=1).cpu()


def audit_emb_g(net_g, init: Mapping[str, torch.Tensor], norm_tol: float = 0.05, proj_tol: float = 0.10,
                required_layers: Sequence[str] = COND_LAYERS) -> Dict:
    """Step-0 check of the shell-initialised ``emb_g``.

    * median ``||e_s||`` within ``norm_tol`` of the pretrained median;
    * EVERY conditioning layer (``enc_q`` + all ``flow`` cond layers + ``dec.cond``) must exist -- a missing layer fails
      the audit instead of being skipped;
    * per layer, the MEAN projected norm ``mean_s ||P e_s||`` must lie within ``proj_tol`` of the mean projected norm of
      the FULL pretrained ``f0G48k`` reference population ``mean_r ||P w_r||`` (median matched-row ratio is reported).
    """
    e, src, ref = init["weight"], init["valid_rows"][init["source_rows"]], init["valid_rows"]
    rep: Dict[str, object] = {"emb_norm_p50": float(e.norm(dim=1).median()),
                              "pretrained_norm_p50": float(ref.norm(dim=1).median()), "missing_layers": []}
    ok = abs(rep["emb_norm_p50"] / rep["pretrained_norm_p50"] - 1.0) <= norm_tol
    for name in required_layers:
        try:
            a, b, r = _cond_out_norm(net_g, name, e), _cond_out_norm(net_g, name, src), _cond_out_norm(net_g, name, ref)
        except AttributeError:
            rep["missing_layers"].append(name)
            ok = False
            continue
        mean_ratio = float(a.mean() / r.mean().clamp_min(1e-9))
        rep[name] = {"new_mean": float(a.mean()), "pretrained_mean": float(r.mean()), "mean_ratio": mean_ratio,
                     "median_matched_ratio": float((a / b.clamp_min(1e-9)).median())}
        ok = ok and abs(mean_ratio - 1.0) <= proj_tol
    rep["ok"] = bool(ok)
    return rep


def emb_norm_stats(emb: torch.Tensor) -> Dict[str, float]:
    n = emb.detach().float().norm(dim=1)
    return {"emb_g_norm_min": float(n.min()), "emb_g_norm_p50": float(n.median()),
            "emb_g_norm_p95": float(torch.quantile(n, 0.95)), "emb_g_norm_max": float(n.max())}


# --------------------------------------------------------------------------------------------- param groups / schedules


def set_phase0_trainable(net_g) -> None:
    for n, p in net_g.named_parameters():
        p.requires_grad_(n.startswith(PHASE0_TRAINABLE))


def g_param_groups(net_g, lr_body: float, lr_emb: float, wd_body: float = 0.0) -> List[Dict]:
    emb = [p for n, p in net_g.named_parameters() if n.startswith("emb_g.") and p.requires_grad]
    body = [p for n, p in net_g.named_parameters() if not n.startswith("emb_g.") and p.requires_grad]
    return [{"params": body, "lr": lr_body, "weight_decay": wd_body, "name": "body"},
            {"params": emb, "lr": lr_emb, "weight_decay": 0.0, "name": "emb_g"}]


def phase1_lambda(warmup: int, total: int, min_ratio: float):
    """Linear ``0 -> 1`` over ``warmup`` Phase-1 steps, then cosine to ``min_ratio`` at ``total``."""
    def f(k: int) -> float:
        k = k + 1  # LambdaLR calls with the number of completed scheduler steps
        if k <= warmup:
            return k / max(1, warmup)
        t = min(1.0, (k - warmup) / max(1, total - warmup))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * t))
    return f


def adv_weight(phase1_step: int, ramp_steps: int) -> float:
    return 1.0 if ramp_steps <= 0 else min(1.0, phase1_step / ramp_steps)


# --------------------------------------------------------------------------------------------- EMA


def make_ema(net_g, factory=None) -> torch.nn.Module:
    """FP32 EMA copy. ``factory`` (fresh module + ``load_state_dict``) avoids ``deepcopy`` of weight-norm
    parametrizations, which fails once DDP / autograd has materialised non-leaf parametrized weights."""
    if factory is None:
        ema = copy.deepcopy(net_g)
    else:
        ema = factory().to(next(net_g.parameters()).device)
        ema.load_state_dict(net_g.state_dict(), strict=True)
    ema = ema.float().eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema


@torch.no_grad()
def update_ema(ema, net_g, phase1_step: int) -> float:
    beta = min(0.999, (1.0 + phase1_step) / (10.0 + phase1_step))
    for pe, p in zip(ema.parameters(), net_g.parameters()):
        pe.mul_(beta).add_(p.detach().float(), alpha=1.0 - beta)
    for be, b in zip(ema.buffers(), net_g.buffers()):
        be.copy_(b)
    return beta


# --------------------------------------------------------------------------------------------- diagnostics


def d_branch_means(y_d: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.stack([d.detach().float().mean() for d in y_d])


def grad_norm(params) -> float:
    gs = [p.grad.detach().float().norm() for p in params if p.grad is not None]
    return float(torch.stack(gs).norm()) if gs else 0.0


def component_grad_norms(losses: Mapping[str, torch.Tensor], groups: Mapping[str, Sequence[torch.nn.Parameter]]) -> Dict:
    """``{f"gn_{loss}_{group}"}`` via ``torch.autograd.grad`` (no ``.grad`` accumulation, no DDP reducer hooks)."""
    out = {}
    for ln, loss in losses.items():
        if not torch.is_tensor(loss) or not loss.requires_grad:
            continue
        for gn, params in groups.items():
            ps = [p for p in params if p.requires_grad]
            if not ps:
                continue
            gs = torch.autograd.grad(loss, ps, retain_graph=True, allow_unused=True)
            gs = [g.float().norm() for g in gs if g is not None]
            out[f"gn_{ln}_{gn}"] = float(torch.stack(gs).norm()) if gs else 0.0
    return out


def sfm_3_10k(y: torch.Tensor, voiced: Optional[torch.Tensor] = None) -> float:
    """3-10 kHz spectral flatness, numerically aligned with :func:`neon_vc.base48k_metrics.sfm_3_10k`: periodic Hann
    STFT 2048 / 480 with ZERO centre padding, and frame RMS (960 / 480) with the same zero centre padding (frame ``t`` of
    both is centred on sample ``480 t``), active = RMS > -35 dB, optionally AND voiced."""
    y = y.float().reshape(-1)
    win = torch.hann_window(2048, periodic=True, device=y.device)
    P = torch.stft(y, 2048, 480, 2048, window=win, center=True, pad_mode="constant",
                   return_complex=True).abs().pow(2).T  # [T, F]
    rms = F.pad(y, (480, 480)).unfold(0, 960, 480).pow(2).mean(1).sqrt()
    T = min(P.shape[0], rms.shape[0]) if voiced is None else min(P.shape[0], rms.shape[0], voiced.shape[0])
    mask = 20.0 * torch.log10(rms[:T].clamp_min(1e-10)) > -35.0
    if voiced is not None:
        mask = mask & (voiced[:T].to(mask.device) > 0.5)
    if mask.sum() < 3:
        return float("nan")
    f = torch.fft.rfftfreq(2048, 1.0 / SR48).to(y.device)
    Pb = P[:T][mask][:, (f >= 3000) & (f <= 10000)].double() + 1e-12
    return float((torch.exp(torch.log(Pb).mean(1)) / Pb.mean(1)).mean())


# --------------------------------------------------------------------------------------------- validation


@torch.no_grad()
def validate_seen(net_g, ap, batches: Sequence[Mapping], z_scale: float = 0.35, seed: int = 1234) -> Dict[str, float]:
    """Paired seen-speaker validation on precomputed full-clip features (``phone [1, T, 768]``, ``f0``, ``spec``...)."""
    net_g.eval()
    dev = next(net_g.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    acc: Dict[str, List[float]] = {k: [] for k in ("post_mel_l1", "prior_mel_l1", "kl", "std_resid", "prior_sfm_3_10k")}
    for b in batches:
        phone, f0, spec, wav = (b[k].to(dev) for k in ("phone", "f0", "spec", "wav"))
        T = phone.shape[1]
        lens = torch.tensor([T], device=dev)
        sid = torch.tensor([int(b["sid"])], device=dev)
        pitch = f0_to_coarse(f0)
        g = net_g.emb_g(sid).unsqueeze(-1)
        m_p, logs_p, x_mask = net_g.enc_p(phone, pitch, lens)
        z, m_q, logs_q, y_mask = net_g.enc_q(spec, lens, g=g)
        z_pq = net_g.flow(z, y_mask, g=g)
        acc["kl"].append(float(ap.kl_loss(z_pq, logs_q, m_p, logs_p, y_mask)))
        acc["std_resid"].append(float(((z_pq - m_p).abs() / torch.exp(logs_p)).mean()))
        noise = torch.randn(m_p.shape, generator=gen).to(dev)
        z_p = (m_p + torch.exp(logs_p) * noise * z_scale) * x_mask
        z_prior = net_g.flow(z_p, x_mask, g=g, reverse=True)
        y_ref = ap.mel(wav, 2048, 128, SR48, HOP48, 2048, 0.0, None, center=False)
        for name, zz in (("post_mel_l1", z), ("prior_mel_l1", z_prior)):
            y = net_g.dec(zz * x_mask, f0, g=g)[:, 0]
            m = ap.mel(y, 2048, 128, SR48, HOP48, 2048, 0.0, None, center=False)
            n = min(m.shape[-1], y_ref.shape[-1])
            acc[name].append(float(F.l1_loss(m[..., :n], y_ref[..., :n])))
            if name == "prior_mel_l1":
                acc["prior_sfm_3_10k"].append(sfm_3_10k(y[0], f0[0] > 0))  # 10 ms frames on both sides
    net_g.train()
    return {f"val_seen_{k}": float(np.nanmean(v)) if v else float("nan") for k, v in acc.items()}


def f0_to_coarse(f0: torch.Tensor) -> torch.Tensor:
    f0_mel = 1127.0 * torch.log1p(f0 / 700.0)
    lo, hi = 1127.0 * math.log1p(50.0 / 700.0), 1127.0 * math.log1p(1100.0 / 700.0)
    f0_mel = torch.where(f0_mel > 0, (f0_mel - lo) * 254.0 / (hi - lo) + 1.0, f0_mel)
    return f0_mel.clamp(1.0, 255.0).round().long()


# --------------------------------------------------------------------------------------------- checkpoints


def unwrap(m):
    return m.module if hasattr(m, "module") else m


def inference_payload(net_g_ema, *, fp16: bool, global_step: int, speakers: Mapping, extra: Optional[Mapping] = None):
    """Exporter-compatible snapshot (``model`` key, unwrapped, no ``module.`` prefix)."""
    sd = {k: (v.detach().half() if fp16 and v.is_floating_point() else v.detach()).cpu()
          for k, v in unwrap(net_g_ema).state_dict().items()}
    return {"arch": "mvc_v6_vits48", "sr": SR48, "hop": HOP48, "global_step": int(global_step),
            "precision": "fp16" if fp16 else "fp32", "speakers": dict(speakers), "model": sd, **(extra or {})}


def rng_state(aug_gen: torch.Generator, np_rng: np.random.Generator) -> Dict:
    st = {"torch": torch.get_rng_state(), "numpy": np_rng.bit_generator.state, "aug": aug_gen.get_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state()
    return st


def restore_rng(st: Mapping, aug_gen: torch.Generator, np_rng: np.random.Generator) -> None:
    torch.set_rng_state(st["torch"])
    np_rng.bit_generator.state = st["numpy"]
    aug_gen.set_state(st["aug"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state(st["cuda"])
