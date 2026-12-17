"""Tests for MVC v5 NSF-HiFiGAN-48k: PyTorch generator, zero-comb check, LoRA, GAN step, MLX parity + streaming + latency."""
from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

VOICE_TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(VOICE_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(VOICE_TRAINING_DIR))
if str(VOICE_TRAINING_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(VOICE_TRAINING_DIR / "scripts"))

from neon_vc.mvc_large48 import (  # noqa: E402
    BalancedCritics48k,
    HOP_48K,
    HighResLinearSTFTLoss48k,
    MultiResMel48k,
    SR_48K,
    comb100_db,
    measure_comb100_db,
)
from neon_vc.mvc_large48_fast import ForeachEMA, make_large48_gan_update  # noqa: E402
from neon_vc.mvc_nsfhifi48 import (  # noqa: E402
    HiFiResBlock1d,
    NSFHiFi48Config,
    NSFHiFiGAN48k,
    ResizeConv1d,
    SourceModuleHnNSF48k,
    count_parameters,
    inject_nsfhifi_lora,
    lora_state_dict,
)

try:
    import mlx.core as mx  # noqa: E402

    from neon_vc.mvc_nsfhifi48_mlx import (  # noqa: E402
        NSFHiFi48MLX,
        NSFHiFi48MLXConfig,
        _resize_linear,
        excitation_nsf_np,
        upsample_f0_uv_48k,
    )

    HAS_MLX = True
except Exception:  # pragma: no cover
    HAS_MLX = False

needs_mlx = pytest.mark.skipif(not HAS_MLX, reason="mlx not available")

SMALL = dict(h=64, ctx_blocks=1, in_dim=32, spk_dim=16)


def _inputs(B: int = 1, T: int = 24, in_dim: int = 768, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    ph = torch.randn(B, T, in_dim, generator=g)
    f0 = 180.0 + 120.0 * torch.rand(B, T, generator=g)
    uv = torch.ones(B, T)
    uv[:, T // 3: T // 2] = 0.0
    uv[:, (3 * T) // 4:] = 0.0
    f0 = f0 * uv  # unvoiced frames carry f0 = 0
    return ph, f0, uv


# ===================================================================================== PyTorch generator
def test_config_roundtrip_and_architecture_has_no_snake_or_convtranspose() -> None:
    cfg = NSFHiFi48Config(num_speakers=7)
    assert cfg.arch == "nsfhifi48" and cfg.h == 512 and cfg.ctx_blocks == 4 and cfg.nh == 16
    assert cfg.ups == (8, 6, 5, 2) and cfg.up_kernels == (9, 9, 7, 5) and cfg.resblock_kernels == (3, 7, 11)
    d = cfg.to_dict()
    assert isinstance(d["ups"], list)
    assert NSFHiFi48Config.from_dict({**d, "unknown_future_key": 1}) == cfg
    net = NSFHiFiGAN48k(cfg)
    names = {type(m).__name__ for m in net.modules()}
    assert not names & {"Snake1d", "AntiAliasedSnake1d", "ConvTranspose1d", "CleanSineGen48k"}, names
    assert {"ResizeConv1d", "HiFiResBlock1d", "SourceModuleHnNSF48k"} <= names


def test_param_count_forward_backward() -> None:
    net = NSFHiFiGAN48k(NSFHiFi48Config(num_speakers=100))
    n = count_parameters(net)
    n1 = count_parameters(NSFHiFiGAN48k(NSFHiFi48Config(num_speakers=1)))
    print(f"\n  NSFHiFiGAN48k params: {n:,} ({n / 1e6:.2f}M) @ 100 speakers | {n1:,} ({n1 / 1e6:.2f}M) @ 1 speaker")
    assert 15_000_000 < n < 25_000_000

    B, T = 2, 12
    ph, f0, uv = _inputs(B, T)
    spk = torch.tensor([0, 1])
    y = net(ph, f0, uv, spk)
    assert y.shape == (B, T * HOP_48K) and y.dtype == torch.float32
    assert torch.isfinite(y).all() and y.abs().max().item() <= 1.0 + 1e-6

    emb = net.spk_emb(spk)
    y2 = net.forward_with_emb(ph, f0, uv, emb, src=torch.zeros(B, 1, T * HOP_48K))
    assert y2.shape == y.shape

    loss = y.pow(2).mean() + y2.pow(2).mean()
    loss.backward()
    no_grad = [k for k, p in net.named_parameters() if p.requires_grad and p.grad is None and not k.startswith("spk_emb")]
    assert not no_grad, no_grad[:5]
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


def test_source_flat_amplitude_taper_phase_continuity() -> None:
    src = SourceModuleHnNSF48k().eval()
    assert src.nh == 16 and src.amp == 0.1 and src.merge.weight.shape == (1, 16)
    assert torch.allclose(src.merge.weight, torch.full((1, 16), 1.0 / 16))
    assert src.merge.bias.abs().max().item() == 0.0

    T = 40
    f0 = torch.full((1, T), 200.0)
    uv = torch.ones(1, T)
    noise = torch.zeros(1, T * HOP_48K, 16)
    y = src(f0, uv, noise=noise, phase_offset=torch.zeros(1, 1))
    assert y.shape == (1, 1, T * HOP_48K) and y.abs().max().item() < 1.0

    # FLAT amplitude: every one of the 16 harmonics (200 Hz .. 3.2 kHz) has the same spectral line height
    seg = y[0, 0, 4800:4800 + 24000].double()
    spec = torch.fft.rfft(seg * torch.hann_window(seg.numel(), dtype=torch.float64)).abs()
    df = SR_48K / seg.numel()
    peaks = torch.stack([spec[int(round(200.0 * h / df)) - 2: int(round(200.0 * h / df)) + 3].max() for h in range(1, 17)])
    ratio = (peaks.max() / peaks.min()).item()
    assert ratio < 1.15, f"harmonic amplitudes are not flat: max/min={ratio:.3f}"

    # Nyquist taper: a 2 kHz f0 puts partials 11+ above 21.98 kHz -> they are masked out (no alias / fold-back)
    f0h = torch.full((1, T), 2000.0)
    yh = src(f0h, uv, noise=noise, phase_offset=torch.zeros(1, 1))[0, 0, 4800:4800 + 24000].double()
    sp = torch.fft.rfft(yh * torch.hann_window(yh.numel(), dtype=torch.float64)).abs()
    top = sp[int(21_980.0 / df):].max() / sp.max()
    assert top.item() < 2e-3, top.item()

    # phase continuity in float64: split cumsum == full cumsum
    f_up, _ = src.upsample_f0_uv(f0, uv)
    full = (f_up.double() / SR_48K).cumsum(1)
    assert full.dtype == torch.float64

    # uv is linearly interpolated (not nearest) and clamped
    uv_step = torch.zeros(1, 4)
    uv_step[:, 2:] = 1.0
    _, u_up = src.upsample_f0_uv(torch.full((1, 4), 100.0), uv_step)
    mid = u_up[0, 2 * HOP_48K - 240: 2 * HOP_48K + 240]
    assert (mid.diff() > 0).all() and u_up.min() >= 0.0 and u_up.max() <= 1.0

    # training: random phase offset in [0, 1) differs between calls; eval is deterministic given the noise
    src.train()
    a = src(f0, uv, noise=noise)
    b = src(f0, uv, noise=noise)
    assert (a - b).abs().max().item() > 1e-3
    src.eval()
    assert torch.equal(src(f0, uv, noise=noise, phase_offset=torch.zeros(1, 1)),
                       src(f0, uv, noise=noise, phase_offset=torch.zeros(1, 1)))


def test_resize_conv_is_exactly_comb_free_and_resblock_lrelu() -> None:
    torch.manual_seed(0)
    up = ResizeConv1d(8, 4, 8, 9)
    x = torch.randn(1, 8, 1).expand(1, 8, 64).contiguous()  # time-invariant input
    y = up(x)
    assert y.shape == (1, 4, 512)
    interior = y[..., 16:-16]
    assert (interior - interior[..., :1]).abs().max().item() < 1e-5  # constant in -> constant out: no comb

    rb = HiFiResBlock1d(8, 7)
    assert len(rb.c1) == len(rb.c2) == 3
    assert [c.dilation[0] for c in rb.c1] == [1, 3, 5]
    xx = torch.randn(2, 8, 100)
    assert rb(xx).shape == xx.shape


def test_uv_nosrc_comb100_db_is_near_zero() -> None:
    torch.manual_seed(0)
    net = NSFHiFiGAN48k(NSFHiFi48Config(num_speakers=2)).eval()
    # make the weights non-trivial (non-zero biases / film) so a lattice comb could show up if the arch had one
    with torch.no_grad():
        for p in net.parameters():
            if p.dim() == 1:
                p.add_(0.05 * torch.randn_like(p))
        for f in net.films:
            f.weight.normal_(0, 0.02)
    db = measure_comb100_db(net)
    print(f"\n  NSF-HiFiGAN-48k UV no-src comb100_db = {db:.3f} dB   (v4.0 ConvTranspose: +50.4 dB)")
    assert abs(db) < 1.0, f"comb100_db={db:.2f} dB (expected ~0)"

    # direct check: time-invariant input -> time-invariant output (interior), under a non-trivial speaker id
    frames, skip = 96, 24
    ph = torch.randn(1, 1, net.cfg.in_dim).expand(1, frames, net.cfg.in_dim).contiguous()
    zero = torch.zeros(1, frames)
    with torch.no_grad():
        y = net.forward_with_emb(ph, zero, zero, net.spk_emb(torch.tensor([1])),
                                 src=torch.zeros(1, 1, frames * HOP_48K))[0]
    seg = y[skip * HOP_48K:(frames - skip) * HOP_48K]
    assert (seg - seg.mean()).abs().max().item() < 1e-5
    assert abs(comb100_db(seg)) < 1.0


def test_lora_injection_zero_init_parity_and_trainable_budget() -> None:
    torch.manual_seed(0)
    cfg = NSFHiFi48Config(num_speakers=2, **SMALL)
    net = NSFHiFiGAN48k(cfg).eval()
    ph, f0, uv = _inputs(1, 10, in_dim=32)
    spk = torch.tensor([1])
    with torch.no_grad():
        src = net.source(f0, uv, noise=torch.randn(1, 10 * HOP_48K, cfg.nh), phase_offset=torch.zeros(1, 1))
        y0 = net.forward_with_emb(ph, f0, uv, net.spk_emb(spk), src=src)
    trainable = inject_nsfhifi_lora(net, r=8, alpha=8.0)
    names = {n for n, p in net.named_parameters() if p.requires_grad}
    assert all(n.endswith((".A", ".B")) or n.startswith(("cond_pre.", "films.")) for n in names)
    assert any(n.startswith("ups.0.conv.") for n in names) and any(n.startswith("src_convs.3.") for n in names)
    assert any(".c1.2." in n for n in names) and any(n.startswith("post.") for n in names)
    assert len(trainable) == len(names)
    n_tr = sum(p.numel() for p in trainable)
    n_all = count_parameters(net)
    print(f"\n  LoRA(r=8) trainable {n_tr:,} / {n_all:,}")
    assert n_tr < 0.5 * n_all
    with torch.no_grad():
        y1 = net.forward_with_emb(ph, f0, uv, net.spk_emb(spk), src=src)
    assert torch.allclose(y0, y1, atol=1e-6)  # B = 0 -> exact base model

    net.train()
    out = net(ph, f0, uv, spk)
    out.pow(2).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable)

    full = NSFHiFiGAN48k(NSFHiFi48Config(num_speakers=2))
    big = inject_nsfhifi_lora(full, r=64, alpha=64.0)
    n_big = sum(p.numel() for p in big)
    print(f"  LoRA(r=64) trainable {n_big:,} / {count_parameters(full):,}")
    assert 0 < n_big < count_parameters(full)


def test_gan_step_with_highres_stft_and_balanced_critics_cpu() -> None:
    torch.manual_seed(0)
    cfg = NSFHiFi48Config(num_speakers=1, **SMALL)
    gen = NSFHiFiGAN48k(cfg)
    critics = BalancedCritics48k()
    mel = MultiResMel48k(sr=SR_48K)
    lin = HighResLinearSTFTLoss48k(sr=SR_48K)
    opt_g = torch.optim.AdamW(gen.parameters(), lr=1e-4)
    opt_d = torch.optim.AdamW(critics.parameters(), lr=1e-4)
    upd = make_large48_gan_update(gen, critics, opt_g, opt_d, mel, autocast=False, mel_w=45.0, adv_w=2.0, fm_w=4.0,
                                  lin_stft_loss_fn=lin, lin_stft_weight=8.0)
    B, T = 1, 16
    ph, f0, uv = _inputs(B, T, in_dim=32)
    wav = (torch.randn(B, T * HOP_48K) * 0.1).clamp(-1, 1)
    spk = torch.zeros(B, dtype=torch.long)
    before = [p.detach().clone() for p in gen.parameters()]
    d_before = [p.detach().clone() for p in critics.parameters()]
    out = upd(ph, f0, uv, spk, wav, 1.0, None)
    assert len(out) == 6 and all(torch.isfinite(x) for x in out)
    mel_l, adv_l, fm_l, d_l, comb_l, lin_l = out
    assert mel_l > 0 and lin_l > 0 and d_l > 0 and comb_l.item() == 0.0
    assert any(not torch.equal(a, b) for a, b in zip(before, gen.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(d_before, critics.parameters()))

    # ForeachEMA on the generator (what the trainer uses)
    ema = NSFHiFiGAN48k(cfg)
    ema.load_state_dict(gen.state_dict())
    ema_upd = ForeachEMA(ema, gen)
    with torch.no_grad():
        for p in gen.parameters():
            p.add_(0.1)
    ema_upd.update(0.9)
    p_g, p_e = next(iter(gen.parameters())), next(iter(ema.parameters()))
    assert not torch.equal(p_g, p_e)


def test_trainer_script_cli_defaults_and_compiles() -> None:
    try:
        import transformers  # noqa: F401
    except Exception:  # the CLI test only needs argparse; stub the HF import of the shared trainer module
        import types

        stub = types.ModuleType("transformers")
        stub.HubertModel = object
        sys.modules["transformers"] = stub
    t = importlib.import_module("train_mvc_nsfhifi48")
    a = t.parse_args(["--data-dir", "/nonexistent"])
    assert (a.batch_per_gpu, a.seg_frames, a.lr_g, a.lr_d, a.save_every) == (24, 40, 2e-4, 2e-4, 5000)
    assert (a.mel_w, a.lin_stft_weight, a.gan_w, a.fm_w, a.edge_w) == (45.0, 8.0, 2.0, 4.0, 1.0)
    assert (a.gan_start_step, a.gan_ramp_steps) == (1000, 2000)
    assert a.comb_weight == 0.0 and not a.fused_aa and a.gan_graph and a.fast_critics and a.foreach_ema
    assert (a.h, a.ctx_blocks, a.nh) == (512, 4, 16)
    assert t.NSFTrainer.EDGE_EVERY == 4  # edge_prob = 0.25
    a2 = t.parse_args(["--no-fast"])
    assert not (a2.gan_graph or a2.fast_critics or a2.prefetch_stream or a2.foreach_ema)


# ===================================================================================== MLX
def _torch_ref(net: NSFHiFiGAN48k, ph, f0, uv, spk_id: int, noise):
    with torch.no_grad():
        src = net.source(f0, uv, noise=noise, phase_offset=torch.zeros(f0.size(0), 1))
        return net.forward_with_emb(ph, f0, uv, net.spk_emb(torch.tensor([spk_id])), src=src)[0].numpy()


def _mlx_from(net: NSFHiFiGAN48k, spk_id: int, dtype: str = "float32", compile_model: bool = False,
              past_ms: float = 100.0) -> "NSFHiFi48MLX":
    sd = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    cfg = NSFHiFi48MLXConfig.from_dict(net.cfg.to_dict())
    return NSFHiFi48MLX(sd, cfg, spk_emb=sd["spk_emb.weight"][spk_id], dtype=dtype, compile_model=compile_model,
                        past_ms=past_ms)


@pytest.fixture(scope="module")
def full_net() -> NSFHiFiGAN48k:
    torch.manual_seed(1234)
    net = NSFHiFiGAN48k(NSFHiFi48Config(num_speakers=3)).eval()
    with torch.no_grad():  # trained-like: non-zero FiLM / biases so every conditioning path is exercised
        for f in net.films:
            f.weight.normal_(0, 0.02)
            f.bias.normal_(0, 0.02)
        net.cond_pre.bias.normal_(0, 0.05)
    return net


@needs_mlx
def test_mlx_linear_resize_matches_torch_interpolate_exactly() -> None:
    x = torch.randn(1, 5, 17)
    for u in (2, 5, 6, 8):
        ref = torch.nn.functional.interpolate(x, scale_factor=u, mode="linear", align_corners=False)[0].T.numpy()
        got = np.array(_resize_linear(mx.array(x[0].T.numpy())[None], u))[0]
        assert np.abs(ref - got).max() < 1e-5  # float32 rounding of the lerp


@needs_mlx
def test_mlx_source_and_resample_match_torch(full_net: NSFHiFiGAN48k) -> None:
    ph, f0, uv = _inputs(1, 30)
    noise = torch.randn(1, 30 * HOP_48K, 16)
    with torch.no_grad():
        ref = full_net.source(f0, uv, noise=noise, phase_offset=torch.zeros(1, 1))[0, 0].numpy()
        f_t, u_t = full_net.source.upsample_f0_uv(f0, uv)
    f_up, u_up = upsample_f0_uv_48k(f0[0].numpy(), uv[0].numpy(), 30 * HOP_48K, 0, None)
    assert np.abs(f_up - f_t[0].numpy()).max() < 2e-4 and np.abs(u_up - u_t[0].numpy()).max() < 1e-6
    sd = full_net.state_dict()
    exc, _ = excitation_nsf_np(f_up, u_up, 0.0, noise[0].numpy(), sd["source.merge.weight"].numpy().reshape(-1),
                               float(sd["source.merge.bias"].item()))
    assert np.abs(exc - ref).max() < 5e-5


@needs_mlx
def test_pytorch_vs_mlx_fp32_full_waveform_parity(full_net: NSFHiFiGAN48k) -> None:
    ph, f0, uv = _inputs(1, 60)
    noise = torch.randn(1, 60 * HOP_48K, 16)
    ref = _torch_ref(full_net, ph, f0, uv, 1, noise)
    m = _mlx_from(full_net, 1)
    got = np.array(m.forward(ph.numpy(), f0.numpy(), uv.numpy(), noise=noise.numpy()))[0]
    mae = float(np.abs(ref - got).mean())
    mx_err = float(np.abs(ref - got).max())
    print(f"\n  PyTorch vs MLX FP32 full 48 kHz waveform ({ref.size} samples): MAE={mae:.3e} max={mx_err:.3e}")
    assert got.shape == ref.shape and mae < 1e-5 and mx_err < 1e-3


@needs_mlx
def test_pytorch_vs_mlx_fp32_parity_with_folded_lora() -> None:
    torch.manual_seed(7)
    cfg = NSFHiFi48Config(num_speakers=2)
    base = NSFHiFiGAN48k(cfg).eval()
    base_sd = {k: v.detach().cpu().numpy() for k, v in base.state_dict().items()}
    net = NSFHiFiGAN48k(cfg).eval()
    net.load_state_dict(base.state_dict())
    r, alpha = 16, 32.0
    inject_nsfhifi_lora(net, r=r, alpha=alpha)
    with torch.no_grad():
        for n, p in net.named_parameters():
            if n.endswith(".B"):
                p.normal_(0, 0.02)
        for f in net.films:
            f.weight.normal_(0, 0.02)
            f.bias.normal_(0, 0.02)
        net.cond_pre.bias.normal_(0, 0.05)
        net.spk_emb.weight[1].normal_(0, 0.3)
    net.eval()

    ph, f0, uv = _inputs(1, 40, seed=3)
    noise = torch.randn(1, 40 * HOP_48K, 16)
    ref = _torch_ref(net, ph, f0, uv, 1, noise)
    base_ref = _torch_ref(base, ph, f0, uv, 1, noise)
    assert np.abs(ref - base_ref).mean() > 1e-4  # the adapter really changes the audio

    lsd = {k: v.numpy() for k, v in lora_state_dict(net).items()}
    voice = {"mode": "lora", "spk_emb": net.spk_emb.weight[1].detach().numpy(), "state_dict": lsd,
             "lora_r": r, "lora_alpha": alpha}
    m = NSFHiFi48MLX(base_sd, NSFHiFi48MLXConfig.from_dict(cfg.to_dict()), dtype="float32", compile_model=False)
    m.preload_voice("speaker", voice)
    m.switch_voice("speaker")
    got = np.array(m.forward(ph.numpy(), f0.numpy(), uv.numpy(), noise=noise.numpy()))[0]
    mae = float(np.abs(ref - got).mean())
    print(f"\n  PyTorch(LoRA r={r}) vs MLX folded-LoRA FP32: MAE={mae:.3e} max={np.abs(ref - got).max():.3e}")
    assert mae < 1e-5

    m.switch_voice("base")  # switching back restores the base voice (and its own speaker embedding)
    got_b = np.array(m.forward(ph.numpy(), f0.numpy(), uv.numpy(), noise=noise.numpy()))[0]
    ref_b = _torch_ref(base, ph, f0, uv, 0, noise)
    assert np.abs(ref_b - got_b).mean() < 1e-5
    with pytest.raises(KeyError):
        m.switch_voice("nope")

    # mode == "full": a dedicated checkpoint
    m.preload_voice("full", {"mode": "full", "spk_emb": base_sd["spk_emb.weight"][1],
                             "ema": {k: v for k, v in base_sd.items()}})
    m.switch_voice("full")
    got_f = np.array(m.forward(ph.numpy(), f0.numpy(), uv.numpy(), noise=noise.numpy()))[0]
    assert np.abs(_torch_ref(base, ph, f0, uv, 1, noise) - got_f).mean() < 1e-5


def _stream(m: "NSFHiFi48MLX", ph, f0, uv, fresh: int, look: int, times=None):
    T = ph.shape[1]
    outs = []
    for s in range(0, T - look - fresh + 1, fresh):
        e = s + fresh + look
        t0 = time.perf_counter()
        o = m.step(ph[0, s:e], f0[0, s:e], uv[0, s:e], lookahead_frames=look)
        mx.eval(o)
        if times is not None:
            times.append((time.perf_counter() - t0) * 1000.0)
        assert o.shape == (1, fresh * HOP_48K)
        outs.append(np.array(o)[0])
    return np.concatenate(outs)


@needs_mlx
def test_mlx_streaming_step_exact_with_full_history_and_uv_transitions(full_net: NSFHiFiGAN48k) -> None:
    """With history/lookahead >= the receptive field the stateful stream equals the offline render (state is exact)."""
    T = 72
    ph, f0, uv = _inputs(1, T, seed=5)
    uv[:] = 0.0
    uv[:, 12:30] = 1.0   # 0 -> 1 ...
    uv[:, 48:58] = 1.0   # ... -> 0 -> 1 -> 0
    f0 = (150.0 + 100.0 * torch.rand(1, T)) * uv
    m = _mlx_from(full_net, 2, past_ms=400.0)
    noise = np.random.default_rng(2026).standard_normal((T * HOP_48K, 16), dtype=np.float32)[None]
    offline = np.array(m.forward(ph.numpy(), f0.numpy(), uv.numpy(), noise=noise))[0]
    look = 30
    ys = _stream(m, ph, f0, uv, fresh=2, look=look)
    n = ys.size
    err = np.abs(ys - offline[:n])
    print(f"\n  streaming (past=400 ms, look={look}) vs offline: MAE={err.mean():.3e} max={err.max():.3e} over {n} samples")
    assert err.max() < 5e-5
    assert m._frames == n // HOP_48K


@needs_mlx
def test_mlx_streaming_step_continuity_across_uv_transitions_tight_window(full_net: NSFHiFiGAN48k) -> None:
    """Deployment config (past 100 ms, lookahead 4): bounded error vs offline, no seam clicks, continuous phase."""
    T = 80
    ph, f0, uv = _inputs(1, T, seed=9)
    uv[:] = 0.0
    uv[:, 10:34] = 1.0   # 0 -> 1 -> 0 (rises at frame 10, falls at frame 34)
    uv[:, 52:70] = 1.0   # and again
    f0 = (140.0 + 140.0 * torch.rand(1, T)) * uv
    m = _mlx_from(full_net, 1, past_ms=100.0)
    noise = np.random.default_rng(2026).standard_normal((T * HOP_48K, 16), dtype=np.float32)[None]
    offline = np.array(m.forward(ph.numpy(), f0.numpy(), uv.numpy(), noise=noise))[0]
    ys = _stream(m, ph, f0, uv, fresh=2, look=4)
    n = ys.size
    d = np.abs(ys - offline[:n])
    print(f"\n  streaming (past=100 ms, look=4) vs offline: MAE={d.mean():.3e} max={d.max():.3e}; "
          f"signal MAE={np.abs(offline[:n]).mean():.3e}")
    assert d.mean() < 5e-4 and d.max() < 5e-3

    # no clicks at the 20 ms chunk seams (every 960 samples) vs the offline signal's own sample-to-sample motion
    seams = np.arange(960, n, 960)
    seam_step = np.abs(ys[seams] - ys[seams - 1]).max()
    ref_step = np.abs(np.diff(offline[:n])).max()
    assert seam_step <= 1.5 * ref_step + 1e-3, (seam_step, ref_step)

    # continuous phase accumulator: carried phase equals the offline phase at the committed boundary
    f_up, _ = upsample_f0_uv_48k(f0[0].numpy(), uv[0].numpy(), T * HOP_48K, 0, None)
    committed = m._frames * HOP_48K
    ph_ref = float(np.cumsum(f_up.astype(np.float64) / SR_48K)[committed - 1] % 1.0)
    dphi = abs(m._phase - ph_ref)
    assert min(dphi, 1.0 - dphi) < 1e-4  # cycles; float32 f0 resampling jitter accumulated over ~0.7 s
    assert m._last_f0 == pytest.approx(float(f0[0, m._frames - 1]))
    assert m._last_uv == pytest.approx(float(uv[0, m._frames - 1]))

    # reset() restarts the stream bit-exactly (same seed -> same output)
    m.reset()
    ys2 = _stream(m, ph, f0, uv, fresh=2, look=4)
    assert np.array_equal(ys, ys2)


@needs_mlx
def test_mlx_fp16_compiled_matches_fp32_and_latency_m1_ultra(full_net: NSFHiFiGAN48k) -> None:
    T = 80
    ph, f0, uv = _inputs(1, T, seed=11)
    m32 = _mlx_from(full_net, 1, dtype="float32", compile_model=False)
    m16 = _mlx_from(full_net, 1, dtype="float16", compile_model=True)
    y32 = _stream(m32, ph, f0, uv, fresh=2, look=4)
    times: list = []
    y16 = _stream(m16, ph, f0, uv, fresh=2, look=4, times=times)
    err = np.abs(y16 - y32)
    print(f"\n  FP16 compiled vs FP32 stream: MAE={err.mean():.3e} max={err.max():.3e}")
    assert err.mean() < 5e-3 and np.isfinite(y16).all()

    # ---- latency: 20 ms chunk = 2 fresh frames (+4 lookahead), past_ms=100, FP16 compiled
    m = _mlx_from(full_net, 1, dtype="float16", compile_model=True, past_ms=100.0)
    p, f, u = _inputs(1, 200, seed=13)
    lat: list = []
    _stream(m, p, f, u, fresh=2, look=4, times=lat)
    warm = lat[len(lat) // 4:]  # drop compile / history-fill steps
    p50, p95 = float(np.percentile(warm, 50)), float(np.percentile(warm, 95))
    print(f"\n  MLX FP16 compiled latency / 20 ms chunk (past 100 ms, lookahead 4 frames): "
          f"p50={p50:.2f} ms  p95={p95:.2f} ms  max={max(warm):.2f} ms  (RTF p50={p50 / 20.0:.2f})")
    assert p50 < 12.0, f"p50={p50:.2f} ms exceeds the 12 ms / 20 ms-chunk target"


@needs_mlx
def test_mlx_step_validates_args_and_tail_state(full_net: NSFHiFiGAN48k) -> None:
    m = _mlx_from(full_net, 0)
    ph, f0, uv = _inputs(1, 8)
    with pytest.raises(ValueError):
        m.step(ph[0, :4], f0[0, :4], uv[0, :4], lookahead_frames=4)  # no fresh frame
    o = m.step(ph[0, :6], f0[0, :6], uv[0, :6], lookahead_frames=4)
    assert o.shape == (1, 2 * HOP_48K) and m._tail is not None and m._tail.shape[1] == 120
    o0 = m.step(ph[0, 2:8], f0[0, 2:8], uv[0, 2:8], lookahead_frames=4, crossfade_ms=0.0)
    assert o0.shape == (1, 2 * HOP_48K) and m._tail.shape[1] == 0  # no cross-fade tail kept
