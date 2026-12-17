"""MVC v6 (48 kHz VITS Flow + 512ch NSF-HiFiGAN) Apple Silicon MLX runtime: weights, parity, FP16, streaming, latency.

Run:
    /opt/homebrew/bin/uv run --no-project --with mlx --with torch --with numpy --with pytest \
        pytest tools/voice-training/tests/test_mvc_v6_vits48_mlx.py -v -s

The PyTorch reference is Applio's exact module source (``applio_vits48_ref.py``), loaded standalone (the few
``rvc.lib`` helpers it imports are inlined below) and assembled as ``Synthesizer``'s inference sub-modules.
"""
from __future__ import annotations

import math
import os
import re
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
mx = pytest.importorskip("mlx.core")

VOICE_TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = VOICE_TRAINING_DIR.parents[1]
if str(VOICE_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(VOICE_TRAINING_DIR))

from neon_vc import mvc_v6_vits48_mlx as V  # noqa: E402
from neon_vc.mvc_v6_vits48_mlx import HOP_48K, SR_48K, MVCV6Vits48MLX  # noqa: E402

WEIGHTS = REPO_ROOT / ".build" / "mvc-stage2-weights"
CK_HYBRID = WEIGHTS / "mvc_v6_hybrid_voice_48k_infer_fp16.pt"
CK_PUREON = WEIGHTS / "mvc_v6_pureon_voice_48k_infer_fp16.pt"
REF_PATH = Path(os.environ.get("MVC_V6_APPLIO_REF", ""))

needs_ckpt = pytest.mark.skipif(not (CK_HYBRID.exists() and CK_PUREON.exists()), reason="MVC v6 checkpoints missing")
needs_ref = pytest.mark.skipif(not (str(REF_PATH) and REF_PATH.is_file()), reason="Applio reference source missing")

# ------------------------------------------------------------------------------------------- reference (PyTorch)
_REF_PRELUDE = '''
import math, torch, numpy as np
from typing import Optional, Tuple
from itertools import chain
def sequence_mask(length, max_length=None):
    if max_length is None:
        max_length = length.max()
    x = torch.arange(max_length, dtype=length.dtype, device=length.device)
    return x.unsqueeze(0) < length.unsqueeze(1)
def convert_pad_shape(pad_shape):
    l = pad_shape[::-1]
    return [item for sublist in l for item in sublist]
def fused_add_tanh_sigmoid_multiply(a, b, n):
    n = n[0]
    s = a + b
    return torch.tanh(s[:, :n, :]) * torch.sigmoid(s[:, n:, :])
def get_padding(k, d=1):
    return int((k * d - d) / 2)
def init_weights(m, mean=0.0, std=0.01):
    if m.__class__.__name__.find("Conv") != -1:
        m.weight.data.normal_(mean, std)
class LayerNorm(torch.nn.Module):
    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = torch.nn.Parameter(torch.ones(channels))
        self.beta = torch.nn.Parameter(torch.zeros(channels))
    def forward(self, x):
        x = x.transpose(1, -1)
        x = torch.nn.functional.layer_norm(x, (x.size(-1),), self.gamma, self.beta, self.eps)
        return x.transpose(1, -1)
'''


def _load_ref_module():
    src = REF_PATH.read_text()
    src = "\n".join(line for line in src.splitlines() if not re.match(r"\s*from rvc\.", line))
    mod = types.ModuleType("applio_vits48_ref")
    exec(compile(_REF_PRELUDE + src, str(REF_PATH), "exec"), mod.__dict__)  # noqa: S102 - trusted local reference
    return mod


class _RefVits48(torch.nn.Module):
    """``Synthesizer`` inference sub-modules for the f0G48k topology (``enc_q`` omitted, as in the checkpoint)."""

    def __init__(self, R):
        super().__init__()
        self.enc_p = R.TextEncoder(192, 192, 768, 2, 6, 3, 0.0, 768, f0=True)
        self.flow = R.ResidualCouplingBlock(192, 192, 5, 1, 3, gin_channels=256)
        self.dec = R.HiFiGANNSFGenerator(192, [3, 7, 11], [[1, 3, 5]] * 3, [12, 10, 2, 2], 512, [24, 20, 4, 4],
                                         256, SR_48K)
        self.emb_g = torch.nn.Embedding(109, 256)

    @torch.no_grad()
    def infer(self, ph, pitch, f0_rvc, noise, har_noise, sid: int = 0):
        """``Synthesizer.infer`` with ``randn_like`` replaced by the supplied ``noise`` / ``har_noise`` draws."""
        T = ph.shape[1]
        g = self.emb_g(torch.tensor([sid])).unsqueeze(-1)
        m_p, logs_p, x_mask = self.enc_p(ph, pitch, torch.tensor([T]))
        z_p = (m_p + torch.exp(logs_p) * noise * 0.66666) * x_mask
        z = self.flow(z_p, x_mask, g=g, reverse=True)
        orig = torch.randn_like
        torch.randn_like = lambda x, *a, **k: har_noise.view(1, -1, 1).to(x.dtype)
        try:
            o = self.dec(z * x_mask, f0_rvc, g=g)
        finally:
            torch.randn_like = orig
        return {"m_p": m_p, "logs_p": logs_p, "z_p": z_p, "z": z, "o": o}


@pytest.fixture(scope="module")
def hybrid_sd():
    return MVCV6Vits48MLX.load_state(CK_HYBRID)


@pytest.fixture(scope="module")
def ref_net(hybrid_sd):
    net = _RefVits48(_load_ref_module())
    net.load_state_dict({k: v.float() for k, v in hybrid_sd.items()}, strict=True)
    return net.eval()


def _features(T: int, seed: int = 0, uv_gap=(50, 62)):
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((T // 10 + 2, 768)).astype(np.float32)
    ph = (np.repeat(base, 10, axis=0)[:T] + 0.3 * rng.standard_normal((T, 768))).astype(np.float32)
    f0 = (220.0 + 60.0 * np.sin(np.arange(T) / 15.0)).astype(np.float32)
    uv = np.ones(T, np.float32)
    if uv_gap:
        uv[uv_gap[0]:uv_gap[1]] = 0.0
        f0[uv_gap[0]:uv_gap[1]] = 0.0
    return ph, f0, uv


def _mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a, np.float32).reshape(np.shape(b)) - np.asarray(b, np.float32))))


# ------------------------------------------------------------------------------------------- 1. weight accounting
@needs_ckpt
@pytest.mark.parametrize("ck", [CK_HYBRID, CK_PUREON], ids=["hybrid", "pureon"])
def test_weight_accounting_consumes_all_457(ck) -> None:
    sd = MVCV6Vits48MLX.load_state(ck)
    assert len(sd) == 457
    _, src, info = V.extract_params(sd)
    assert info == {"consumed": 457, "ignored": 0, "total": 457}
    assert all(math.isfinite(v) for v in src)


@needs_ckpt
def test_weight_accounting_rejects_bad_keys_and_folds_legacy_forms(hybrid_sd) -> None:
    sd = dict(hybrid_sd)
    with pytest.raises(ValueError, match="unapplied"):
        V.extract_params({**sd, "dec.bogus.weight": torch.zeros(3)})
    missing = {k: v for k, v in sd.items() if k != "dec.conv_post.weight"}
    with pytest.raises(KeyError, match="dec.conv_post.weight"):
        V.extract_params(missing)
    with pytest.raises(ValueError, match="sid"):
        V.extract_params(sd, sid=109)

    # _orig_mod. prefix, legacy weight_g / weight_v, a dense pre-folded weight, and enc_q.* (ignored) are all accepted
    ref, _, _ = V.extract_params(sd, front_dtype="float32", dec_dtype="float32")
    alt = {}
    for k, v in sd.items():
        if k.startswith("dec.ups.0.parametrizations.weight.original"):
            alt[k.replace("parametrizations.weight.original0", "weight_g")
                 .replace("parametrizations.weight.original1", "weight_v")] = v
        elif k.startswith("flow.flows.0.enc.cond_layer.parametrizations.weight.original"):
            continue
        else:
            alt["_orig_mod." + k] = v
    g = sd["flow.flows.0.enc.cond_layer.parametrizations.weight.original0"].double()
    v = sd["flow.flows.0.enc.cond_layer.parametrizations.weight.original1"].double()
    alt["flow.flows.0.enc.cond_layer.weight"] = (g * v / v.norm(dim=(1, 2), keepdim=True)).float()
    alt["enc_q.pre.weight"] = torch.zeros(2)
    got, _, info = V.extract_params(alt, front_dtype="float32", dec_dtype="float32")
    assert info == {"consumed": 456, "ignored": 1, "total": 457}  # 2 parametrized tensors -> 1 dense weight
    np.testing.assert_allclose(np.array(got["dec"]["stages"][0]["up_w"]), np.array(ref["dec"]["stages"][0]["up_w"]))
    np.testing.assert_allclose(np.array(got["front"]["flows"][-1]["in_b"][0]),
                               np.array(ref["front"]["flows"][-1]["in_b"][0]), atol=1e-6)
    with pytest.raises(ValueError, match="arch"):
        MVCV6Vits48MLX.load_state({"arch": "mvc_v5", "model": sd})


def test_keyed_noise_is_deterministic_and_gaussian() -> None:
    a = V.frame_noise(7, 100, 50)
    b = V.frame_noise(7, 120, 50)
    np.testing.assert_array_equal(a[20:], b[:30])  # overlapping global frames -> identical draws
    assert not np.array_equal(V.frame_noise(8, 100, 50), a)
    big = V.frame_noise(1, 0, 4000).ravel()
    assert abs(big.mean()) < 0.01 and abs(big.std() - 1.0) < 0.01
    np.testing.assert_array_equal(V.sample_noise(3, 960, 480), V.sample_noise(3, 0, 1440)[960:])


def test_f0_to_coarse_matches_training_script() -> None:
    f0 = torch.tensor([0.0, 49.0, 50.0, 100.0, 220.0, 440.0, 1100.0, 1500.0])
    f0_mel = 1127.0 * torch.log1p(f0 / 700.0)
    lo, hi = 1127.0 * math.log1p(50.0 / 700.0), 1127.0 * math.log1p(1100.0 / 700.0)
    f0_mel = torch.where(f0_mel > 0, (f0_mel - lo) * 254.0 / (hi - lo) + 1.0, f0_mel)
    ref = f0_mel.clamp(1.0, 255.0).round().long().numpy()
    np.testing.assert_array_equal(V.f0_to_coarse_np(f0.numpy()), ref)
    np.testing.assert_array_equal(V.rvc_f0(np.array([30.0, 220.0, 2000.0, 220.0]), np.array([1, 1, 1, 0])),
                                  np.array([50.0, 220.0, 1100.0, 0.0], np.float32))


# ------------------------------------------------------------------------------------------- 2. FP32 parity
@needs_ckpt
@needs_ref
def test_fp32_parity_vs_applio_pytorch(hybrid_sd, ref_net) -> None:
    T = 120
    ph, f0, uv = _features(T)
    f0r = V.rvc_f0(f0, uv)
    zn = V.frame_noise(1234, 0, T)
    hn = V.sample_noise(1234, 0, T * HOP_48K)
    r = ref_net.infer(torch.from_numpy(ph)[None], torch.from_numpy(V.f0_to_coarse_np(f0r)).long()[None],
                      torch.from_numpy(f0r)[None], torch.from_numpy(zn.T.copy())[None], torch.from_numpy(hn))
    m = MVCV6Vits48MLX(hybrid_sd, dtype="float32", front_dtype="float32")
    m_p, logs_p = m.enc_p(ph, f0, uv)
    z = m.flow_reverse(r["z_p"][0].T.numpy())
    y_dec = m.dec(r["z"][0].T.numpy(), f0r, hn)
    y = m.forward(ph, f0, uv, noise=torch.from_numpy(zn.T.copy())[None], har_noise=hn)
    y_default = m.forward(ph, f0, uv)  # noise=None -> the same keyed draws
    o = r["o"][0, 0].numpy()
    errs = {
        "enc_p.m": _mae(m_p[0], r["m_p"][0].T.numpy()),
        "enc_p.logs": _mae(logs_p[0], r["logs_p"][0].T.numpy()),
        "flow": _mae(z[0], r["z"][0].T.numpy()),
        "dec": _mae(y_dec, o[None]),
        "forward": _mae(y, o[None]),
    }
    print("\n  FP32 MLX vs Applio PyTorch MAE: " + "  ".join(f"{k}={v:.2e}" for k, v in errs.items())
          + f"  (forward max={float(np.abs(np.array(y)[0] - o).max()):.2e}, |o| mean={float(np.abs(o).mean()):.3f})")
    assert tuple(y.shape) == (1, T * HOP_48K) and y.dtype == mx.float32
    for k, v in errs.items():
        assert v < 1e-5, f"{k} MAE {v:.3e}"
    np.testing.assert_array_equal(np.array(y), np.array(y_default))
    # Source parity: Applio's fmod phase vs our float64 continuous-phase accumulator agree on the same draws
    h_t = V.har_source_torchlike(f0r, hn, *m.src_lin)
    h_c, _ = V.har_source_contphase(f0r, hn, 0.0, *m.src_lin)
    assert float(np.abs(h_t - h_c).max()) < 1e-5


# ------------------------------------------------------------------------------------------- 3. FP16 stability
@needs_ckpt
@needs_ref
def test_fp16_stability_vs_fp32(hybrid_sd, ref_net) -> None:
    T = 300
    ph, f0, uv = _features(T, seed=3, uv_gap=(100, 140))
    ph = ph * 2.0  # hot input to stress the dynamic range
    f0[200:260] = 900.0  # high-pitch run (max NSF excitation rate)
    m32 = MVCV6Vits48MLX(hybrid_sd, dtype="float32")
    y32 = np.array(m32.forward(ph, f0, uv))
    report = {}
    for name, fdt in [("dec16_front32", "float32"), ("all16", "float16")]:
        m16 = MVCV6Vits48MLX(hybrid_sd, dtype="float16", front_dtype=fdt)
        y16 = np.array(m16.forward(ph, f0, uv))
        assert np.isfinite(y16).all(), name
        report[name] = (_mae(y16, y32), float(np.abs(y16 - y32).max()))
    # dec activations peak far below the FP16 limit (65504)
    m16 = MVCV6Vits48MLX(hybrid_sd, dtype="float16")
    m_p, logs_p = m32.enc_p(ph, f0, uv)
    z = np.array(m32.flow_reverse(np.array(m_p[0] + mx.exp(logs_p[0]) * V.frame_noise(1234, 0, T) * V.Z_SCALE)))
    probe = []
    V._dec(m16.params["dec"], mx.array(z), mx.array(m16.har_source(V.rvc_f0(f0, uv))[None]), probe=probe)
    peak = max(float(p.astype(mx.float32).item()) for p in probe)
    print("\n  FP16 vs FP32 MAE / max: " + "  ".join(f"{k}: {a:.2e} / {b:.2e}" for k, (a, b) in report.items())
          + f"   dec peak |act|={peak:.1f}")
    assert report["dec16_front32"][0] < 2e-3 and report["all16"][0] < 2e-3
    assert report["dec16_front32"][0] < 1e-3  # default config
    assert peak < 6.5e3, "dec activations within 10x of FP16 overflow"


# ------------------------------------------------------------------------------------------- 4. streaming
def _stream(m: MVCV6Vits48MLX, ph, f0, uv, F: int, L: int, n_chunks: int, crossfade_ms: float = 5.0):
    outs = []
    for c in range(n_chunks):
        s = c * F
        outs.append(np.array(m.step(ph[s:s + F + L], f0[s:s + F + L], uv[s:s + F + L], lookahead_frames=L,
                                    crossfade_ms=crossfade_ms))[0])
    return np.concatenate(outs)


@needs_ckpt
@pytest.mark.parametrize("F,L,past", [(2, 6, 600), (4, 6, 600), (4, 8, 800)])
def test_streaming_continuity_and_boundaries(hybrid_sd, F, L, past) -> None:
    T = 260
    ph, f0, uv = _features(T + L, seed=5, uv_gap=(120, 140))
    m = MVCV6Vits48MLX(hybrid_sd, dtype="float16", past_ms=past, dec_left_frames=8)
    n_chunks = T // F
    y = _stream(m, ph, f0, uv, F, L, n_chunks)
    assert y.shape == (n_chunks * F * HOP_48K,) and np.isfinite(y).all()
    assert m._frame_idx == n_chunks * F

    def seam_stats(sig):
        d = np.abs(np.diff(sig))
        n = F * HOP_48K
        bnd = np.arange(n, sig.size, n) - 1  # step across each chunk seam
        ctrl = np.concatenate([bnd - n // 4, bnd - n // 2, bnd - 3 * n // 4])  # mid-chunk control steps
        return d, d[bnd], d[ctrl]

    d, seam, ctrl = seam_stats(y)
    p999, p9999 = float(np.percentile(d, 99.9)), float(np.percentile(d, 99.99))
    m.reset()
    _, seam_nx, _ = seam_stats(_stream(m, ph, f0, uv, F, L, n_chunks, crossfade_ms=0.0))
    print(f"\n  stream F={F} L={L} past={past}ms: {n_chunks} chunks, |y|max={np.abs(y).max():.3f}; seam step "
          f"max={seam.max():.4f} mean={seam.mean():.4f} | mid-chunk mean={ctrl.mean():.4f} | p99.9={p999:.4f} "
          f"p99.99={p9999:.4f} | no-crossfade seam mean={seam_nx.mean():.4f} max={seam_nx.max():.4f}")
    assert seam.mean() <= 1.25 * ctrl.mean()  # seams are statistically indistinguishable from in-chunk steps
    assert seam.max() <= p9999
    assert seam_nx.mean() > 1.5 * seam.mean()  # the detector does see un-crossfaded seams
    # Streamed audio tracks offline synthesis of the same utterance (same keyed z / NSF noise).
    y_off = np.array(m.forward(ph[:T + L], f0[:T + L], uv[:T + L]))[0][: y.size]
    seg = slice(100 * HOP_48K, None)
    corr = float(np.corrcoef(y_off[seg], y[seg])[0, 1])
    print(f"  stream vs offline corr={corr:.3f}")
    assert corr > 0.5


@needs_ckpt
def test_streaming_contphase_has_zero_phase_drift(hybrid_sd) -> None:
    """``_phase`` after N committed frames equals the closed-form integral of f0 (float64), to ~1e-9 cycles."""
    m = MVCV6Vits48MLX(hybrid_sd, dtype="float16", compile_model=False)
    T, F, L = 3000, 4, 6  # 30 s
    rng = np.random.default_rng(0)
    f0 = (150.0 + 400.0 * rng.random(T + L)).astype(np.float32)
    uv = np.ones(T + L, np.float32)
    f0r = V.rvc_f0(f0, uv)
    m._hist_ph = np.zeros((0, 768), np.float32)
    for c in range(T // F):  # source-only path of step(): exercise the phase / har bookkeeping directly
        s = c * F
        har, m._phase = V.har_source_contphase(f0r[s:s + F + L], np.zeros((F + L) * HOP_48K, np.float32),
                                               m._phase, *m.src_lin, commit_samples=F * HOP_48K)
    exact = math.fsum(float(v) * HOP_48K / SR_48K for v in f0r[:T]) % 1.0
    drift = abs((m._phase - exact + 0.5) % 1.0 - 0.5)
    print(f"\n  ContPhase drift after {T / 100:.0f} s: {drift:.2e} cycles")
    assert drift < 1e-7

    # And the real stepper: committed phase equals the same integral after a short stream
    m.reset()
    ph, f0b, uvb = _features(60 + L, seed=2, uv_gap=None)
    _stream(m, ph, f0b, uvb, 4, L, 15)
    exact = math.fsum(float(v) * HOP_48K / SR_48K for v in V.rvc_f0(f0b, uvb)[:60]) % 1.0
    assert abs((m._phase - exact + 0.5) % 1.0 - 0.5) < 1e-9


@needs_ckpt
def test_streaming_is_causal_beyond_lookahead(hybrid_sd) -> None:
    """Perturbing frames beyond ``F + L`` of the current call never changes already-emitted audio."""
    T, F, L = 120, 2, 6
    ph, f0, uv = _features(T + L, seed=9, uv_gap=None)
    m = MVCV6Vits48MLX(hybrid_sd, dtype="float32", compile_model=False)
    ya = _stream(m, ph, f0, uv, F, L, T // F)
    ph2, f02, uv2 = ph.copy(), f0.copy(), uv.copy()
    cut = 80  # frames >= cut perturbed
    ph2[cut:] = np.random.default_rng(1).standard_normal(ph2[cut:].shape).astype(np.float32) * 3.0
    f02[cut:] = 700.0
    uv2[cut:] = 0.0
    m.reset()
    yb = _stream(m, ph2, f02, uv2, F, L, T // F)
    # Chunk c (frames [cF, cF + F)) sees frames < cF + F + L. Output before the first chunk that sees `cut` is exact.
    first_dirty_chunk = (cut - L - F) // F + 1
    clean = first_dirty_chunk * F * HOP_48K
    np.testing.assert_array_equal(ya[:clean], yb[:clean])
    assert np.abs(ya[clean:] - yb[clean:]).max() > 1e-3
    # Lookahead semantic: the very next chunk does change (frames within L are used)
    assert np.abs(ya[clean:clean + F * HOP_48K] - yb[clean:clean + F * HOP_48K]).max() > 0


@needs_ckpt
def test_streaming_overlap_frames_share_identical_latent_noise(hybrid_sd) -> None:
    m = MVCV6Vits48MLX(hybrid_sd, dtype="float16", compile_model=False, past_ms=600)
    ph, f0, uv = _features(40, seed=1, uv_gap=None)
    _stream(m, ph, f0, uv, 4, 6, 3)
    hist_zn = m._hist_zn.copy()  # noise of committed frames 0..11
    np.testing.assert_array_equal(hist_zn, V.frame_noise(m.noise_seed, 0, 12))


@needs_ckpt
def test_voice_preload_and_switch(hybrid_sd) -> None:
    m = MVCV6Vits48MLX(hybrid_sd, dtype="float16", voice_name="voice_hybrid")
    m.preload_voice("voice_pureon", CK_PUREON)
    assert m.voices == ["voice_hybrid", "voice_pureon"]
    T, F, L = 80, 2, 6
    ph, f0, uv = _features(T + L, seed=4, uv_gap=None)
    outs = {}
    for name in ("voice_hybrid", "voice_pureon", "voice_hybrid"):
        t0 = time.perf_counter()
        m.switch_voice(name)
        dt_switch = (time.perf_counter() - t0) * 1e6
        assert dt_switch < 1000.0, f"switch took {dt_switch:.0f} us"
        m.reset()
        y = _stream(m, ph, f0, uv, F, L, T // F)
        assert np.isfinite(y).all() and np.abs(y).max() > 1e-3
        outs.setdefault(name, []).append(y)
    a, b = outs["voice_hybrid"][0], outs["voice_pureon"][0]
    np.testing.assert_array_equal(outs["voice_hybrid"][0], outs["voice_hybrid"][1])  # deterministic round-trip
    rel = float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(a ** 2)))
    print(f"\n  hybrid vs pureon relative RMS difference: {rel:.3f}")
    assert rel > 0.05
    # Mid-stream switch: same compiled graph, continuous output
    m.reset()
    y1 = _stream(m, ph, f0, uv, F, L, 20)
    m.switch_voice("voice_pureon")
    y2 = _stream(m, ph[40:], f0[40:], uv[40:], F, L, 10)
    assert np.isfinite(np.concatenate([y1, y2])).all()
    with pytest.raises(KeyError):
        m.switch_voice("nope")


# ------------------------------------------------------------------------------------------- 5. latency
LATENCY_CASES = [
    ("20ms", 2, 6, 600.0),
    ("40ms", 4, 6, 600.0),
    ("40ms", 4, 8, 800.0),
]


@needs_ckpt
@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_latency_m1_ultra(hybrid_sd, dtype) -> None:
    rows = []
    for tag, F, L, past in LATENCY_CASES:
        m = MVCV6Vits48MLX(hybrid_sd, dtype=dtype, past_ms=past, dec_left_frames=8)
        n = 20 + 100
        T = n * F + L + int(past // 10) * 2
        ph, f0, uv = _features(T, seed=11, uv_gap=None)
        # fill history to steady state (compiles the start-up variants), then 20 warm-up + 100 timed calls
        pos = 0
        for _ in range(int(past // 10) // F + 1):
            mx.eval(m.step(ph[pos:pos + F + L], f0[pos:pos + F + L], uv[pos:pos + F + L], lookahead_frames=L))
            pos += F
        times = []
        for i in range(n):
            s = pos % (T - F - L)
            t0 = time.perf_counter()
            out = m.step(ph[s:s + F + L], f0[s:s + F + L], uv[s:s + F + L], lookahead_frames=L)
            mx.eval(out)
            dt_ms = (time.perf_counter() - t0) * 1e3
            pos += F
            if i >= 20:
                times.append(dt_ms)
        assert tuple(out.shape) == (1, F * HOP_48K)
        p50, p95 = float(np.percentile(times, 50)), float(np.percentile(times, 95))
        rows.append((tag, F, L, past, p50, p95, max(times)))
    print(f"\n  MLX {dtype} step() latency on {_device_name()} (dec_left=8, 20 warm-up + 100 timed, mx.eval):")
    for tag, F, L, past, p50, p95, mxx in rows:
        print(f"    {tag} chunk F={F} L={L} past={past:.0f}ms: p50={p50:6.2f} ms  p95={p95:6.2f} ms  "
              f"max={mxx:6.2f} ms  (RTF p50={p50 / (F * 10):.2f})")
    for tag, F, L, past, p50, p95, mxx in rows:
        assert p50 < F * 10.0, f"{tag} F={F}: p50 {p50:.2f} ms is not real-time"


def _device_name() -> str:
    try:
        return str(mx.device_info().get("device_name", "MLX GPU"))
    except Exception:  # noqa: BLE001
        return "MLX GPU"
