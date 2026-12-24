"""Fast deterministic CPU tests for the ``mvc_v6_base_jp_48k`` curation / pretraining / export pipeline.

Run:
    cd training && uv run --extra mlx --extra train --extra dev pytest tests/test_base48k_jp_pipeline.py -v

Applio-dependent tests (``no_grad`` backward through ``Synthesizer``) run only when ``MVC_APPLIO_ROOT`` points to an
Applio checkout; MLX tests skip off Apple Silicon.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")
pytest.importorskip("scipy")

TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from neon_vc import base48k_audio as A  # noqa: E402
from neon_vc import base48k_speaker as S  # noqa: E402
from neon_vc.base48k_augment import AugConfig, augment_w16, vtlp_cepstral  # noqa: E402
from neon_vc.base48k_data import SegmentSampler, ShardStore, make_synthetic_dataset, read_index, synth_voice  # noqa: E402
from neon_vc.base48k_frontend import (L_MAX, SEG_FRAMES, check_frontend_parity, content_full_utterance,  # noqa: E402
                                      content_segment_batch, sinc_48k_to_16k, swift_linear_resample,
                                      window_geometry)
from neon_vc.mvc_content_student import ContentStudent  # noqa: E402

APPLIO_ROOT = os.environ.get("MVC_APPLIO_ROOT", "")
needs_applio = pytest.mark.skipif(not (APPLIO_ROOT and (Path(APPLIO_ROOT) / "rvc").is_dir()),
                                  reason="set MVC_APPLIO_ROOT to an Applio checkout")


@pytest.fixture(scope="module")
def student() -> ContentStudent:
    """v3 geometry (conv2d stem, 10 blocks, window 20, pos_kernel 7 -> ~256-frame RF) at a small width."""
    torch.manual_seed(0)
    m = ContentStudent(dim=64, blocks=10, heads=2, ffn=128, window_frames=20, stem_type="conv2d").eval()
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(3.0)  # sharper mixing than the LayerScale init so context errors would be visible
    return m.requires_grad_(False)


@pytest.fixture(scope="module")
def voice48() -> torch.Tensor:
    rng = np.random.default_rng(1)
    return torch.from_numpy(synth_voice(640, 160.0, 900.0, rng))


# --------------------------------------------------------------------------------------------- frontend exactness


def test_window_geometry_rules() -> None:
    assert window_geometry(0, 500) == (0, 8)
    assert window_geometry(40, 500) == (40, 8)
    assert window_geometry(300, 700) == (L_MAX, 8)
    assert window_geometry(500 - SEG_FRAMES, 500) == (L_MAX, 0)
    assert window_geometry(500 - SEG_FRAMES - 3, 500) == (L_MAX, 3)
    with pytest.raises(ValueError):
        window_geometry(500 - SEG_FRAMES + 1, 500)


@pytest.mark.parametrize("st", [0, 40, 263, 264, 300, 500, -1], ids=lambda s: f"st{s}")
def test_windowed_content_matches_full_utterance(student, voice48, st) -> None:
    res = check_frontend_parity(student, voice48, starts=(st,), heads=(20, 40), tol=5e-4)
    assert res and max(res.values()) < 5e-4, res


def test_batched_right_padding_and_per_sample_head_clamp(student, voice48) -> None:
    """Mixed window lengths in one right-padded batch, mixed heads, incl. an utterance-end window (R = 0)."""
    T = voice48.shape[0] // 480
    full16 = sinc_48k_to_16k(voice48)
    ref = {ms: content_full_utterance(student, full16, ms) for ms in (20, 40)}
    starts, heads = [0, 120, T - SEG_FRAMES, 400], [40, 20, 40, 20]
    wins, Ls = [], []
    for st in starts:
        L, R = window_geometry(st, T)
        wins.append(sinc_48k_to_16k(voice48[(st - L) * 480:(st + SEG_FRAMES + R) * 480]))
        Ls.append(L)
    with torch.no_grad():
        got = content_segment_batch(student, wins, Ls, heads)
    for i, (st, ms) in enumerate(zip(starts, heads)):
        mae = float((got[i] - ref[ms][st:st + SEG_FRAMES]).abs().mean())
        assert mae < 5e-4, (st, ms, mae)
    assert got.dtype == torch.float32 and got.is_contiguous()


def test_inference_mode_is_refused(student, voice48) -> None:
    w16 = sinc_48k_to_16k(voice48[: 100 * 480])
    with torch.inference_mode(), pytest.raises(RuntimeError, match="no_grad"):
        content_segment_batch(student, [w16], [0], [40])


def test_no_grad_features_backprop_into_trainable_projection(student, voice48) -> None:
    """Features extracted under no_grad() are ordinary leaf tensors usable by a trainable enc_p.emb_phone."""
    w16 = sinc_48k_to_16k(voice48[: 200 * 480])
    with torch.no_grad():
        ph = content_segment_batch(student, [w16, w16], [0, 10], [40, 20], seg=SEG_FRAMES)
    assert not ph.requires_grad and not ph.is_inference()
    emb_phone = torch.nn.Linear(768, 192)
    loss = emb_phone(ph).pow(2).mean()
    loss.backward()
    assert emb_phone.weight.grad is not None and torch.isfinite(emb_phone.weight.grad).all()
    assert float(emb_phone.weight.grad.abs().sum()) > 0


@needs_applio
def test_no_grad_frontend_backward_through_applio_synthesizer(student, voice48) -> None:
    from neon_vc import base48k_train_utils as U

    ap = U.import_applio(APPLIO_ROOT)
    net_g = U.build_synthesizer(ap, n_spk=3, upsample_initial_channel=32)
    U.set_phase0_trainable(net_g)
    w16 = sinc_48k_to_16k(voice48[: 120 * 480])
    with torch.no_grad():
        ph = content_segment_batch(student, [w16, w16], [0, 4], [40, 20])
    spec = ap.spec(voice48[: SEG_FRAMES * 480][None].repeat(2, 1), 2048, 480, 2048, center=False)[..., :SEG_FRAMES]
    f0 = torch.full((2, SEG_FRAMES), 160.0)
    lens = torch.full((2,), SEG_FRAMES)
    out = net_g(ph, lens, U.f0_to_coarse(f0), f0, spec, lens, torch.tensor([0, 2]))
    z_p, m_p, logs_p, logs_q = out[4][1], out[4][2], out[4][3], out[4][5]
    loss = ap.kl_loss(z_p, logs_q, m_p, logs_p, out[3]) + out[0].abs().mean()
    loss.backward()
    assert net_g.enc_p.emb_phone.weight.grad is not None
    assert net_g.emb_g.weight.grad is not None
    assert all(p.grad is None for n, p in net_g.named_parameters() if n.startswith("dec.ups."))


# --------------------------------------------------------------------------------------------- emb_g shell init


def test_empirical_shell_emb_g_init_preserves_row_norms() -> None:
    from neon_vc.base48k_train_utils import shell_init_emb_g

    g = torch.Generator().manual_seed(0)
    w_pre = torch.randn(109, 256, generator=g) * 0.27
    w_pre[5] = 0.0  # an empty row must be excluded
    init = shell_init_emb_g(w_pre, 250, torch.Generator().manual_seed(1))
    e, src = init["weight"], init["valid_rows"][init["source_rows"]]
    assert e.shape == (250, 256) and init["valid_rows"].shape[0] == 108
    torch.testing.assert_close(e.norm(dim=1), src.norm(dim=1), rtol=1e-5, atol=1e-5)
    cos = torch.nn.functional.cosine_similarity(e, src, dim=1)
    assert float(cos.min()) > 0.99 and float(cos.max()) < 1.0  # perturbed, but near its source row
    counts = torch.bincount(init["source_rows"], minlength=108)
    assert int(counts.max() - counts.min()) <= 1  # round-robin coverage
    assert abs(float(e.norm(dim=1).median()) / float(init["valid_rows"].norm(dim=1).median()) - 1.0) < 0.05


def test_emb_g_has_zero_weight_decay_group() -> None:
    from neon_vc.base48k_train_utils import g_param_groups

    net = torch.nn.Module()
    net.emb_g = torch.nn.Embedding(4, 8)
    net.enc_p = torch.nn.Linear(8, 8)
    groups = g_param_groups(net, 1e-4, 1e-3, wd_body=0.01)
    emb = [g for g in groups if g["name"] == "emb_g"][0]
    assert emb["weight_decay"] == 0.0 and emb["lr"] == 1e-3 and len(emb["params"]) == 1


# --------------------------------------------------------------------------------------------- augmentation


def test_vtlp_preserves_length_and_is_finite() -> None:
    rng = np.random.default_rng(2)
    w16 = sinc_48k_to_16k(torch.from_numpy(synth_voice(150, 140.0, 800.0, rng)))
    for alpha in (0.85, 1.0, 1.15):
        y = vtlp_cepstral(w16, alpha)
        assert y.shape == w16.shape and torch.isfinite(y).all()
    y1 = vtlp_cepstral(w16, 1.0)
    assert float((y1 - w16).abs().mean()) < 1e-3  # alpha = 1 is (near-)identity


def test_vtlp_preserves_f0_and_timing() -> None:
    sr, n = 16000, 16000
    t = np.arange(n) / sr
    x = sum(np.sin(2 * np.pi * 150.0 * k * t) / k for k in range(1, 30)).astype(np.float32)
    x[: n // 2] *= 0.05  # loud second half: energy onset must not move
    y = vtlp_cepstral(torch.from_numpy(x), 1.15).numpy()
    seg = y[n // 2 + 1000:]
    ac = np.correlate(seg, seg, "full")[len(seg) - 1:]
    lag = np.argmax(ac[60:200]) + 60
    assert abs(sr / lag - 150.0) < 3.0
    env = np.convolve(np.abs(y), np.ones(160) / 160, "same")
    onset = np.argmax(env > 0.5 * env.max())
    assert abs(onset - n // 2) < 400


def test_augment_mixture_shapes_and_clean_branch() -> None:
    rng = np.random.default_rng(3)
    w48 = torch.from_numpy(synth_voice(120, 200.0, 1000.0, rng))
    g = torch.Generator().manual_seed(0)
    clean = augment_w16(w48, AugConfig.disabled(), g)
    torch.testing.assert_close(clean, sinc_48k_to_16k(w48))
    log = {}
    cfg = AugConfig(p_clean=0.0, p_linear=1.0, p_vtlp=1.0, p_eq=1.0, p_gain=1.0, p_noise=1.0, p_reverb=1.0,
                    gain_db=(6.0, 6.0))
    for _ in range(3):
        y = augment_w16(w48, cfg, g, log)
        assert y.shape == (w48.shape[0] // 3,) and torch.isfinite(y).all() and float(y.abs().max()) <= 1.0
    assert log["perturbed"] == 3 and log["vtlp"] == 3 and log["reverb"] == 3


def test_swift_linear_resample_ports_match() -> None:
    x = np.random.default_rng(4).standard_normal(4801).astype(np.float32)
    a = A.resample_linear_swift(x, 48000, 16000)
    b = swift_linear_resample(torch.from_numpy(x)).numpy()
    assert a.shape == b.shape == (1600,)
    np.testing.assert_allclose(a, b, atol=1e-6)


# --------------------------------------------------------------------------------------------- curation DSP


def test_peak_normalisation_trim_and_guards() -> None:
    rng = np.random.default_rng(5)
    v = synth_voice(200, 180.0, 900.0, rng) * 0.3
    x = np.concatenate([np.zeros(48000), v, np.zeros(48000)]).astype(np.float32)
    r = A.condition_clip(x, 48000)
    assert r.ok, r.reason
    y = A.apply_conditioning(x, r.to_dict())
    assert abs(float(np.max(np.abs(y))) - 0.9) < 1e-4
    assert (r.trim_end - r.trim_start) % 480 == 0
    assert r.trim_start <= 48000 - 4800 + 960 and r.trim_start >= 48000 - 4800 - 960  # 100 ms margin kept
    r2 = A.condition_clip(x, 48000, A.ConditionConfig(norm_mode="active_rms"))
    assert r2.ok and abs(r2.stats["post_active_rms_db"] - (-20.0)) < 0.5 or r2.stats["post_peak"] <= 0.92 + 1e-6
    assert A.condition_clip(x, 44100).reason == "sr_44100"
    assert A.condition_clip(x * 0.001, 48000).reason == "low_peak"
    assert A.condition_clip(np.zeros(48000 * 30, np.float32) + v[:1].repeat(1), 48000).ok is False


def test_flat_top_clipping_detector() -> None:
    rng = np.random.default_rng(6)
    v = synth_voice(200, 150.0, 900.0, rng).astype(np.float64)
    clipped = np.clip(v * 4.0, -0.6, 0.6) * (0.5 / 0.6)  # hard-clipped then normalised DOWN (no 0.995 samples)
    assert A.flat_top_fraction(v, np.max(np.abs(v))) < 1e-3
    assert A.flat_top_fraction(clipped, np.max(np.abs(clipped))) > 1e-3
    assert A.condition_clip(clipped.astype(np.float32), 48000).reason == "flat_top_clipping"


def test_spectral_features_separate_native_from_downsampled() -> None:
    rng = np.random.default_rng(7)
    pos = [A.spectral_features(synth_voice(300, f, 900.0 + 100 * i, rng)) for i, f in enumerate((110, 160, 220, 280))]
    assert all(p["status"] == "ok" for p in pos)
    neg = {f"down_up_{m // 1000}k": [A.spectral_features(A.down_up(synth_voice(300, f, 900.0, rng), m))
                                     for f in (110, 160, 220, 280)] for m in (16000, 24000, 32000)}
    for p in pos:
        for k, fs in neg.items():
            for f in fs:
                assert f["r_16_20_db"] < p["r_16_20_db"] - 10.0, k
    assert np.mean([f["r_8_12_db"] for f in neg["down_up_16k"]]) < np.mean([p["r_8_12_db"] for p in pos]) - 10.0
    gates = A.calibrate_gates(pos, neg, max_frr=0.03)
    assert gates["features"]["r_16_20_db"]["enabled"]
    assert gates["report"]["down_up_32k"]["rejection"] == 1.0
    assert gates["report"]["positives"]["false_rejection"] == 0.0


def _real_like_cohorts(n: int = 200, seed: int = 11):
    """Feature cohorts shaped like real g21 48 kHz data: each band-limited class is separated by ONE cutoff detector."""
    rng = np.random.default_rng(seed)

    def cohort(**kw):  # feature -> (mean, std)
        base = {"r_8_12_db": (-23.0, 6.0), "r_12_16_db": (-32.0, 6.0), "r_16_20_db": (-38.0, 6.0),
                "drop_8k_db": (3.0, 4.0), "drop_12k_db": (6.0, 3.0), "drop_16k_db": (3.0, 3.0),
                "sfm_voiced_8_16": (0.23, 0.05), "sfm_voiced_16_20": (0.54, 0.02), "tmod_8_16": (4.3, 1.0)}
        base.update(kw)
        return [{"status": "ok", **{k: float(rng.normal(m, sd)) for k, (m, sd) in base.items()}} for _ in range(n)]

    pos = cohort()
    neg = {"down_up_16k": cohort(r_8_12_db=(-42.0, 6.0), r_12_16_db=(-64.0, 4.0), drop_8k_db=(26.0, 3.0),
                                 sfm_voiced_8_16=(0.0, 0.002), sfm_voiced_16_20=(0.01, 0.005)),
           "down_up_24k": cohort(r_12_16_db=(-46.0, 6.0), drop_12k_db=(20.0, 1.5), r_16_20_db=(-82.0, 5.0)),
           "down_up_32k": cohort(drop_16k_db=(15.6, 0.9), r_16_20_db=(-40.0, 6.0)),
           "codec_opus": cohort(sfm_voiced_16_20=(0.57, 0.02))}  # fullband: indistinguishable by bandwidth
    return pos, neg


def test_per_class_auc_enables_band_specific_cutoff_detectors() -> None:
    pos, neg = _real_like_cohorts()
    neg_all = [f for fs in neg.values() for f in fs]
    pv = np.array([f["drop_8k_db"] for f in pos])
    nv = np.array([f["drop_8k_db"] for f in neg_all])
    assert A._auc(pv, nv, "max") < 0.8  # pooled AUC dilutes the 16 kHz-cutoff detector (the real-data bug)
    g = A.calibrate_gates(pos, neg, max_frr=0.03, diagnostic_neg_classes=("codec_opus",),
                          min_neg_rejection=0.95)
    for name in ("drop_8k_db", "drop_12k_db", "drop_16k_db"):
        f = g["features"][name]
        assert f["enabled"] and f["max_class_auc"] > 0.95 and f["auc"] < f["max_class_auc"], name
    assert g["features"]["drop_8k_db"]["per_class_auc"]["down_up_16k"] > 0.99
    assert g["features"]["drop_12k_db"]["per_class_auc"]["down_up_24k"] > 0.99
    assert g["features"]["drop_16k_db"]["per_class_auc"]["down_up_32k"] > 0.99
    assert not g["features"]["tmod_8_16"]["enabled"]
    assert g["report"]["positives"]["false_rejection"] <= 0.03
    for cls in ("down_up_16k", "down_up_24k", "down_up_32k"):
        assert g["report"][cls]["rejection"] >= 0.95, cls
    assert g["report"]["codec_opus"]["diagnostic"] and g["report"]["codec_opus"]["rejection"] < 0.5
    assert g["meets_targets"], g["failures"]


def test_diagnostic_class_is_reported_but_not_hard_gated() -> None:
    pos, neg = _real_like_cohorts(seed=12)
    strict = A.calibrate_gates(pos, neg, max_frr=0.03)  # codec_opus counted as a hard class
    assert any(f.startswith("negative_rejection:codec_opus") for f in strict["failures"]) and not strict["meets_targets"]
    diag = A.calibrate_gates(pos, neg, max_frr=0.03, diagnostic_neg_classes=("codec_opus",))
    assert "codec_opus" in diag["report"] and diag["report"]["codec_opus"]["n"] == len(neg["codec_opus"])
    assert not any("codec_opus" in f for f in diag["failures"]) and diag["meets_targets"]
    # a diagnostic class that is required must still exist (fail-closed on a missing cohort)
    miss = A.calibrate_gates(pos, {k: v for k, v in neg.items() if k != "codec_opus"}, max_frr=0.03,
                             required_neg_classes=("codec_opus",), diagnostic_neg_classes=("codec_opus",))
    assert any(f.startswith("missing_negative_class:codec_opus") for f in miss["failures"])


def test_sfm_features_reject_band_limited_not_clean() -> None:
    assert A.FEATURE_DIRECTIONS["sfm_voiced_8_16"] == "min" and A.FEATURE_DIRECTIONS["sfm_voiced_16_20"] == "min"
    pos, neg = _real_like_cohorts(seed=13)
    g = A.calibrate_gates(pos, neg, max_frr=0.03, diagnostic_neg_classes=("codec_opus",))
    assert g["features"]["sfm_voiced_16_20"]["per_class_auc"]["down_up_16k"] > 0.99
    assert g["features"]["sfm_voiced_8_16"]["enabled"]
    assert not A.apply_gates({**neg["down_up_16k"][0], "r_8_12_db": -23.0, "r_12_16_db": -32.0,
                              "drop_8k_db": 3.0}, g)[0]  # SFM collapse alone rejects band-limited audio
    assert A.apply_gates(pos[0], g)[0]


def test_insufficient_active_frames_fail_closed() -> None:
    x = np.zeros(48000, np.float32)
    x[1000:1480] = 0.5
    f = A.spectral_features(x)
    assert f["status"] == "insufficient_active_frames"
    assert A.apply_gates(f, A.default_gates_for_smoke_test())[0] is False


def test_canonical_hash_is_gain_and_padding_invariant() -> None:
    v = synth_voice(150, 170.0, 800.0, np.random.default_rng(8))
    h1 = A.canonical_pcm_sha256(v, 48000)
    h2 = A.canonical_pcm_sha256(np.concatenate([np.zeros(4800, np.float32), v * 0.5]), 48000)
    assert h1 == h2 and h1 != A.canonical_pcm_sha256(v[::-1].copy(), 48000)


# --------------------------------------------------------------------------------------------- speaker purity / split


def _clusters(rng, centers, n, noise=0.15):
    return np.concatenate([c + noise * rng.standard_normal((n, c.size)) for c in centers])


def test_catch_all_bucket_is_rejected_and_pure_kept() -> None:
    rng = np.random.default_rng(9)
    a, b = rng.standard_normal(32), rng.standard_normal(32)
    cfg = S.PurityConfig()
    mixed = S.audit_speaker(_clusters(rng, [a, b], 60), 4 * 3600.0, cfg)
    assert mixed["action"] == "reject"
    pure = S.audit_speaker(_clusters(rng, [a], 80, noise=0.1), 600.0, cfg)
    assert pure["action"] == "keep" and pure["keep_mask"].mean() > 0.9
    split = S.audit_speaker(_clusters(rng, [a, b], 60), 4 * 3600.0, S.PurityConfig(catch_all_policy="split"))
    assert split["action"] == "split" and len(S.split_bucket(_clusters(rng, [a, b], 60), split["labels"],
                                                             S.PurityConfig(catch_all_policy="split"))) == 2


def test_leakage_check_flags_holdout_speaker() -> None:
    rng = np.random.default_rng(10)
    z, other = rng.standard_normal(32), rng.standard_normal(32)
    hold = {"zhezhi_48k": _clusters(rng, [z], 20, 0.1)}
    assert S.leakage_check("pack-x", _clusters(rng, [z], 30, 0.1), hold)["leak"]
    assert not S.leakage_check("pack-y", _clusters(rng, [other], 30, 0.1), hold)["leak"]
    assert S.leakage_check("ZheZhi-voice", _clusters(rng, [other], 30, 0.1), hold)["leak"]


def test_embedder_fail_closed_and_wavlm_refused() -> None:
    with pytest.raises(ValueError, match="WavLM"):
        S.load_embedder("microsoft/wavlm-base-plus-sv")
    with pytest.raises(S.EmbedderUnavailable):
        S.load_embedder("unverified-smoke-test", allow_unverified=False)
    with pytest.raises(S.EmbedderUnavailable):
        S.load_embedder("torchscript:/nonexistent/ecapa.pt")


def test_four_way_split_is_speaker_disjoint_and_rechecks_duration() -> None:
    rng = np.random.default_rng(11)
    speakers, clips = [], {}
    for i in range(120):
        f0 = [100.0, 170.0, 230.0, 300.0][i % 4]
        n = int(rng.integers(40, 80))
        clips[f"s{i:03d}"] = [{"clip_id": f"s{i:03d}_{k}", "dur_s": 15.0} for k in range(n)]
        speakers.append({"spk": f"s{i:03d}", "dur_s": 15.0 * n, "n_clips": n, "f0_med_hz": f0})
    cfg = S.SplitConfig(n_val_seen_speakers=20, n_enroll_clips=20, n_ref_clips=8)  # tiny synthetic minimums
    sp = S.make_splits(speakers, clips, cfg)
    assign = sp["assign"]
    assert sum(v == "val_gate_unseen_48k" for v in assign.values()) == 12
    assert sum(v == "val_dev_unseen_48k" for v in assign.values()) == 12
    for spk, split in assign.items():
        if split == "train_48k":
            kept = [c for c in clips[spk] if c["clip_id"] not in sp["val_seen_clips"]]
            assert sum(c["dur_s"] for c in kept) >= 300.0 and len(kept) >= 40
    vs_spk = {c.split("_")[0] for c in sp["val_seen_clips"]}
    assert vs_spk and all(assign[s] == "train_48k" for s in vs_spk)
    again = S.make_splits(speakers, clips, cfg)
    assert again["assign"] == assign  # deterministic


# --------------------------------------------------------------------------------------------- data shards


def test_synthetic_shards_and_sampler(tmp_path) -> None:
    d = make_synthetic_dataset(tmp_path, n_spk=3, clips_per_spk=3, seed=0)
    rows = read_index(d / "train_index.jsonl")
    store = ShardStore(d)
    r = rows[0]
    assert store.pcm(r).shape == (r["n_frames"] * 480,) and store.feat(r).shape == (r["n_frames"], 2)
    ds = SegmentSampler(d, rows, 3, base_seed=1, rank=0)
    it = iter(ds)
    for _ in range(5):
        item = next(it)
        assert item["w48"].shape[0] == (item["L"] + SEG_FRAMES + item["R"]) * 480
        assert item["feat"].shape == (SEG_FRAMES, 2)
    a = [next(iter(SegmentSampler(d, rows, 3, base_seed=1, rank=k)))["st"] for k in range(4)]
    assert len(set(a)) > 1  # rank-unique streams


# --------------------------------------------------------------------------------------------- MLX z_scale / g_override


def _fake_v6_state(n_spk: int = 3):
    """Random Applio-layout f0G48k state dict (dense weights, inference keys only)."""
    rng = np.random.default_rng(12)
    V6 = pytest.importorskip("neon_vc.mvc_v6_vits48_mlx")
    H, F, K = V6.HIDDEN, V6.FILTER, V6.ENC_KERNEL

    def w(*s, scale=0.05):
        return torch.from_numpy((scale * rng.standard_normal(s)).astype(np.float32))

    sd = {"emb_g.weight": w(n_spk, 256, scale=0.27), "enc_p.emb_phone.weight": w(H, 768), "enc_p.emb_phone.bias": w(H),
          "enc_p.emb_pitch.weight": w(256, H), "enc_p.proj.weight": w(2 * H, H, 1), "enc_p.proj.bias": w(2 * H)}
    for i in range(V6.N_LAYERS):
        a = f"enc_p.encoder.attn_layers.{i}"
        for n in "qkvo":
            sd[f"{a}.conv_{n}.weight"], sd[f"{a}.conv_{n}.bias"] = w(H, H, 1), w(H)
        sd[f"{a}.emb_rel_k"], sd[f"{a}.emb_rel_v"] = w(1, 21, H // 2), w(1, 21, H // 2)
        for j in (1, 2):
            sd[f"enc_p.encoder.norm_layers_{j}.{i}.gamma"] = torch.ones(H)
            sd[f"enc_p.encoder.norm_layers_{j}.{i}.beta"] = torch.zeros(H)
        f = f"enc_p.encoder.ffn_layers.{i}"
        sd[f"{f}.conv_1.weight"], sd[f"{f}.conv_1.bias"] = w(F, H, K), w(F)
        sd[f"{f}.conv_2.weight"], sd[f"{f}.conv_2.bias"] = w(H, F, K), w(H)
    for j in range(V6.N_FLOWS):
        p = f"flow.flows.{2 * j}"
        sd[f"{p}.pre.weight"], sd[f"{p}.pre.bias"] = w(H, H // 2, 1), w(H)
        sd[f"{p}.post.weight"], sd[f"{p}.post.bias"] = w(H // 2, H, 1, scale=0.0), w(H // 2, scale=0.0)
        sd[f"{p}.enc.cond_layer.weight"], sd[f"{p}.enc.cond_layer.bias"] = w(2 * H * 3, 256, 1), w(2 * H * 3)
        for i in range(3):
            sd[f"{p}.enc.in_layers.{i}.weight"], sd[f"{p}.enc.in_layers.{i}.bias"] = w(2 * H, H, 5), w(2 * H)
            rs = 2 * H if i < 2 else H
            sd[f"{p}.enc.res_skip_layers.{i}.weight"], sd[f"{p}.enc.res_skip_layers.{i}.bias"] = w(rs, H, 1), w(rs)
    c = V6.UP_INIT
    sd["dec.conv_pre.weight"], sd["dec.conv_pre.bias"] = w(c, V6.INTER, 7), w(c)
    sd["dec.cond.weight"], sd["dec.cond.bias"] = w(c, 256, 1), w(c)
    sd["dec.m_source.l_linear.weight"], sd["dec.m_source.l_linear.bias"] = w(1, 1), w(1)
    for si, (u, k) in enumerate(zip(V6.UPS, V6.UP_KERNELS)):
        cin, cout = c // 2 ** si, c // 2 ** (si + 1)
        sd[f"dec.ups.{si}.weight"], sd[f"dec.ups.{si}.bias"] = w(cin, cout, k), w(cout)
        ns = V6.NOISE_STRIDES[si]
        sd[f"dec.noise_convs.{si}.weight"] = w(cout, 1, 2 * ns if ns > 1 else 1)
        sd[f"dec.noise_convs.{si}.bias"] = w(cout)
        for bi, rk in enumerate(V6.RB_KERNELS):
            rp = f"dec.resblocks.{si * 3 + bi}"
            for di in range(3):
                for cv in ("convs1", "convs2"):
                    sd[f"{rp}.{cv}.{di}.weight"], sd[f"{rp}.{cv}.{di}.bias"] = w(cout, cout, rk), w(cout)
    sd["dec.conv_post.weight"] = w(1, c // 16, 7)
    return sd


@pytest.fixture(scope="module")
def v6_state():
    pytest.importorskip("mlx.core")
    return _fake_v6_state()


def test_g_override_equals_sid_fold_and_mean_g(v6_state) -> None:
    from neon_vc import mvc_v6_vits48_mlx as V6

    p_sid, _, info = V6.extract_params(v6_state, sid=2, dec_dtype="float32")
    g2 = v6_state["emb_g.weight"][2].double().numpy()
    p_ovr, _, info2 = V6.extract_params(v6_state, g_override=g2, dec_dtype="float32")
    assert info == info2 == {"consumed": len(v6_state), "ignored": 0, "total": len(v6_state)}  # legacy info contract
    for a, b in ((p_sid["dec"]["pre_b"], p_ovr["dec"]["pre_b"]),
                 (p_sid["front"]["flows"][0]["in_b"][1], p_ovr["front"]["flows"][0]["in_b"][1])):
        np.testing.assert_array_equal(np.array(a), np.array(b))
    mean_g = v6_state["emb_g.weight"].double().mean(0).numpy()
    p_mean, _, _ = V6.extract_params(v6_state, g_override=mean_g, dec_dtype="float32")
    sd = {k: v.double().numpy() for k, v in v6_state.items()}
    want = sd["dec.conv_pre.bias"] + sd["dec.cond.weight"][:, :, 0] @ mean_g + sd["dec.cond.bias"]
    np.testing.assert_allclose(np.array(p_mean["dec"]["pre_b"]), want.astype(np.float32), atol=1e-6)
    with pytest.raises(ValueError, match="g_override"):
        V6.extract_params(v6_state, g_override=np.zeros(10))


def test_module_prefix_is_stripped(v6_state) -> None:
    from neon_vc import mvc_v6_vits48_mlx as V6

    wrapped = {"module." + k: v for k, v in v6_state.items()}
    wrapped = {("_orig_mod." + k if i % 2 else k): v for i, (k, v) in enumerate(wrapped.items())}
    _, _, info = V6.extract_params(wrapped)
    assert info["consumed"] == len(v6_state)


def test_z_scale_parameterization_offline_and_streaming(v6_state) -> None:
    from neon_vc import mvc_v6_vits48_mlx as V6

    T = 40
    rng = np.random.default_rng(13)
    ph = rng.standard_normal((T, 768)).astype(np.float32)
    f0 = np.full(T, 200.0, np.float32)
    uv = np.ones(T, np.float32)
    m_def = V6.MVCV6Vits48MLX(v6_state, dtype="float32", compile_model=False)
    m_35 = V6.MVCV6Vits48MLX(v6_state, dtype="float32", compile_model=False, z_scale=0.35)
    assert m_def.z_scale == V6.Z_SCALE == 0.66666
    y_def = np.array(m_def.forward(ph, f0, uv))
    y_35 = np.array(m_35.forward(ph, f0, uv))
    np.testing.assert_array_equal(y_35, np.array(m_def.forward(ph, f0, uv, z_scale=0.35)))
    assert float(np.abs(y_def - y_35).mean()) > 0
    zero = np.array(m_def.forward(ph, f0, uv, noise=np.zeros((T, 192), np.float32)))
    np.testing.assert_allclose(np.array(m_def.forward(ph, f0, uv, noise=np.zeros((T, 192), np.float32), z_scale=0.35)),
                               zero, atol=1e-6)  # z_scale only scales the latent noise
    outs = {}
    for zs in (0.35, 0.66666):
        m_def.reset()
        outs[zs] = np.concatenate([np.array(m_def.step(ph[i:i + 6], f0[i:i + 6], uv[i:i + 6], lookahead_frames=4,
                                                       z_scale=zs))[0] for i in range(0, T - 6, 2)])
    assert np.isfinite(outs[0.35]).all() and float(np.abs(outs[0.35] - outs[0.66666]).mean()) > 0


def test_export_validation_g_vec_and_roundtrip(v6_state, tmp_path) -> None:
    pytest.importorskip("mlx.core")
    sys.path.insert(0, str(TRAINING_DIR / "scripts"))
    import export_safetensors as E

    from neon_vc import mvc_v6_safetensors as VS
    from neon_vc import mvc_v6_vits48_mlx as V6

    ck = tmp_path / "g.pt"
    torch.save({"model": {"module." + k: v for k, v in v6_state.items()}}, ck)
    g = np.random.default_rng(14).standard_normal(256)
    gp = tmp_path / "g.npy"
    np.save(gp, g)
    out = tmp_path / "out.safetensors"
    info = E.export_v6_vits48(ck, out, g_override=E.load_g_vector(gp))
    assert info["g_source"] == "override"
    t = V6.mx.load(str(out))
    VS.validate_v6_tensors(t)
    bad = dict(t)
    bad["dec.pre_b"] = bad["dec.pre_b"][:-1]
    with pytest.raises(ValueError, match="dec.pre_b"):
        VS.validate_v6_tensors(bad)
    np.save(tmp_path / "bad.npy", np.zeros(255))
    with pytest.raises(ValueError, match="256"):
        E.load_g_vector(tmp_path / "bad.npy")
    T = 30
    rng = np.random.default_rng(15)
    ph, f0, uv = rng.standard_normal((T, 768)).astype(np.float32), np.full(T, 180.0, np.float32), np.ones(T, np.float32)
    ref = V6.MVCV6Vits48MLX(v6_state, g_override=g, mrf_modes=VS.EXPORT_MRF_MODES, compile_model=False)
    got = VS.load_v6_safetensors(str(out), compile_model=False)
    np.testing.assert_allclose(np.array(got.forward(ph, f0, uv, z_scale=0.35)),
                               np.array(ref.forward(ph, f0, uv, z_scale=0.35)), atol=1e-5)


# --------------------------------------------------------------------------------------------- CLIs


def test_curation_cli_fails_closed_without_gates(tmp_path) -> None:
    man = tmp_path / "m.jsonl"
    man.write_text("")
    r = subprocess.run([sys.executable, str(TRAINING_DIR / "scripts" / "curate_base48k_jp.py"), "--manifest", str(man),
                        "--rmvpe-ckpt", str(man), "--out-dir", str(tmp_path / "o"), "--device", "cpu"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "fail-closed" in (r.stderr + r.stdout)


@needs_applio
def test_trainer_smoke_cli(tmp_path) -> None:
    r = subprocess.run([sys.executable, str(TRAINING_DIR / "scripts" / "train_mvc_v6_base_jp.py"), "--smoke-test",
                        "--applio-root", APPLIO_ROOT, "--out-dir", str(tmp_path), "--device", "cpu"],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (tmp_path / "mvc_v6_base_jp_48k_multispeaker_ema.pt").is_file()
    ck = torch.load(tmp_path / "mvc_v6_base_jp_48k_multispeaker_ema.pt", map_location="cpu", weights_only=False)
    assert not any(k.startswith("module.") for k in ck["model"])


# ============================================================================================= review regressions


def _write(path: Path, x: np.ndarray, subtype: str = "PCM_16", sr: int = 48000) -> Path:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(x, np.float32), sr, subtype=subtype)
    return path


# ---- C1: fail-closed holdouts


def test_c1_holdouts_fail_closed_and_purity_derived_from_checks(tmp_path) -> None:
    from neon_vc import base48k_curation as C

    emb = S._unverified_embed

    def to16(x, sr):
        return A.resample_linear_swift(x, sr, 16000)

    good = tmp_path / "zz"
    _write(good / "a.wav", synth_voice(120, 150.0, 800.0, np.random.default_rng(0)))
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "notes.txt").write_text("no wavs")
    with pytest.raises(RuntimeError, match="does not exist"):
        C.load_holdouts({"zhezhi_48k": str(tmp_path / "missing"), "eval_inputs": str(good)}, emb, to16, required=True)
    with pytest.raises(RuntimeError, match="0 .wav"):
        C.load_holdouts({"zhezhi_48k": str(good), "eval_inputs": str(empty)}, emb, to16, required=True)
    with pytest.raises(RuntimeError, match="< 5"):
        C.load_holdouts({"zhezhi_48k": str(good), "eval_inputs": str(good)}, emb, to16, required=True,
                        min_clips={"eval_inputs": 5})
    with pytest.raises(RuntimeError, match="non-finite / zero"):
        C.load_holdouts({"zhezhi_48k": str(good), "eval_inputs": str(good)}, lambda w: np.zeros(8), to16, required=True)
    embs, hashes, checks = C.load_holdouts({"zhezhi_48k": str(good), "eval_inputs": str(good)}, emb, to16, required=True)
    assert all(c["ok"] for c in checks.values()) and len(hashes) == 2 and embs["zhezhi_48k"].shape[0] == 1
    # a nonexistent holdout can never be silently skipped by leakage_check
    with pytest.raises(ValueError, match="required holdout"):
        S.leakage_check("x", np.ones((3, 8)), {"zhezhi_48k": embs["zhezhi_48k"]}, required=C.HOLDOUT_NAMES)
    # purity_verified derives from completed checks only
    gates = {"meets_targets": True, "complete": True, "speaker": {"meets_targets": True}}
    ok = C.purity_verified(False, "speechbrain-ecapa:x", gates, checks, {"spk": list(C.HOLDOUT_NAMES)})
    assert ok["purity_verified"] and not ok["unverified_reasons"]
    _, _, partial = C.load_holdouts({"zhezhi_48k": str(good), "eval_inputs": str(empty)}, emb, to16, required=False)
    bad = C.purity_verified(False, "speechbrain-ecapa:x", gates, partial, {"spk": ["zhezhi_48k"]})
    assert not bad["purity_verified"] and "holdout_unchecked:eval_inputs" in bad["unverified_reasons"]
    assert not C.purity_verified(False, "e", {**gates, "complete": False}, checks, {})["purity_verified"]


# ---- C2: candidate-path vs holdout-path canonical hash


def test_c2_candidate_and_holdout_paths_hash_identically(tmp_path) -> None:
    import soundfile as sf

    from neon_vc import base48k_curation as C

    rng = np.random.default_rng(21)
    rec = _write(tmp_path / "orig.wav", 0.7 * synth_voice(260, 140.0, 900.0, rng))
    x, _ = sf.read(str(rec), dtype="float32")
    holdout = _write(tmp_path / "holdout" / "001.wav", x)  # benchmark copy: plain 16-bit WAV
    variant = np.concatenate([np.zeros(7777), 0.43 * x, np.zeros(12345)]) + 0.031  # gain + padding + DC offset
    cand = _write(tmp_path / "corpus" / "c.flac", variant, subtype="PCM_24")  # container change
    hold_hashes, _, _ = C.holdout_hashes_for(holdout)
    job = {"uid": "u0", "clip_id": "c", "spk": "s", "path": str(cand), "cond": vars(A.ConditionConfig())}
    r = C.stage1a_one(job)
    assert r["canon_sha256"] in hold_hashes
    assert r["raw_sha256"] not in hold_hashes  # different bytes: only the canonical hash can catch it
    other = _write(tmp_path / "corpus" / "d.wav", 0.7 * synth_voice(260, 141.0, 900.0, rng))
    assert C.stage1a_one({**job, "path": str(other)})["canon_sha256"] not in hold_hashes


# ---- C3: manifest clip ids


def test_c3_manifest_rejects_duplicate_and_empty_clip_ids(tmp_path) -> None:
    import json as _json

    from neon_vc import base48k_curation as C

    def man(rows):
        p = tmp_path / "m.jsonl"
        p.write_text("\n".join(_json.dumps(r) for r in rows) + "\n")
        return p

    base = {"path": "a.wav", "speaker": "s", "orig_sr": 48000}
    with pytest.raises(ValueError, match="duplicate"):
        C.load_manifest_jobs(man([{**base, "clip_id": "x"}, {**base, "clip_id": "x", "orig_sr": 44100}]),
                             tmp_path, "path", "speaker", {})
    for bad in (None, "", "   "):
        with pytest.raises(ValueError, match="null / empty"):
            C.load_manifest_jobs(man([{**base, "clip_id": "ok"}, {**base, "clip_id": bad}]), tmp_path, "path",
                                 "speaker", {})
    with pytest.raises(ValueError, match="null / empty"):
        C.load_manifest_jobs(man([base]), tmp_path, "path", "speaker", {})
    jobs = C.load_manifest_jobs(man([{**base, "clip_id": "a"}, {**base, "clip_id": "b"}]), tmp_path, "path",
                                "speaker", {})
    assert [j["clip_id"] for j in jobs] == ["a", "b"] and len({j["uid"] for j in jobs}) == 2


# ---- PCM-shard manifest (manifest_game48.jsonl)


def _pcm_shard_corpus(tmp_path: Path, n_spk: int = 4, per_spk: int = 5):
    """Tiny ``<shard>.pcm`` files + 6-element list manifest (mixed 44.1 / 48 kHz rows)."""
    import hashlib
    import json as _json

    rng = np.random.default_rng(7)
    root = tmp_path / "pcm"
    root.mkdir()
    rows, shard_bytes = [], {}
    for s in range(n_spk):
        shard, buf, off = f"game-{s % 2}", shard_bytes.setdefault(f"game-{s % 2}", bytearray()), None
        for c in range(per_spk):
            x = 0.7 * synth_voice(150 + 10 * c, 110.0 + 70.0 * s, 700.0 + 200.0 * s, rng)
            raw = np.round(x * 32767).astype("<i2").tobytes()
            off = len(buf) // 2
            buf += raw
            osr = 44100 if c == per_spk - 1 else 48000
            rows.append([shard, off, len(x), f"game-spk{s}", hashlib.sha256(raw).hexdigest(), osr])
    for k, b in shard_bytes.items():
        (root / f"{k}.pcm").write_bytes(bytes(b))
    man = tmp_path / "manifest_game48.jsonl"
    man.write_text("\n".join(_json.dumps(r) for r in rows) + "\n")
    return root, man, rows


def test_pcm_shard_manifest_loading_and_reads(tmp_path) -> None:
    import json as _json

    from neon_vc import base48k_curation as C

    root, man, rows = _pcm_shard_corpus(tmp_path)
    jobs = C.load_manifest_jobs(man, root, "path", "speaker", {})
    assert len(jobs) == sum(r[5] == 48000 for r in rows) and all(j["path"].endswith(".pcm") for j in jobs)
    assert len({j["clip_id"] for j in jobs}) == len(jobs) and jobs[0]["clip_id"].count(":") == 3
    raw, x, sr = C.read_clip_raw_and_mono(jobs[0])
    assert sr == 48000 and len(raw) == 2 * len(x) == 2 * jobs[0]["pcm_length"] and np.abs(x).max() <= 1.0
    rec = C.stage1a_one({**jobs[0], "cond": vars(A.ConditionConfig())})
    assert rec["pcm_offset"] == jobs[0]["pcm_offset"] and "raw_sha256" in rec
    dup = tmp_path / "dup.jsonl"
    dup.write_text("\n".join(_json.dumps(r) for r in [rows[0], rows[1], rows[0]]) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        C.load_manifest_jobs(dup, root, "path", "speaker", {})
    bad = tmp_path / "bad.jsonl"
    bad.write_text(_json.dumps(["", 0, 10, "s", "h", 48000]) + "\n")
    with pytest.raises(ValueError, match="null / empty"):
        C.load_manifest_jobs(bad, root, "path", "speaker", {})


def test_pcm_shard_manifest_curation_and_roc_calibration_end_to_end(tmp_path) -> None:
    import json as _json

    root, man, rows = _pcm_shard_corpus(tmp_path)
    script = str(TRAINING_DIR / "scripts" / "curate_base48k_jp.py")
    # --calibrate-roc --positives-manifest (smoke flags: tiny synthetic cohort cannot meet production targets)
    cal = tmp_path / "gates.json"
    r = subprocess.run([sys.executable, script, "--calibrate-roc", "--positives-manifest", str(man), "--audio-root",
                        str(root), "--out-dir", str(tmp_path / "cal"), "--calibration-out", str(cal), "--max-positives",
                        "8", "--max-scan", "100", "--max-positives-per-speaker", "2", "--min-per-class", "1",
                        "--no-codec-negatives", "--allow-incomplete-calibration-for-smoke-test", "--device", "cpu"],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode in (0, 2), r.stderr[-2000:]
    g = _json.loads(cal.read_text())
    assert g["positives"] and all("#" in p["path"] and p["path"].count(".pcm") == 1 for p in g["positives"])
    assert len({p["speaker"] for p in g["positives"]}) > 1
    # Stage 1A -> 1B -> split -> pack on the PCM-shard manifest
    from neon_vc.mvc_rmvpe_student import RMVPEStudent
    torch.manual_seed(0)
    stu = RMVPEStudent(width=32, blocks=2)
    ck = tmp_path / "rmvpe.pt"
    torch.save({"config": stu.cfg, "model": stu.state_dict()}, ck)
    out = tmp_path / "curated"
    r = subprocess.run([sys.executable, script, "--manifest", str(man), "--audio-root", str(root), "--rmvpe-ckpt", str(ck),
                        "--out-dir", str(out), "--device", "cpu", "--workers", "1", "--embedder", "unverified-smoke-test",
                        "--allow-unverified-purity-for-smoke-test", "--min-voiced-ratio", "0.0", "--n-shards", "2",
                        "--min-unseen-sec", "1", "--min-source-clips", "1", "--n-enroll-clips", "1", "--n-ref-clips", "1",
                        "--min-train-sec", "1", "--min-train-clips", "1", "--n-val-seen-speakers", "1"],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    assert "[stage1a]" in r.stdout and "[stage1b]" in r.stdout
    rep = _json.loads((out / "curation_report.json").read_text())
    assert rep["n_manifest_48k"] == sum(x[5] == 48000 for x in rows) and rep["purity_verified"] is False
    assert (out / "data_shards" / "speakers.json").is_file()


def test_stage1_cache_save_and_reload_reproduces_curation(tmp_path, monkeypatch, capsys) -> None:
    import json as _json

    monkeypatch.syspath_prepend(str(TRAINING_DIR / "scripts"))
    import curate_base48k_jp as CJ
    from neon_vc import base48k_curation as C
    from neon_vc import base48k_frontend as F
    from neon_vc.mvc_rmvpe_student import RMVPEStudent

    root, man, _ = _pcm_shard_corpus(tmp_path)
    torch.manual_seed(0)
    stu = RMVPEStudent(width=32, blocks=2)
    ck = tmp_path / "rmvpe.pt"
    torch.save({"config": stu.cfg, "model": stu.state_dict()}, ck)
    calls = {"1a": 0, "1b": 0}
    real_1a, real_1b = C.run_stage1a, CJ.run_stage1b

    def count_1a(*a, **k):
        calls["1a"] += 1
        return real_1a(*a, **k)

    def count_1b(*a, **k):
        calls["1b"] += 1
        return real_1b(*a, **k)

    # the synthetic corpus has no 16-20 kHz energy and a random RMVPE is never voiced: make the gates / pitch neutral
    # so that clips actually survive to the split + pack stage
    monkeypatch.setattr(C, "run_stage1a", count_1a)
    monkeypatch.setattr(CJ, "run_stage1b", count_1b)
    monkeypatch.setattr(C, "apply_spectral_gate", lambda recs, gates: {"neutral": True})
    monkeypatch.setattr(F, "rmvpe_full_utterance", lambda p, w16, lookahead_ms=20: [
        np.stack([np.full(len(w) // 160 + 1, 150.0 + 40.0 * i, np.float32), np.ones(len(w) // 160 + 1, np.float32)], 1)
        for i, w in enumerate(w16)])
    cache = tmp_path / "cache" / "stage1.pkl"
    common = ["--manifest", str(man), "--audio-root", str(root), "--device", "cpu", "--workers", "1",
              "--embedder", "unverified-smoke-test", "--allow-unverified-purity-for-smoke-test",
              "--min-voiced-ratio", "0.0", "--n-shards", "2", "--min-unseen-sec", "1", "--min-source-clips", "1",
              "--n-enroll-clips", "1", "--n-ref-clips", "1", "--min-train-sec", "1", "--min-train-clips", "1",
              "--n-val-seen-speakers", "1", "--stage1-cache", str(cache)]
    out1, out2 = tmp_path / "o1", tmp_path / "o2"
    assert CJ.main([*common, "--out-dir", str(out1), "--rmvpe-ckpt", str(ck)]) == 0
    s1 = capsys.readouterr().out
    assert calls == {"1a": 1, "1b": 1} and "[stage1-cache] saved" in s1 and "[split] F0 bin" in s1
    assert cache.is_file() and not cache.with_name(cache.name + ".tmp").exists()
    rep1 = _json.loads((out1 / "curation_report.json").read_text())
    assert rep1["packed"]["rows"], "synthetic corpus must reach the pack stage"
    # reload: no checkpoint needed, Stage 1A / 1B are NOT re-run, outputs are identical
    assert CJ.main([*common, "--out-dir", str(out2)]) == 0
    assert calls == {"1a": 1, "1b": 1} and "[stage1-cache] loaded" in capsys.readouterr().out
    assert (out1 / "curation_report.json").read_text() == (out2 / "curation_report.json").read_text()
    for name in ("speakers.json", *(f"{n.replace('_48k', '')}_index.jsonl" for n in S.SPLITS)):
        assert (out1 / "data_shards" / name).read_bytes() == (out2 / "data_shards" / name).read_bytes(), name
    for shard in sorted((out1 / "data_shards").glob("*.bin")) + sorted((out1 / "data_shards").glob("*.npy")):
        assert shard.read_bytes() == (out2 / "data_shards" / shard.name).read_bytes(), shard.name
    # a cache computed under different inputs is refused (fail-closed), never silently reused
    with pytest.raises(SystemExit, match="norm_mode"):
        CJ.main([*common, "--out-dir", str(tmp_path / "o3"), "--norm-mode", "active_rms"])
    assert CJ.build_args([*common, "--out-dir", "x"]).allow_short_bins is False
    assert S.SplitConfig().allow_short_bins is False  # default stays fail-closed


# ---- M1: sub-cluster / residual leakage


def test_m1_small_contaminated_subgroup_is_caught_via_sub_labels() -> None:
    rng = np.random.default_rng(31)
    a, z = rng.standard_normal(32), rng.standard_normal(32)
    E = np.concatenate([_clusters(rng, [a], 97, 0.1), _clusters(rng, [z], 3, 0.05)])
    hold = {"zhezhi_48k": _clusters(rng, [z], 10, 0.05), "eval_inputs": _clusters(rng, [rng.standard_normal(32)], 5)}
    plain = S.leakage_check("pack-a", E, hold, max_clip_frac=0.05)
    assert not plain["leak"]  # 3 % of clips and a clean centroid hide the subgroup
    rep = S.audit_speaker(E, 600.0, S.PurityConfig())
    assert rep["labels"].shape == (100,)
    lk = S.leakage_check("pack-a", E, hold, sub_labels=rep["labels"], residual_mask=rep["residual_mask"],
                         required=("zhezhi_48k", "eval_inputs"))
    assert lk["leak"] and any(r.startswith("subcluster") for r in lk["reasons"])
    assert set(lk["checked"]) == {"zhezhi_48k", "eval_inputs"}


def test_m1_large_bucket_residuals_form_their_own_cluster() -> None:
    rng = np.random.default_rng(32)
    a, rare = rng.standard_normal(32), rng.standard_normal(32)
    E = np.concatenate([_clusters(rng, [a], 290, 0.1), _clusters(rng, [rare], 10, 0.05)])
    hits = 0
    for seed in range(5):  # max_n=40: the 10 rare clips are mostly absent from the clustered subsample
        labels, resid = S.cluster_with_residuals(E, 0.25, max_n=40, seed=seed)
        rare_lab = labels[290:]
        assert labels.shape == (300,)
        if len(set(rare_lab.tolist())) == 1 and not set(rare_lab.tolist()) & set(labels[:290].tolist()):
            hits += 1
    assert hits == 5


# ---- M2: speaker-level spectral rejection before clip rejection


def test_m2_speaker_median_rejection_uses_all_eligible_clips() -> None:
    from neon_vc import base48k_curation as C

    gates = A.default_gates_for_smoke_test()  # r_16_20_db >= -45 (clip and speaker)

    def rec(spk, v):
        return {"ok": True, "spk": spk, "feat": {"status": "ok", "r_16_20_db": v}}

    recs = [rec("bad", -60.0), rec("bad", -60.0), rec("bad", -10.0), rec("good", -10.0), rec("good", -50.0),
            rec("good", -12.0)]
    rep = C.apply_spectral_gate(recs, gates)
    assert all(not r["ok"] and r["reason"].startswith("spectral_speaker") for r in recs[:3])
    assert recs[3]["ok"] and recs[5]["ok"] and recs[4]["reason"].startswith("spectral_clip")
    assert rep["speakers_rejected"] == 1


# ---- M3: F0-stratified calibration with codec cohorts


def _lowpass_codec(x, codec, br):
    return A.down_up(x, {"opus": 24000, "mp3": 32000, "m4a": 32000}[codec])


def test_m3_calibration_group_budgets_sfm_16_20_and_fail_closed_cohorts() -> None:
    from neon_vc import base48k_curation as C

    rng = np.random.default_rng(41)
    pos = []
    for gi, f0 in enumerate((110.0, 170.0, 230.0, 300.0)):
        for k in range(3):
            pos.append({"y": synth_voice(220, f0 * (1 + 0.02 * k), 800.0 + 150 * k, rng), "group": C.F0_GROUPS[gi],
                        "speaker": f"g{gi}s{k}", "path": f"g{gi}/{k}.wav"})
    assert np.isfinite(A.spectral_features(pos[0]["y"])["sfm_voiced_16_20"])
    full = C.calibrate_from_positives(pos, True, 0.03, 3, 0.05, codec_fn=_lowpass_codec)
    assert full["complete"] and full["meets_targets"], full["failures"]
    assert set(C.required_negative_classes(True)) <= set(full["report"])
    assert full["low_f0_male_false_rejection"] == 0.0 and full["speaker"]["meets_targets"]
    assert all(v["false_rejection"] == 0.0 for v in full["report"]["positives"]["by_group"].values())
    broken = C.calibrate_from_positives(pos, True, 0.03, 3, 0.05, codec_fn=lambda x, c, b: None)
    assert not broken["meets_targets"] and not broken["complete"]
    assert any(f.startswith("negative_generation_failed") for f in broken["failures"])
    no_low = C.calibrate_from_positives([p for p in pos if p["group"] != C.F0_GROUPS[0]], True, 0.03, 3, 0.05,
                                        codec_fn=_lowpass_codec)
    assert not no_low["meets_targets"] and any(f.startswith("missing_group:f0bin0") for f in no_low["failures"])
    with pytest.raises(SystemExit, match="fail-closed"):
        C.check_production_gates({**no_low, "version": A.GATES_VERSION})
    with pytest.raises(SystemExit, match="predates"):
        C.check_production_gates({"meets_targets": True})


def test_m3_group_specific_threshold_protects_low_f0_group() -> None:
    feats = [{"status": "ok", "r_16_20_db": v} for v in [-20.0] * 200 + [-38.0, -36.0, -37.0]]
    groups = ["hi"] * 200 + ["low"] * 3
    neg = {"down_up_16k": [{"status": "ok", "r_16_20_db": -70.0}] * 10}
    g = A.calibrate_gates(feats, neg, max_frr=0.03, pos_groups=groups, max_group_frr=0.05)
    assert g["report"]["positives"]["by_group"]["low"]["false_rejection"] == 0.0 and g["meets_targets"]
    pooled = A.calibrate_gates(feats, neg, max_frr=0.03)  # pooled budget would reject every low-F0 positive
    assert pooled["features"]["r_16_20_db"]["threshold"] > g["features"]["r_16_20_db"]["threshold"]
    strict = A.calibrate_gates(feats, neg, max_frr=0.03, pos_groups=groups, max_group_frr=0.0)
    assert strict["meets_targets"]  # group threshold keeps the low group at 0 % false rejection


# ---- M4: role-eligible split cardinalities, val_seen replenishment, cross-split identity


def _split_population(rng, n=72, big=(0, 4, 8, 12, 3, 7, 11, 15)):  # 4 big speakers in the lowest + highest bin
    speakers, clips, cents, embs = [], {}, {}, {}
    for i in range(n):
        f0 = [100.0, 170.0, 230.0, 300.0][i % 4]
        nc = 240 if i in big else int(rng.integers(42, 60))
        spk = f"s{i:03d}"
        dur = 3.0 if i % 9 == 5 else 15.0  # some speakers fail the post-removal duration check
        clips[spk] = [{"clip_id": f"{spk}_{k:03d}", "dur_s": dur} for k in range(nc)]
        speakers.append({"spk": spk, "dur_s": dur * nc, "n_clips": nc, "f0_med_hz": f0})
        cents[spk] = rng.standard_normal(32)
        embs[spk] = cents[spk] + 0.05 * rng.standard_normal((nc, 32))
    return speakers, clips, cents, embs


def test_m4_split_reserves_role_budgets_and_replenishes_val_seen() -> None:
    rng = np.random.default_rng(51)
    speakers, clips, cents, embs = _split_population(rng)
    cfg = S.SplitConfig(n_gate_per_bin=2, n_dev_per_bin=2, n_source=4, n_val_seen_speakers=20, min_unseen_sec=600.0)
    sp = S.make_splits(speakers, clips, cfg, centroids=cents, clip_embs=embs)
    roles, cr = sp["roles"], sp["clip_roles"]
    enroll = [s for s, r in roles.items() if r == "enroll"]
    assert len(enroll) == 2 * 2 * cfg.n_enroll_per_side  # 2 splits x (low + high bin) x 2
    for s in enroll:
        mine = [cr[c["clip_id"]] for c in clips[s]]
        assert mine.count("ref_eval") == 32 and mine.count("enroll") == 200
    for s in (s for s, r in roles.items() if r == "source"):
        assert [cr[c["clip_id"]] for c in clips[s]].count("source") == 16
    assert sp["report"]["n_val_seen_clips"] == 20 * cfg.val_seen_clips and sp["report"]["val_seen_replenished"] > 0
    for spk in {c.rsplit("_", 1)[0] for c in sp["val_seen_clips"]}:
        kept = [c for c in clips[spk] if c["clip_id"] not in sp["val_seen_clips"]]
        assert sp["assign"][spk] == "train_48k" and sum(c["dur_s"] for c in kept) >= 300.0 and len(kept) >= 40
    with pytest.raises(RuntimeError, match="enroll-eligible"):
        small = [dict(s, n_clips=min(s["n_clips"], 100)) for s in speakers]
        S.make_splits(small, clips, cfg)


def test_m4_cross_split_shared_voice_actor_is_excluded() -> None:
    rng = np.random.default_rng(52)
    speakers, clips, cents, embs = _split_population(rng)
    cfg = S.SplitConfig(n_gate_per_bin=2, n_dev_per_bin=2, n_source=4, n_val_seen_speakers=10)
    first = S.make_splits(speakers, clips, cfg, centroids=cents, clip_embs=embs)
    dev = sorted(s for s, v in first["assign"].items() if v == "val_dev_unseen_48k" and first["roles"][s] != "enroll")
    train = sorted(s for s, v in first["assign"].items() if v == "train_48k")
    cents2 = dict(cents, **{train[0]: cents[dev[0]] + 0.01})  # same physical voice under another ID
    xs = S.cross_split_identity_check(first["assign"], cents2, embs, tau=0.7)
    assert dev[0] in xs["flagged"] and xs["violations"]
    sp = S.make_splits(speakers, clips, cfg, centroids=cents2, clip_embs=embs)
    assert dev[0] not in sp["assign"] or sp["assign"][dev[0]] == "train_48k"
    assert dev[0] in sp["report"]["shared_identity_speakers"]
    assert not sp["report"]["cross_split"]["flagged"]


# ---- M5: deterministic resume + speaker-table validation


def test_m5_sampler_resume_is_bit_exact_and_worker_count_invariant(tmp_path) -> None:
    from neon_vc.base48k_data import make_train_loader

    d = make_synthetic_dataset(tmp_path, n_spk=3, clips_per_spk=3, seed=0)
    rows = read_index(d / "train_index.jsonl")

    def batches(start, n, workers):
        ds = SegmentSampler(d, rows, 3, base_seed=7, rank=1, batch_size=2, start_batch=start)
        it = iter(make_train_loader(ds, 2, workers, seed=7, rank=1))
        return [next(it) for _ in range(n)]

    torch.manual_seed(123)
    before = torch.get_rng_state()
    full = batches(0, 6, 0)
    assert torch.equal(before, torch.get_rng_state())  # loader setup / iteration never touches the global RNG
    resumed = batches(3, 3, 0)
    multi = batches(0, 6, 2)
    for a, b in zip(full[3:], resumed):
        assert a["clip_id"] == b["clip_id"] and torch.equal(a["w48"], b["w48"]) and torch.equal(a["draw"], b["draw"])
    for a, b in zip(full, multi):
        assert a["clip_id"] == b["clip_id"] and torch.equal(a["st"], b["st"])
    assert [int(b["draw"][0]) for b in full] == [0, 2, 4, 6, 8, 10]
    r0 = [SegmentSampler(d, rows, 3, base_seed=7, rank=0).item(i, ShardStore(d))["st"] for i in range(8)]
    r1 = [SegmentSampler(d, rows, 3, base_seed=7, rank=1).item(i, ShardStore(d))["st"] for i in range(8)]
    assert r0 != r1  # rank-unique streams


def test_m5_resume_rejects_speaker_table_and_trajectory_changes(tmp_path) -> None:
    from neon_vc import base48k_trainer_state as TS
    from neon_vc.base48k_data import dataset_fingerprint, load_speakers, speaker_table

    d = make_synthetic_dataset(tmp_path, n_spk=3, clips_per_spk=3, seed=0)
    tbl = speaker_table(load_speakers(d))
    meta = TS.resume_meta(tbl, dataset_fingerprint(d), 4, 16, 2026)
    assert TS.check_resume(meta, dict(meta)) == []
    swapped = [[0, tbl[1][1]], [1, tbl[0][1]], tbl[2]]
    with pytest.raises(TS.ResumeMismatch, match="speaker table"):
        TS.check_resume(meta, TS.resume_meta(swapped, meta["dataset_fingerprint"], 4, 16, 2026))
    with pytest.raises(TS.ResumeMismatch, match="speaker table"):
        TS.check_resume(meta, TS.resume_meta(swapped, meta["dataset_fingerprint"], 4, 16, 2026),
                        allow_new_trajectory=True)
    for change in ({"world": 8}, {"dataset_fingerprint": "x"}, {"batch_size": 8}):
        with pytest.raises(TS.ResumeMismatch, match="allow-new-trajectory"):
            TS.check_resume(meta, {**meta, **change})
        assert TS.check_resume(meta, {**meta, **change}, allow_new_trajectory=True)
    with pytest.raises(TS.ResumeMismatch, match="no resume metadata"):
        TS.check_resume(None, meta)


def test_m5_minor_nonfinite_counted_once_per_iteration() -> None:
    from neon_vc.base48k_trainer_state import NonFiniteTracker

    t = NonFiniteTracker(3)
    t.record(False, False)  # one bad GAN batch = ONE failed iteration
    t.record(True, False)
    assert t.state_dict() == {"failed_steps": 2, "d_failures": 1, "g_failures": 2} and not t.exhausted
    t2 = NonFiniteTracker(3)
    t2.load_state_dict(t.state_dict())
    t2.record(False, True)
    assert t2.exhausted


# ---- M7: engine-equivalent streaming


class _FakeV6:
    """Records committed frames; output frame value = global frame index + 1 (ordering / length check)."""

    def __init__(self):
        self.committed = 0  # survives reset(): total frames synthesised by step()
        self.reset()

    def reset(self):
        self.t = 0

    def step(self, ph, f0, uv, lookahead_frames=0, **kw):
        fresh = ph.shape[0] - lookahead_frames
        assert fresh >= 1 and f0.shape[0] == ph.shape[0]
        y = np.repeat(np.arange(self.t, self.t + fresh, dtype=np.float32) + 1.0, 480) * 1e-3
        self.t += fresh
        self.committed += fresh
        return y[None]

    def forward(self, ph, f0, uv, **kw):
        return (np.repeat(np.arange(ph.shape[0], dtype=np.float32) + 1.0, 480) * 1e-3)[None]


def _tiny_students():
    from neon_vc.mvc_rmvpe_student import RMVPEStudent

    torch.manual_seed(0)
    c = ContentStudent(dim=32, blocks=2, heads=2, ffn=64, window_frames=8, stem_type="conv2d").eval()
    p = RMVPEStudent(width=32, blocks=2).eval()
    return c, p


@pytest.mark.parametrize("n16", [1, 159, 160, 161, 333, 1601, 4837])
def test_m7_engine_stream_exact_length_and_full_flush(n16) -> None:
    from neon_vc import base48k_metrics as M
    from neon_vc import base48k_stream as ST

    c, p = _tiny_students()
    x = (0.3 * np.sin(np.arange(n16) * 0.05)).astype(np.float32)
    for F_, la, L in ((2, 20, 4), (4, 40, 12)):
        v6 = _FakeV6()
        fe = ST.TorchStreamFrontends(c, p, la)
        y = ST.engine_stream(v6, fe, M.OnlinePitchTracker(), x, F_, L, gate=None)
        assert y.shape == (3 * n16,)
        # every frame of the zero-padded stream (incl. the partial trailing 160-sample frame) is synthesised exactly once
        n_chunks = -(-n16 // (F_ * 160))
        assert v6.committed == n_chunks * F_
        nz = y[y != 0]
        assert np.all(np.diff(nz) >= 0)  # committed frames emitted in order, none repeated
    off = ST.engine_offline(_FakeV6(), lambda w: (np.full(w.size // 160, 150.0), np.ones(w.size // 160),
                                                  np.ones(w.size // 160), np.zeros((w.size // 160, 768))),
                            M.OnlinePitchTracker(), x)
    assert off.shape == (3 * n16,)


def test_m7_noise_gate_port_closes_on_silence_and_ramps() -> None:
    from neon_vc import base48k_stream as ST

    g = ST.NoiseGate()
    g.push(np.zeros(320, np.float32), -60.0, 0)
    y = g.apply(np.ones(960, np.float32))
    assert y[0] == 1.0 and np.all(y[24:] == 0) and np.all(np.diff(y[:24]) <= 0)
    g.push(np.full(320, 0.1, np.float32), -60.0, 0)
    y2 = g.apply(np.ones(960, np.float32))
    assert y2[0] == 0.0 and y2[23] == 1.0 and np.all(y2[24:] == 1.0)
    g.reset()
    for _ in range(3):  # 240 ms hangover at 20 ms chunks = 12 chunks stay open after speech
        g.push(np.full(320, 0.1, np.float32), -60.0, 240)
    assert all(g.push(np.zeros(320, np.float32), -60.0, 240) for _ in range(12))
    assert not g.push(np.zeros(320, np.float32), -60.0, 240)


# ---- M8: exact Comb50


@pytest.mark.parametrize("ms", [410, 430, 450, 470, 490, 60, 100])
def test_m8_comb50_short_clips_never_crash(ms) -> None:
    from neon_vc import base48k_metrics as M

    y = np.random.default_rng(ms).standard_normal(48 * ms) * 0.1
    v = M.comb50_db(y)
    assert np.isfinite(v)


def test_m8_comb50_exact_formula_and_baselines() -> None:
    from neon_vc import base48k_metrics as M

    rng = np.random.default_rng(81)
    noise = [M.comb50_db(rng.standard_normal(48000 * s) * 0.1) for s in (1, 3)]
    assert all(0.0 < v < 3.5 for v in noise), noise  # documented ~+2 dB white-noise floor, not the old ~5 dB
    t = np.arange(48000) / 48000.0
    comb = sum(np.sin(2 * np.pi * 50.0 * k * t) for k in range(1, 40)) * 0.02 + 0.01 * rng.standard_normal(t.size)
    assert M.comb50_db(comb) > 15.0
    seg = comb[:4800]
    P = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=32768)) ** 2
    f = np.fft.rfftfreq(32768, 1.0 / 48000)
    on = [P[np.abs(f - hz) <= 6].max() for hz in range(350, 1400, 50)]
    off = [P[np.abs(f - (hz + 25)) <= 6].mean() for hz in range(350, 1400, 50)]
    ref = float(10.0 * np.log10((np.mean(on) + 1e-12) / (np.mean(off) + 1e-12)))
    assert M.suruto_diagnostics(comb, seg_start=0)["comb50_db"] == pytest.approx(ref, abs=1e-9)
    assert np.isnan(M.comb50_db(np.zeros(100)))


# ---- M9: unique clip keys + fail-closed gate mode


def test_m9_duplicate_stems_get_unique_keys_and_gate_mode_fails_closed(tmp_path) -> None:
    sys.path.insert(0, str(TRAINING_DIR / "scripts"))
    import eval_base48k as EV

    for spk in ("spkA", "spkB"):
        _write(tmp_path / "in" / spk / "001.wav", np.zeros(4800))
    _write(tmp_path / "in2" / "spkA" / "001.wav", np.zeros(4800))
    inv = EV.clip_inventory([tmp_path / "in", tmp_path / "in2"])
    keys = [k for _, k in inv]
    assert keys == ["spkA/001", "spkB/001", "in1/spkA/001"] and len({EV.safe_name(k) for k in keys}) == 3
    base = ["--model", "a=/x.safetensors", "--content-ckpt", "/c.pt", "--rmvpe-ckpt", "/r.pt", "--inputs",
            str(tmp_path / "in"), "--out-dir", str(tmp_path / "o")]
    args = EV.parse_args(base)
    assert args.gate_mode
    with pytest.raises(EV.GateError, match="requires"):
        EV.check_gate_preconditions(args)
    args = EV.parse_args(base + ["--utmos", "--wavlm-sv", "m", "--contentvec-path", "/cv",
                                 "--target-ref-dir", str(tmp_path / "empty")])
    with pytest.raises(EV.GateError, match="target-ref-dir"):
        EV.check_gate_preconditions(args)
    assert EV.check_gate_preconditions(EV.parse_args(base + ["--allow-missing-scorers"])) == []
    with pytest.raises(EV.GateError, match="gate mode"):
        EV.make_scorers(EV.parse_args(base + ["--contentvec-path", str(tmp_path / "nope")]), strict=True)
    per = {"offline": {"a": {"spkA/001": {m: 1.0 for m in EV.GATE_METRICS}}}}
    with pytest.raises(EV.GateError, match="expected 2"):
        EV.check_gate_results(per, ["a"], ["spkA/001", "spkB/001"])
    per["offline"]["a"]["spkB/001"] = {"utmos": 1.0}
    with pytest.raises(EV.GateError, match="missing metrics"):
        EV.check_gate_results(per, ["a"], ["spkA/001", "spkB/001"])
    r = subprocess.run([sys.executable, str(TRAINING_DIR / "scripts" / "eval_base48k.py"), *base],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "gate mode" in (r.stderr + r.stdout)
    nat = EV.natural_metrics(synth_voice(150, 160.0, 900.0, np.random.default_rng(0)))
    assert {"sfm_3_10k", "hf_ratio_16_20k_db", "comb50_db"} <= set(nat)


# ---- m1 .. m4


def test_m1_minor_bf16_scope_excludes_conv_stem(student, voice48) -> None:
    from neon_vc.base48k_frontend import backbone_mixed

    mel = student.mel(sinc_48k_to_16k(voice48[: 80 * 480])[None])
    torch.testing.assert_close(backbone_mixed(student, mel, bf16=False), student.backbone(mel))
    dtypes = {}
    hs = [student.stem.register_forward_hook(lambda m, i, o: dtypes.__setitem__("stem", o.dtype)),
          student.blocks[0].fc1.register_forward_hook(lambda m, i, o: dtypes.__setitem__("blk", o.dtype))]
    out = backbone_mixed(student, mel, bf16=True, allow_cpu_bf16=True)
    for h in hs:
        h.remove()
    assert dtypes == {"stem": torch.float32, "blk": torch.bfloat16} and out.dtype == torch.float32


def test_m2_minor_emb_audit_requires_all_cond_layers() -> None:
    from neon_vc.base48k_train_utils import audit_emb_g, shell_init_emb_g

    net = torch.nn.Module()
    net.dec = torch.nn.Module()
    net.dec.cond = torch.nn.Conv1d(256, 64, 1)
    init = shell_init_emb_g(torch.randn(50, 256) * 0.27, 20, torch.Generator().manual_seed(0))
    ok = audit_emb_g(net, init, required_layers=("dec.cond",))
    assert ok["ok"] and abs(ok["dec.cond"]["mean_ratio"] - 1.0) < 0.1
    bad = audit_emb_g(net, init, required_layers=("enc_q.enc.cond_layer", "dec.cond"))
    assert not bad["ok"] and bad["missing_layers"] == ["enc_q.enc.cond_layer"]


def test_m3_minor_train_and_eval_sfm_are_aligned() -> None:
    from neon_vc import base48k_metrics as M
    from neon_vc.base48k_train_utils import sfm_3_10k as sfm_t

    y = synth_voice(150, 180.0, 900.0, np.random.default_rng(91))
    y[: 48000 // 4] *= 0.001
    voiced = (np.arange(151) % 3 != 0).astype(np.float32)
    want = M.sfm_3_10k(y, voiced)
    got = sfm_t(torch.from_numpy(y), torch.from_numpy(voiced))
    assert np.isfinite(want) and got == pytest.approx(want, rel=1e-4)


def test_m4_minor_n_improved_respects_metric_direction() -> None:
    from neon_vc import base48k_metrics as M

    new, old = [0.2, 0.3, 0.5], [0.4, 0.4, 0.4]
    assert M.paired_delta(new, old, metric="sfm_3_10k")["n_improved"] == 2
    assert M.paired_delta(new, old, metric="comb50_db")["n_improved"] == 2
    assert M.paired_delta(new, old, metric="sim_source")["n_improved"] == 2
    assert M.paired_delta(new, old, metric="utmos")["n_improved"] == 1
    assert M.paired_delta(new, old, metric="content_cos_contentvec")["n_improved"] == 1
    assert "n_improved" not in M.paired_delta(new, old, metric="cutoff_hz")


@needs_applio
def test_trainer_smoke_resume_reproduces_and_rejects_new_speaker_table(tmp_path) -> None:
    script = str(TRAINING_DIR / "scripts" / "train_mvc_v6_base_jp.py")
    common = ["--smoke-test", "--applio-root", APPLIO_ROOT, "--device", "cpu"]
    r = subprocess.run([sys.executable, script, *common, "--out-dir", str(tmp_path / "a")], capture_output=True,
                       text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    ck = (tmp_path / "a" / "checkpoints.jsonl").read_text()
    assert "dev_unseen_clean_sfm_3_10k" in ck and "dev_unseen_mic_sfm_3_10k" in ck and '"model": "ema"' in ck
    st = torch.load(tmp_path / "a" / "train_state_latest.pt", map_location="cpu", weights_only=False)
    st["meta"]["spk_table"] = st["meta"]["spk_table"][::-1]
    torch.save(st, tmp_path / "bad.pt")
    r2 = subprocess.run([sys.executable, script, *common, "--out-dir", str(tmp_path / "b"), "--resume-from",
                         str(tmp_path / "bad.pt")], capture_output=True, text=True, timeout=900)
    assert r2.returncode != 0 and "speaker table" in r2.stderr
