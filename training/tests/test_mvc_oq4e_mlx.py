"""oQ4e mixed-precision MLX quantization: format, LSQ refit, protections, and real-weight drift reports.

Run (Apple Silicon)::

    /opt/homebrew/bin/uv run --no-project --with mlx --with torch --with torchaudio --with numpy --with soundfile \\
        --with pytest pytest tools/voice-training/tests/test_mvc_oq4e_mlx.py -v -s

Real-weight tests use ``.build/mvc-stage2-weights`` (``MVC_STAGE2_WEIGHTS``) and the 8 clean Japanese Common Voice
inputs under ``.build/voice-comparison/quality/input`` (``MVC_CALIB_DIR``): files 0-5 (+2 synthetic speech-like
clips) calibrate the imatrix / sensitivities, files 6-7 are held out for every reported metric. No converted
(speaker) outputs are used for calibration.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

mx_mod = pytest.importorskip("mlx.core")

from neon_vc import mvc_frontends_mlx as FE  # noqa: E402
from neon_vc import mvc_oq4e_mlx as Q  # noqa: E402

mx = Q.mx
REPO = ROOT.parents[1]
WEIGHTS = Path(os.environ.get("MVC_STAGE2_WEIGHTS", REPO / ".build" / "mvc-stage2-weights"))
CALIB = Path(os.environ.get("MVC_CALIB_DIR", REPO / ".build" / "voice-comparison" / "quality" / "input"))
CONTENT_CKPT = WEIGHTS / "content_student_v2_best.pt"
RMVPE_CKPT = WEIGHTS / "rmvpe_student_best.pt"
BASE_CKPT = WEIGHTS / "mvc_base_54k_infer_fp16.pt"
LORA = WEIGHTS / "rv54k_lora32" / "voice_best_lora.pt"
WAVS = sorted(CALIB.glob("*.wav"))
need_audio = pytest.mark.skipif(len(WAVS) < 8, reason=f"need 8 calibration wavs in {CALIB}")


def _need(*paths):
    missing = [str(p) for p in paths if not p.exists()]
    return pytest.mark.skipif(bool(missing), reason=f"missing {missing}")


def _wmat(rng, out, inp, outliers=True):
    w = rng.standard_normal((out, inp)).astype(np.float32) * 0.04
    if outliers:
        idx = rng.integers(0, w.size, w.size // 200)
        w.reshape(-1)[idx] *= 6.0
    return w


def _imatrix(rng, n):
    return (rng.gamma(0.6, 1.0, n) * (1 + 20 * (rng.random(n) < 0.03))).astype(np.float32)


# ============================================================================ 1. LSQ beats absmax
@pytest.mark.parametrize("bits", [4, 6])
@pytest.mark.parametrize("group_size", [32, 64])
def test_oqe_beats_naive_weighted_error(bits, group_size):
    rng = np.random.default_rng(bits * 100 + group_size)
    ratios = []
    for trial in range(3):
        w = _wmat(rng, 192, 512)
        im = _imatrix(rng, 512)
        qo = Q.oqe_quantize(w, im, bits, group_size)
        qn = Q.naive_quantize(w, bits, group_size)
        eo = Q.weighted_error(w, np.array(qo.dequantize(mx.float32)), im)
        en = Q.weighted_error(w, np.array(qn.dequantize(mx.float32)), im)
        assert eo < en, (bits, group_size, trial, eo, en)
        # per-group guarantee (mx.quantize's own solution is in the candidate set)
        d_o = (w - np.array(qo.dequantize(mx.float32))) ** 2 * im
        d_n = (w - np.array(qn.dequantize(mx.float32))) ** 2 * im
        g_o = d_o.reshape(192, -1, group_size).sum(-1)
        g_n = d_n.reshape(192, -1, group_size).sum(-1)
        assert np.all(g_o <= g_n * (1 + 1e-5) + 1e-12)
        ratios.append(eo / en)
    print(f"\n[oqe] bits={bits} G={group_size}: weighted err oQe/naive = {np.mean(ratios):.3f}")
    assert np.mean(ratios) < 0.9


# ============================================================================ 2. standard MLX format round-trip
@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("group_size", [32, 64])
def test_packed_roundtrip_standard_mlx(bits, group_size):
    rng = np.random.default_rng(7 + bits)
    w = _wmat(rng, 96, 256)
    qt = Q.oqe_quantize(w, _imatrix(rng, 256), bits, group_size, scale_dtype="float32")
    # our packer reproduces the codes exactly ...
    q = Q.unpack_affine(np.array(qt.wq), bits, 256)
    assert q.min() >= 0 and q.max() <= (1 << bits) - 1
    assert np.array_equal(Q.pack_affine(q, bits), np.array(qt.wq))
    # ... and stock mx.dequantize decodes them as scale * q + bias
    s = np.repeat(np.array(qt.scales), group_size, axis=1)
    b = np.repeat(np.array(qt.biases), group_size, axis=1)
    w_ref = s * q + b
    w_mx = np.array(mx.dequantize(qt.wq, qt.scales, qt.biases, group_size=group_size, bits=bits))
    assert np.abs(w_mx - w_ref).max() < 1e-4
    # stock mx.quantize output survives our unpack / repack bit-exactly
    wq2, s2, b2 = mx.quantize(mx.array(w), group_size=group_size, bits=bits)
    assert np.array_equal(Q.pack_affine(Q.unpack_affine(np.array(wq2), bits, 256), bits), np.array(wq2))
    # quantized_matmul == x @ dequantize(W).T
    x = mx.array(rng.standard_normal((5, 256)).astype(np.float32))
    y_q = mx.quantized_matmul(x, qt.wq, qt.scales, qt.biases, transpose=True, group_size=group_size, bits=bits)
    y_d = x @ mx.array(w_ref).T
    diff = float(mx.max(mx.abs(y_q - y_d)))
    assert diff < 1e-4, diff


def test_bundle_roundtrip(tmp_path):
    rng = np.random.default_rng(3)
    qs = {"b0.fc1": Q.oqe_quantize(_wmat(rng, 64, 128), None, 4), "b0.fc2": Q.oqe_quantize(_wmat(rng, 128, 64), None, 6)}
    fp = {"b0.norm.w": rng.standard_normal(128).astype(np.float32)}
    for ext in (".safetensors", ".npz"):
        Q.save_bundle(tmp_path / f"x{ext}", "content_student", {"a": 1}, fp, qs, {"m": 2})
        kind, cfg, fp2, q2, meta = Q.load_bundle(tmp_path / f"x{ext}")
        assert kind == "content_student" and cfg == {"a": 1} and meta == {"m": 2}
        for k, qt in qs.items():
            assert q2[k].bits == qt.bits and np.array_equal(np.array(q2[k].wq), np.array(qt.wq))
            assert np.array_equal(np.array(q2[k].dequantize()), np.array(qt.dequantize()))


def test_allocator_respects_budget():
    st = {f"l{i}": Q.LayerStat(f"l{i}", 1000 * (i + 1), rel_err={4: 1e-2 * (i + 1), 6: 1e-3, 8: 1e-4},
                               werr={4: 1.0, 6: 0.1, 8: 0.01}, e2e4=10.0 ** -i) for i in range(6)}
    for tb in (4.0, 4.8, 5.5, 8.0):
        bits = Q.allocate_bits(st, tb)
        avg = sum(bits[k] * st[k].n_params for k in st) / sum(s.n_params for s in st.values())
        assert avg <= tb + 1e-9 and set(bits.values()) <= {4, 6, 8}
    bits = Q.allocate_bits(st, 4.8)
    assert bits["l0"] > 4  # the most sensitive layer (e2e4 = 1) is upgraded first


# ============================================================================ 3. protections
PROTECTED_EXAMPLES = [
    "sine.merge.weight", "sine.merge.bias", "up_acts.0.log_alpha", "post_act.log_alpha",
    "resblocks.0.1.a1.2.log_alpha", "films.0.weight", "cond_pre.weight", "spk_emb.weight", "ctx.0.norm.weight",
    "post.weight", "in_proj.weight", "src_convs.1.weight", "ctx.2.dw.weight", "ctx.1.gamma",
    "stem", "stem_norm", "h0.fc", "h1.fc1", "h2.fc2", "heads.0.fc.weight", "b3.norm", "b0.norm_attn", "b0.pos",
    "b1.gamma_ffn", "resblocks.0.0.c1.0.bias",
]


@pytest.mark.parametrize("name", PROTECTED_EXAMPLES)
def test_protected_patterns(name):
    assert Q.is_protected(name)


def test_quantizable_patterns_and_refusal():
    for n in ("b0.qkv", "b7.proj", "b3.fc1", "b3.fc2", "b9.pw1", "b9.pw2", "ctx.0.pw1.weight", "ups.0.weight",
              "resblocks.2.2.c2.1.weight"):
        assert not Q.is_protected(n), n
    with pytest.raises(ValueError):
        Q.quantize_layers({"post.weight": np.zeros((4, 64), np.float32)}, {}, "naive")


def _assert_frontend_protection(model, rep):
    assert set(rep.bits) == set(model.q)
    for k in model.q:
        assert not Q.is_protected(k)
    for k in model.p:            # every remaining fp tensor (norms, heads, stem, dw, gammas, biases) is untouched
        assert model.p[k].dtype in (mx.float16, mx.float32)
    heads = [k for k in model.p if k.startswith("h") and k.endswith(".wt")]
    assert heads and "stem.wt" in model.p


# ============================================================================ shared real-model fixtures
def _cos(a, b):
    a = np.array(a, np.float64).reshape(-1, a.shape[-1])
    b = np.array(b, np.float64).reshape(-1, b.shape[-1])
    return float(np.mean(np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)))


@pytest.fixture(scope="module")
def audio():
    if len(WAVS) < 8:
        pytest.skip("calibration audio missing")
    pytest.importorskip("soundfile")
    cal = Q.load_calibration_audio(WAVS[:6], n_synthetic=2)
    ev = Q.load_calibration_audio(WAVS[6:8])
    mel = FE.CausalLogMelMLX(compile_model=False)
    return {"mel": mel, "cal": cal, "ev": ev,
            "cal_m": [mel(mx.array(x)) for x in cal], "ev_m": [mel(mx.array(x)) for x in ev]}


def _frontend_variants(cls, ckpt, audio):
    pytest.importorskip("torch")
    m32 = cls.from_checkpoint(str(ckpt), dtype="float32", compile_model=False, mel=audio["mel"])
    im = Q.collect_frontend_imatrix(m32, audio["cal_m"])
    sens = Q.frontend_sensitivity_fn(m32, audio["cal_m"][:4])
    naive, rep_n = Q.quantize_frontend(m32, im, "naive", bits=4, dtype="float16", compile_model=False)
    oq, rep_o = Q.quantize_frontend(m32, im, "oq4e", target_bits=4.8, dtype="float16", compile_model=False,
                                    sensitivity_fn=sens, verbose=False)
    return m32, im, naive, rep_n, oq, rep_o


def _size_line(m32, qm, rep):
    mb32, mbq = m32.model_bytes() / 1e6, qm.model_bytes() / 1e6
    return mb32, mbq, f"{mb32:.2f} MB -> {mbq:.2f} MB ({mb32 / mbq:.2f}x), avg bits {rep.avg_bits:.2f}"


# ============================================================================ 4. ContentStudent-v2
@need_audio
@_need(CONTENT_CKPT)
def test_content_student_v2_oq4e(audio, tmp_path):
    m32, im, naive, rep_n, oq, rep_o = _frontend_variants(Q.OQContentStudentMLX, CONTENT_CKPT, audio)
    assert m32.window == 16
    cand = sum(m32.weight(k).size for k in Q.frontend_candidates(m32))
    total = sum(v.size for v in m32.p.values())
    assert cand / total > 0.92, cand / total
    _assert_frontend_protection(oq, rep_o)
    ref = [m32.forward_from_mel(m, 20) for m in audio["ev_m"]]
    cos_n = np.mean([_cos(naive.forward_from_mel(m, 20), r) for m, r in zip(audio["ev_m"], ref)])
    cos_o = np.mean([_cos(oq.forward_from_mel(m, 20), r) for m, r in zip(audio["ev_m"], ref)])
    _, _, sn = _size_line(m32, naive, rep_n)
    mb32, mbo, so = _size_line(m32, oq, rep_o)
    print(f"\n[content-v2] quantized share {cand / total:.1%}  held-out cos vs FP32: "
          f"naive-Q4 {cos_n:.5f} (drift {1 - cos_n:.2e}) | oQ4e {cos_o:.5f} (drift {1 - cos_o:.2e})"
          f"\n  naive: {sn}\n  oQ4e : {so}  bits {rep_o.to_json()['bits_histogram']}")
    assert 4.5 <= rep_o.avg_bits <= 4.8 + 1e-6
    assert cos_o > cos_n and cos_o > 0.998
    assert (1 - cos_o) < 0.6 * (1 - cos_n)
    assert mbo < 0.2 * mb32
    # streaming graph (compiled) runs on quantized weights and matches the batch forward
    path = tmp_path / "content_oq4e.safetensors"
    size = Q.save_frontend_bundle(path, oq, rep_o)
    re = Q.load_frontend_bundle(path, dtype="float16", compile_model=True, mel=audio["mel"])
    st = re.init_state(1)
    mel = audio["ev_m"][0][:, :120]
    outs = [re.step_from_mel(mel[:, i:i + 2], st, 20) for i in range(0, 120, 2)]
    outs.append(re.flush(st, 20))
    stream = np.array(mx.concatenate(outs, axis=1).astype(mx.float32))
    batch = np.array(oq.forward_from_mel(mel, 20).astype(mx.float32))
    assert stream.shape == batch.shape
    assert np.abs(stream - batch).max() < 5e-2 and _cos(stream, batch) > 0.9999
    print(f"  bundle {size / 1e6:.2f} MB on disk; streamed (2-frame chunks) vs batch cos {_cos(stream, batch):.6f}")


# ============================================================================ 5. RMVPEStudent
def _pitch_metrics(out, ref):
    cents, uvm = [], []
    for (h, u, _), (h0, u0, _) in zip(out, ref):
        h, u, h0, u0 = (np.array(z).ravel() for z in (h, u, h0, u0))
        v = (u > 0.5) & (u0 > 0.5)
        cents.append(np.abs(1200 * np.log2(h[v] / h0[v])))
        uvm.append(np.mean(u == u0))
    c = np.concatenate(cents)
    return float(np.median(c)), float(np.mean(c)), float(np.mean(c > 50)), float(np.mean(uvm))


@need_audio
@_need(RMVPE_CKPT)
def test_rmvpe_student_oq4e(audio):
    m32, im, naive, rep_n, oq, rep_o = _frontend_variants(Q.OQRMVPEStudentMLX, RMVPE_CKPT, audio)
    cand = sum(m32.weight(k).size for k in Q.frontend_candidates(m32))
    total = sum(v.size for v in m32.p.values())
    assert cand / total > 0.8
    _assert_frontend_protection(oq, rep_o)
    ref = [m32.forward_from_mel(m, 20, decode=True) for m in audio["ev_m"]]
    pn = _pitch_metrics([naive.forward_from_mel(m, 20, decode=True) for m in audio["ev_m"]], ref)
    po = _pitch_metrics([oq.forward_from_mel(m, 20, decode=True) for m in audio["ev_m"]], ref)
    _, _, sn = _size_line(m32, naive, rep_n)
    mb32, mbo, so = _size_line(m32, oq, rep_o)
    print(f"\n[rmvpe] quantized share {cand / total:.1%}  held-out vs FP32 (median / mean cents, >50c gross, UV match):"
          f"\n  naive-Q4 {pn[0]:.3f} / {pn[1]:.3f} c, {pn[2]:.2%}, UV {pn[3]:.3%}  ({sn})"
          f"\n  oQ4e     {po[0]:.3f} / {po[1]:.3f} c, {po[2]:.2%}, UV {po[3]:.3%}  ({so})  bits "
          f"{rep_o.to_json()['bits_histogram']}")
    assert 4.5 <= rep_o.avg_bits <= 4.8 + 1e-6
    assert po[0] < 1.0 and po[3] > 0.995
    assert po[1] < pn[1] and po[3] >= pn[3]
    assert mbo < 0.25 * mb32


# ============================================================================ 6. MVCBaseNet 54k (+ speaker LoRA32)
@need_audio
@_need(BASE_CKPT, LORA, CONTENT_CKPT, RMVPE_CKPT)
def test_mvc_base_54k_oq4e(audio, tmp_path):
    pytest.importorskip("torch")
    from neon_vc import mvc_base_mlx as MB

    mel = audio["mel"]
    ct = FE.ContentStudentMLX.from_checkpoint(str(CONTENT_CKPT), compile_model=False, mel=mel)
    rm = FE.RMVPEStudentMLX.from_checkpoint(str(RMVPE_CKPT), compile_model=False, mel=mel)

    def feats(x, seconds):
        m = mel(mx.array(x[: int(seconds * 16000)]))
        ph = ct.forward_from_mel(m, 20)
        hz, uv, _ = rm.forward_from_mel(m, 20, decode=True)
        return np.array(ph[0]), np.array(hz[0]), np.array(uv[0])

    calf = [feats(x, 4.0) for x in audio["cal"][:7]]
    evf = [feats(x, 5.0) for x in audio["ev"]]
    raw, ids = MB.load_base_state(BASE_CKPT)
    voice = MB.load_voice_pack(LORA, raw)
    dense, _ = MB.apply_voice(raw, voice)
    total = sum(v.size for v in dense.values())
    im = Q.mvc_collect_imatrix(MB.MVCBaseMLX(raw, ids, compile_model=False, fused_kernels=False),
                               dense, voice.emb, calf)
    cands = Q.mvc_candidates(dense)
    assert all(not Q.is_protected(k) for k in cands)
    for k in ("in_proj.weight", "post.weight", "sine.merge.weight", "films.0.weight", "post_act.log_alpha"):
        assert k not in cands
    mf = MB.MVCBaseMLX(raw, ids, dtype="float32", compile_model=True, fused_kernels=True)
    base_layers = Q.mvc_apply_dense(mf, dense, voice.emb)

    def run(fs):
        return [np.array(mf.forward(p[None], f[None], u[None]))[0] for p, f, u in fs]

    probe = calf[:3]
    ref_p, ref_e = run(probe), run(evf)

    def sens(ov):
        d2 = dict(dense)
        d2.update(ov)
        keys = {mf.graph.layer_of(k) for k in ov}
        Q.mvc_apply_dense(mf, d2, voice.emb, base_layers, keys)
        out = run(probe)
        Q.mvc_apply_dense(mf, dense, voice.emb, base_layers, keys)
        return sum(float(np.sum((a - b) ** 2)) for a, b in zip(out, ref_p)) / sum(float(np.sum(b ** 2)) for b in ref_p)

    def metr(out):
        snr = 10 * np.log10(sum(np.sum(b ** 2) for b in ref_e) / sum(np.sum((a - b) ** 2) for a, b in zip(out, ref_e)))
        mae = float(np.mean(np.concatenate([np.abs(a - b) for a, b in zip(out, ref_e)])))
        return float(snr), mae

    res = {}
    for meth, kw in (("naive", {}), ("oq4e", {"sensitivity_fn": sens})):
        dq, q, rep = Q.quantize_mvc_dense(dense, im, meth, bits=4, target_bits=4.8, **kw)
        Q.mvc_apply_dense(mf, dq, voice.emb)
        snr, mae = metr(run(evf))
        size = Q.save_mvc_bundle(tmp_path / f"mvc_{meth}.safetensors", dq, q, voice.emb)
        res[meth] = (snr, mae, size, rep)
    Q.mvc_apply_dense(mf, dense, voice.emb)
    fp32_mb, fp16_mb = total * 4 / 1e6, total * 2 / 1e6
    n_q = sum(dense[k].size for k in cands)
    print(f"\n[mvc-base-54k+speaker] {total / 1e6:.2f} M params, quantizable {n_q / total:.1%} "
          f"(FP32 {fp32_mb:.2f} MB / FP16 {fp16_mb:.2f} MB); held-out waveform vs FP32:")
    for meth, (snr, mae, size, rep) in res.items():
        print(f"  {meth:6s} avg bits {rep.avg_bits:.2f}  bundle {size / 1e6:.2f} MB ({fp32_mb / (size / 1e6):.2f}x vs FP32)"
              f"  SNR {snr:.2f} dB  MAE {mae:.2e}  bits {rep.to_json()['bits_histogram']}")
    sn, so = res["naive"], res["oq4e"]
    assert 4.5 <= so[3].avg_bits <= 4.8 + 1e-6
    assert so[0] > sn[0] + 3.0 and so[1] < sn[1]
    assert so[2] < 0.3 * fp32_mb * 1e6
    # bundle load -> ready MVCBaseMLX reproduces the in-memory oQ4e waveform
    mb = Q.load_mvc_bundle(tmp_path / "mvc_oq4e.safetensors", dtype="float32")
    y_b = np.array(mb.forward(evf[0][0][None], evf[0][1][None], evf[0][2][None]))[0]
    snr_b = 10 * np.log10(np.sum(ref_e[0] ** 2) / np.sum((y_b - ref_e[0]) ** 2))
    print(f"  oq4e bundle reload: SNR vs FP32 {snr_b:.2f} dB (fp16-stored protected tensors)")
    assert snr_b > so[0] - 3.0
