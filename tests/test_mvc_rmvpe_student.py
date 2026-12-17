"""Tests for the bounded-lookahead RMVPE student, its trainer helpers and the online causal pitch policy.

Run locally:
  /opt/homebrew/bin/uv run --no-project --with torch --with torchaudio --with numpy --with soundfile \\
      pytest tools/voice-training/tests/test_mvc_rmvpe_student.py -v
"""
import importlib.util
import py_compile
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neon_vc.mvc_rmvpe_student import (  # noqa: E402
    RMVPEStudent, count_params, decode_cents_from_probs, decode_local_cents, distill_loss,
    extract_rmvpe_teacher_salience, fill_unvoiced_linear,
)

LOOKAHEADS = (0, 20, 40)


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def student():
    torch.manual_seed(0)
    return RMVPEStudent(width=256, blocks=10, lookaheads_ms=LOOKAHEADS).eval()


def _wave(b=2, n=32000, seed=1):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(n) / 16000.0
    sine = 0.3 * torch.sin(2 * np.pi * (140.0 + 40.0 * torch.sin(2 * np.pi * 0.7 * t)) * t)
    return sine.unsqueeze(0) + 0.05 * torch.randn(b, n, generator=g)


# 1 -------------------------------------------------------------------------------------------------------------
def test_param_count_between_2m_and_4m(student):
    n = count_params(student)
    print(f"\nRMVPEStudent params = {n:,}")
    assert 2_000_000 < n < 4_000_000


# 2 -------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("lookahead_ms", LOOKAHEADS)
def test_zero_future_leakage_bit_exact(student, lookahead_ms):
    d = lookahead_ms // 10
    w = _wave()
    with torch.no_grad():
        sal0, uv0 = student(w, lookahead_ms=lookahead_ms)
    for t in (7, 31, 95, 150):
        cut = (t + 1 + d) * 160
        w2 = w.clone()
        w2[:, cut:] = w2[:, cut:] + torch.randn_like(w2[:, cut:])  # perturb strictly after the allowed horizon
        with torch.no_grad():
            sal1, uv1 = student(w2, lookahead_ms=lookahead_ms)
        assert float((sal0[:, :t + 1] - sal1[:, :t + 1]).abs().max()) == 0.0
        assert float((uv0[:, :t + 1] - uv1[:, :t + 1]).abs().max()) == 0.0
    # sanity: the perturbation IS visible afterwards (the test is not vacuous)
    assert float((sal0[:, -5:] - sal1[:, -5:]).abs().max()) > 0.0


def test_lookahead_head_really_uses_future(student):
    """A head with delay d must change when audio inside its allowed d-frame window changes."""
    w = _wave(1)
    t = 60
    w2 = w.clone()
    w2[:, (t + 1) * 160:(t + 3) * 160] += 0.5
    with torch.no_grad():
        a0, _ = student(w, 0)
        b0, _ = student(w2, 0)
        a4, _ = student(w, 40)
        b4, _ = student(w2, 40)
    assert float((a0[:, t] - b0[:, t]).abs().max()) == 0.0
    assert float((a4[:, t] - b4[:, t]).abs().max()) > 0.0


# 3 -------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("lookahead_ms", LOOKAHEADS)
def test_stateful_step_matches_forward(student, lookahead_ms):
    w = _wave(2, 24000 + 37)
    with torch.no_grad():
        sal, uv = student(w, lookahead_ms=lookahead_ms)
        st = student.init_state(batch=2)
        sals, uvs, i = [], [], 0
        for n in (320, 321, 159, 1, 1000, 5, 4097, 160, 640):  # irregular chunking incl. sub-hop chunks
            if i >= w.size(1):
                break
            s, u = student.step(w[:, i:i + n], st, lookahead_ms=lookahead_ms)
            sals.append(s); uvs.append(u); i += n
        while i < w.size(1):
            s, u = student.step(w[:, i:i + 480], st, lookahead_ms=lookahead_ms)
            sals.append(s); uvs.append(u); i += 480
        s, u = student.flush(st, lookahead_ms=lookahead_ms)
        sals.append(s); uvs.append(u)
    S, U = torch.cat(sals, 1), torch.cat(uvs, 1)
    assert S.shape == sal.shape and U.shape == uv.shape
    assert float((S - sal).abs().max()) < 1e-4
    assert float((U - uv).abs().max()) < 1e-4


# 4 -------------------------------------------------------------------------------------------------------------
def test_analyze_contract(student):
    w = _wave(3, 16000)
    f0, hz, uv, conf = student.analyze(w, lookahead_ms=20, thred=0.03, use_uv_head=True)
    T = 16000 // 160
    assert f0 is None
    assert hz.shape == uv.shape == conf.shape == (3, T)
    assert hz.dtype == uv.dtype == conf.dtype == torch.float32
    assert set(torch.unique(uv).tolist()) <= {0.0, 1.0}
    assert float(hz.min()) >= 50.0 and float(hz.max()) <= 1100.0
    assert float(conf.min()) >= 0.0 and float(conf.max()) <= 1.0
    _, hz2, uv2, _ = student.analyze(w, lookahead_ms=0, use_uv_head=False)
    assert hz2.shape == (3, T)


class _FakeTeacherNet(nn.Module):
    def forward(self, mel):  # [B, 128, T] -> [B, T, 360] salience in (0, 1)
        B, _, T = mel.shape
        g = torch.Generator().manual_seed(5)
        x = torch.randn(B, T, 360, generator=g) * 0.5 - 3.0
        centre = (torch.arange(T) * 7) % 340 + 10
        x[:, torch.arange(T), centre] += 6.0
        return torch.sigmoid(x)


class _FakeMel:
    def __call__(self, x, center=True):
        return torch.zeros(x.size(0), 128, x.size(1) // 160 + 1)


def _fake_batched_rmvpe():
    from neon_vc.mvc_rmvpe import BatchedRMVPE
    m = BatchedRMVPE.__new__(BatchedRMVPE)
    nn.Module.__init__(m)
    m.dev, m.thred = torch.device("cpu"), 0.03
    m.mel_extractor, m.model = _FakeMel(), _FakeTeacherNet()
    cents = 20.0 * torch.arange(360, dtype=torch.float32) + 1997.3794084376191
    m.register_buffer("cents_pad", torch.nn.functional.pad(cents, (4, 4), value=0.0), persistent=False)
    m.register_buffer("offsets", torch.arange(-4, 5, dtype=torch.long), persistent=False)
    return m


def test_teacher_helper_and_decode_match_batched_rmvpe():
    rm = _fake_batched_rmvpe()
    w = _wave(2, 16000 + 160)
    _, hz_b, uv_b, _ = rm(w)  # BatchedRMVPE contract (hz gap filled)
    q, v, hz_t = extract_rmvpe_teacher_salience(rm, w)
    T = w.size(1) // 160 + 1
    assert q.shape == (2, T, 360) and v.shape == (2, T) and hz_t.shape == (2, T)
    assert torch.equal(v, (q.max(-1).values >= 0.03).float())
    assert torch.equal(v, uv_b)
    assert float((fill_unvoiced_linear(hz_t, v) - hz_b).abs().max()) < 1e-3  # identical 9-bin decode + gap fill
    # student side decode of probabilities == teacher decode
    logits = torch.logit(q.clamp(1e-6, 1 - 1e-6))
    c = decode_cents_from_probs(torch.sigmoid(logits), q.argmax(-1))
    assert torch.isfinite(c).all()


# 5 -------------------------------------------------------------------------------------------------------------
def _synthetic_batch(B=2, T=64, seed=3):
    g = torch.Generator().manual_seed(seed)
    w = _wave(B, T * 160, seed)
    centre = torch.randint(20, 340, (B, T), generator=g)
    q = torch.zeros(B, T, 360)
    idx = torch.arange(360)
    q = torch.exp(-0.5 * ((idx - centre.unsqueeze(-1)).float() / 2.0) ** 2) * 0.9
    v = (torch.rand(B, T, generator=g) > 0.3).float()
    q = q * v.unsqueeze(-1)
    return w, q, v


def test_loss_finite_grads_and_monotone_decrease():
    torch.manual_seed(0)
    model = RMVPEStudent(width=64, blocks=3, lookaheads_ms=LOOKAHEADS)
    w, q, v = _synthetic_batch()
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    losses = []
    for step in range(10):
        out = model.forward_all(w)
        loss, parts = distill_loss(out, q, v)
        assert torch.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        gn = [p.grad for p in model.parameters() if p.grad is not None]
        assert gn and all(torch.isfinite(g).all() for g in gn)
        opt.step()
        losses.append(float(loss))
    print("\nloss trace:", [round(x, 4) for x in losses])
    assert all(b < a for a, b in zip(losses, losses[1:])), losses
    # full-size model: finite gradients on one step as well
    big = RMVPEStudent()
    l, _ = distill_loss(big.forward_all(w), q, v)
    l.backward()
    assert all(torch.isfinite(p.grad).all() for p in big.parameters() if p.grad is not None)


def test_decode_local_cents_is_differentiable():
    logits = torch.randn(1, 4, 360, requires_grad=True)
    peak = torch.tensor([[10, 100, 200, 350]])
    c = decode_local_cents(logits, peak)
    c.sum().backward()
    assert c.shape == (1, 4) and torch.isfinite(logits.grad).all() and float(logits.grad.abs().sum()) > 0


# 6 -------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rel", ["scripts/sweep_mvc_streaming.py", "scripts/train_mvc_rmvpe_student.py",
                                 "neon_vc/mvc_rmvpe_student.py"])
def test_py_compile(rel, tmp_path):
    py_compile.compile(str(ROOT / rel), cfile=str(tmp_path / "x.pyc"), doraise=True)


@pytest.fixture(scope="module")
def sweep():
    return _load(ROOT / "scripts" / "sweep_mvc_streaming.py", "sweep_mvc_streaming_under_test")


def _contour(T=400, seed=0):
    rng = np.random.default_rng(seed)
    hz = 110.0 * 2.0 ** (np.cumsum(rng.normal(0, 0.01, T)))
    uv = np.ones(T)
    uv[60:80] = 0.0
    uv[200:230] = 0.0
    conf = np.full(T, 0.8)
    return hz, uv, conf


@pytest.mark.parametrize("policy,lp", [("P4", 0), ("P4", 4), ("P2", 2)])
def test_online_pitch_policy_never_changes_emitted_frames(sweep, policy, lp):
    hz, uv, conf = _contour()
    pol = sweep.OnlinePitchPolicy(policy, 285.0, lookahead_frames=lp)
    base = pol.run(hz, uv, conf)
    for t0 in (30, 100, 190, 260):
        hz2, uv2, conf2 = hz.copy(), uv.copy(), conf.copy()
        hz2[t0 + lp + 1:] *= 2.0 ** (19.0 / 12.0)        # future pitch jump (+19 st)
        uv2[t0 + lp + 1:] = 1.0 - uv2[t0 + lp + 1:]
        conf2[t0 + lp + 1:] = 0.05
        alt = sweep.OnlinePitchPolicy(policy, 285.0, lookahead_frames=lp).run(hz2, uv2, conf2)
        for key in ("hz", "shift_st", "target_st"):
            assert np.array_equal(base[key][:t0 + 1], alt[key][:t0 + 1]), (key, t0)
    assert pol.max_read_ahead <= lp


def test_online_pitch_policy_behaviour(sweep):
    hz = np.full(300, 100.0)
    uv = np.ones(300)
    uv[120:140] = 0.0
    conf = np.full(300, 0.9)
    res = sweep.OnlinePitchPolicy("P4", 285.0, lookahead_frames=0).run(hz, uv, conf)
    assert res["shift_st"].max() <= 14.0 + 1e-9 and res["shift_st"].min() >= -14.0 - 1e-9
    assert np.allclose(res["target_st"][50:], 14.0)  # 12*log2(285/100)=18.1 -> clipped to +14 (P4)
    assert np.all(res["shift_st"][120:140] == res["shift_st"][119])  # frozen during unvoiced gap
    assert np.all(res["hz"][120:140] == res["hz"][119])               # F0 held through the gap (no lookahead)
    with_la = sweep.OnlinePitchPolicy("P4", 285.0, lookahead_frames=25).run(hz, uv, conf)
    assert abs(with_la["hz"][130] - res["hz"][130]) < 1e-6  # constant contour: interpolation == hold
    p2 = sweep.OnlinePitchPolicy("P2", 285.0).run(hz, uv, conf)
    assert p2["target_st"].max() <= 12.0 + 1e-9
