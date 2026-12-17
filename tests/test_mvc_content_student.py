"""Tests for the bounded-lookahead causal ContentVec student (``ContentStudent-L20``).

Run locally:
  /opt/homebrew/bin/uv run --no-project --with torch --with torchaudio --with numpy --with soundfile --with pytest \\
      pytest tools/voice-training/tests/test_mvc_content_student.py -v
"""
import py_compile
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neon_vc.mvc_content_student import (  # noqa: E402
    ContentStudent, content_distill_loss, content_loss_single, count_params,
)

LOOKAHEADS = (20, 40)


def _wave(seed: int = 0, n: int = 160 * 200, batch: int = 2) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(n) / 16000.0
    base = 0.3 * torch.sin(2 * torch.pi * 140.0 * t * (1.0 + 0.2 * torch.sin(2 * torch.pi * 1.3 * t)))
    return (base.unsqueeze(0) + 0.05 * torch.randn(batch, n, generator=g)).float()


@pytest.fixture(scope="module")
def student():
    torch.manual_seed(0)
    m = ContentStudent(lookaheads_ms=LOOKAHEADS).eval()
    # random init is near-degenerate (LayerScale 0.1); randomise gammas so every path matters in the numerics
    with torch.no_grad():
        for b in m.blocks:
            b.gamma_attn.copy_(torch.empty_like(b.gamma_attn).uniform_(0.3, 1.0))
            b.gamma_ffn.copy_(torch.empty_like(b.gamma_ffn).uniform_(0.3, 1.0))
    return m


# 1 -------------------------------------------------------------------------------------------------------------
def test_param_count_between_8m_and_13m(student):
    n = count_params(student)
    print(f"\nContentStudent params = {n:,}")
    assert 8_000_000 <= n <= 13_000_000


def test_output_contract(student):
    w = _wave(n=160 * 64)
    with torch.no_grad():
        o = student.forward_all(w)
        assert set(o) == set(LOOKAHEADS)
        for ms in LOOKAHEADS:
            assert o[ms].shape == (2, 64, 768)
            assert torch.equal(o[ms], student(w, lookahead_ms=ms))
    assert student.best_head_ms(30) == 20 and student.best_head_ms(100) == 40 and student.best_head_ms(0) == 20


# 2 -------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("lookahead_ms", LOOKAHEADS)
def test_zero_future_leakage_bit_exact(student, lookahead_ms):
    d = lookahead_ms // 10
    w = _wave()
    with torch.no_grad():
        f0 = student(w, lookahead_ms=lookahead_ms)
    for t in (7, 31, 95, 150):  # t=95/150 also exercise frames beyond the 60-frame attention window
        cut = (t + 1 + d) * 160
        w2 = w.clone()
        w2[:, cut:] = w2[:, cut:] + torch.randn_like(w2[:, cut:])  # strictly after the allowed horizon
        with torch.no_grad():
            f1 = student(w2, lookahead_ms=lookahead_ms)
        assert float((f0[:, :t + 1] - f1[:, :t + 1]).abs().max()) == 0.0
    # non-vacuous: the perturbation IS visible afterwards
    assert float((f0[:, -5:] - f1[:, -5:]).abs().max()) > 0.0


def test_lookahead_head_really_uses_future(student):
    w = _wave(1)
    t = 60
    w2 = w.clone()
    w2[:, (t + 1) * 160:(t + 3) * 160] += 0.5
    with torch.no_grad():
        a20, b20 = student(w, 20), student(w2, 20)
        a40, b40 = student(w, 40), student(w2, 40)
    # head 20 (d=2) sees samples < (t+3)*160 -> changes; head 40 too; but frame t-3 of head 20 must not change
    assert float((a20[:, t] - b20[:, t]).abs().max()) > 0.0
    assert float((a20[:, t - 3] - b20[:, t - 3]).abs().max()) == 0.0
    assert float((a40[:, t] - b40[:, t]).abs().max()) > 0.0


def test_attention_window_is_bounded(student):
    """A change > window+receptive-field frames in the past must not alter the current frame (sliding window works)."""
    w = _wave(3, n=160 * 400, batch=1)
    w2 = w.clone()
    w2[:, : 160 * 5] += 1.0  # early perturbation
    with torch.no_grad():
        _a, _b = student(w, 20), student(w2, 20)
    # 8 layers * 59 frames of window + conv/mel context is far beyond 400 frames, so use a 1-layer check instead:
    one = ContentStudent(blocks=1, lookaheads_ms=(20,)).eval()
    with torch.no_grad():
        a1, b1 = one(w, 20), one(w2, 20)
    horizon = 5 + 60 + 6 + 4  # perturbed frames + window + pos-conv + mel history
    assert float((a1[:, horizon:] - b1[:, horizon:]).abs().max()) == 0.0
    assert float((a1[:, :5] - b1[:, :5]).abs().max()) > 0.0


# 3 -------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("lookahead_ms", LOOKAHEADS)
def test_stateful_step_matches_forward(student, lookahead_ms):
    w = _wave(2, 160 * 150 + 37)  # 150 frames >> 60-frame window: KV ring-buffer eviction is exercised
    with torch.no_grad():
        ref = student(w, lookahead_ms=lookahead_ms)
        st = student.init_state(batch=2)
        outs, i = [], 0
        for n in (320, 321, 159, 1, 1000, 5, 4097, 160, 640):  # irregular chunking incl. sub-hop chunks
            if i >= w.size(1):
                break
            outs.append(student.step(w[:, i:i + n], st, lookahead_ms=lookahead_ms)); i += n
        while i < w.size(1):
            outs.append(student.step(w[:, i:i + 480], st, lookahead_ms=lookahead_ms)); i += 480
        outs.append(student.flush(st, lookahead_ms=lookahead_ms))
    out = torch.cat(outs, 1)
    assert out.shape == ref.shape
    assert float((out - ref).abs().max()) < 1e-4
    assert st["layers"][0]["k"].size(2) == student.window  # cache bounded at 60 frames


def test_stateful_one_frame_at_a_time(student):
    w = _wave(4, 160 * 90, batch=1)
    with torch.no_grad():
        ref = student(w, 40)
        st = student.init_state(1)
        outs = [student.step(w[:, i:i + 160], st, 40) for i in range(0, w.size(1), 160)]
        outs.append(student.flush(st, 40))
    out = torch.cat(outs, 1)
    assert out.shape == ref.shape and float((out - ref).abs().max()) < 1e-4
    assert sum(o.size(1) for o in outs[:4]) == 0 or outs[0].size(1) == 0  # nothing emitted until d frames exist


# 4 -------------------------------------------------------------------------------------------------------------
def test_loss_matches_expected_formula():
    torch.manual_seed(1)
    p, t = torch.randn(2, 30, 768), torch.randn(2, 30, 768)
    import torch.nn.functional as F
    ref = (F.l1_loss(p, t) + 1.0 * (1.0 - F.cosine_similarity(p, t, dim=-1)).mean()
           + 0.25 * F.l1_loss(p[:, 1:] - p[:, :-1], t[:, 1:] - t[:, :-1]))
    got, _ = content_loss_single(p, t)
    assert torch.allclose(ref, got)
    # teacher shorter than student -> aligned to the min length
    got2, _ = content_loss_single(torch.randn(2, 33, 768), t)
    assert torch.isfinite(got2)


def test_loss_finite_grads_and_decreases():
    torch.manual_seed(0)
    m = ContentStudent(dim=64, blocks=2, heads=2, ffn=128, window_frames=16, lookaheads_ms=LOOKAHEADS).train()
    w = _wave(5, 160 * 48, batch=4)
    g = torch.Generator().manual_seed(9)
    target = torch.randn(4, 48, 768, generator=g) * 0.5 + 0.1
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    losses = []
    for _ in range(10):
        loss, _ = content_distill_loss(m.forward_all(w), target)
        opt.zero_grad()
        loss.backward()
        gn = [p.grad for p in m.parameters() if p.grad is not None]
        assert gn and all(torch.isfinite(x).all() for x in gn)
        assert sum(float(x.abs().sum()) for x in gn) > 0
        opt.step()
        losses.append(float(loss))
    print("\nlosses", [round(x, 4) for x in losses])
    assert all(torch.isfinite(torch.tensor(losses)))
    assert losses[-1] < losses[0]


def test_checkpoint_roundtrip(tmp_path):
    m = ContentStudent(dim=64, blocks=2, heads=2, ffn=128, window_frames=16, lookaheads_ms=LOOKAHEADS).eval()
    p = tmp_path / "c.pt"
    torch.save({"config": m.cfg, "model": m.state_dict()}, p)
    m2 = ContentStudent.from_checkpoint(str(p))
    w = _wave(6, 160 * 30, batch=1)
    with torch.no_grad():
        assert torch.equal(m(w, 20), m2(w, 20))


def test_v3_conv2d_stem_zero_leakage_and_streaming_parity(tmp_path):
    torch.manual_seed(42)
    m = ContentStudent(
        dim=64, blocks=4, heads=2, ffn=128, window_frames=12,
        lookaheads_ms=(20, 40), stem_type="conv2d", aux_block_idx=2,
    ).eval()
    w = _wave(7, 160 * 60, batch=1)

    # 1. Exact zero future leakage for both heads (even with 2D-conv mel stem + FrameGroupNorm2d!)
    for ms in (20, 40):
        d = ms // 10
        t_cut = 28
        cut_sample = (t_cut + 1 + d) * 160
        w2 = w.clone()
        w2[:, cut_sample:] = -w2[:, cut_sample:] * 0.7 + 0.15
        with torch.no_grad():
            y1 = m(w, ms)
            y2 = m(w2, ms)
        assert float((y1[:, :t_cut + 1] - y2[:, :t_cut + 1]).abs().max()) == 0.0
        # Non-vacuous: frames AFTER cut must differ
        assert float((y1[:, t_cut + 1:] - y2[:, t_cut + 1:]).abs().max()) > 1e-3

    # 2. Exact streaming parity with irregular chunks
    for ms in (20, 40):
        with torch.no_grad():
            ref = m(w, ms)
            st = m.init_state(batch=1)
            outs = []
            chunks = [160, 320, 80, 400, 160, 640, 240, 160 * 10]
            pos = 0
            ci = 0
            while pos < w.size(1):
                sz = chunks[ci % len(chunks)]
                ci += 1
                o = m.step(w[:, pos:pos + sz], st, lookahead_ms=ms)
                if o.size(1):
                    outs.append(o)
                pos += sz
            fl = m.flush(st, lookahead_ms=ms)
            if fl.size(1):
                outs.append(fl)
            got = torch.cat(outs, dim=1)
        assert got.shape == ref.shape
        assert float((got - ref).abs().max()) < 1e-4

    # 3. Aux heads + delta_cos_w training step + checkpoint roundtrip
    m.train()
    out, aux = m.forward_all(w, return_aux=True)
    tgt = torch.randn_like(out[20])
    l_fin, parts = content_distill_loss(out, tgt, delta_cos_w=0.20)
    l_aux, _ = content_distill_loss(aux, tgt)
    assert "dcos" in parts
    (l_fin + 0.25 * l_aux).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())

    m.eval()
    p = tmp_path / "v3.pt"
    torch.save({"config": m.cfg, "model": m.state_dict()}, p)
    m2 = ContentStudent.from_checkpoint(str(p))
    with torch.no_grad():
        assert torch.equal(m(w, 20), m2(w, 20))


# 5 -------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rel", ["neon_vc/mvc_content_student.py", "scripts/train_mvc_content_student.py",
                                 "scripts/sweep_mvc_streaming.py"])
def test_py_compile(rel, tmp_path):
    py_compile.compile(str(ROOT / rel), cfile=str(tmp_path / "x.pyc"), doraise=True)
