"""Exact causal frontend conditioning for ``mvc_v6_base_jp_48k`` training (design v2 §3.1-3.2, §4.2).

* ``RMVPEStudent`` runs over the *whole* utterance once (Stage 1B) -> ``(f0_hz, uv_prob)`` cached in shards.
* ``ContentStudent-v3`` runs on the fly over a window ``[st - L, st + 64 + R)`` with ``L = min(st, 264)`` real past frames
  and ``R = min(T - st - 64, 8)`` real future frames. Every backbone layer is strictly causal, so right-padding a batch
  cannot leak into the valid prefix; the lookahead head shift is clamped per sample at ``T_ext_i - 1`` exactly like
  ``ContentStudent.forward_all`` clamps at the utterance end.
* Frozen frontends run under ``torch.no_grad()`` -- NEVER ``torch.inference_mode()`` (inference tensors cannot enter the
  autograd graph of the trainable ``enc_p.emb_phone``). BF16 autocast is scoped to the Transformer blocks only; the
  log-mel, the conv stem (+ stem norm) and the heads run in FP32 and every output is a fresh FP32 ``.contiguous()``.
"""
from __future__ import annotations

import contextlib
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.nn import functional as F

SR48, SR16 = 48000, 16000
HOP48, HOP16 = 480, 160
SEG_FRAMES = 64
L_MAX = 264
R_MAX = 8


def window_geometry(st: int, T: int, seg: int = SEG_FRAMES, l_max: int = L_MAX, r_max: int = R_MAX) -> Tuple[int, int]:
    """``(L, R)`` real-context frames for segment ``[st, st + seg)`` of a ``T``-frame utterance."""
    if not 0 <= st <= T - seg:
        raise ValueError(f"segment start {st} invalid for T={T}, seg={seg}")
    return min(st, l_max), min(T - (st + seg), r_max)


def sinc_48k_to_16k(w48: torch.Tensor) -> torch.Tensor:
    """torchaudio windowed-sinc 3:1 resample (``[..., N] -> [..., N // 3]``), the training-side reference resampler."""
    from torchaudio.functional import resample

    y = resample(w48.float(), SR48, SR16)
    n = w48.shape[-1] // 3
    return y[..., :n] if y.shape[-1] >= n else F.pad(y, (0, n - y.shape[-1]))


def swift_linear_resample(x: torch.Tensor, src_sr: float = SR48, dst_sr: float = SR16) -> torch.Tensor:
    """Torch port of Swift ``resampleLinear`` (``LiveAudioEngine`` / ``MVCLoRATrainer``) for a 1-D tensor."""
    n = x.shape[-1]
    if n == 0 or abs(src_sr - dst_sr) < 1.0:
        return x
    n_out = max(1, int(round(n * dst_sr / src_sr)))
    ratio = (n - 1) / max(1, n_out - 1)
    pos = torch.arange(n_out, device=x.device, dtype=torch.float64) * ratio
    lo = pos.floor().long()
    hi = (lo + 1).clamp(max=n - 1)
    frac = (pos - lo.double()).float()
    return x[..., lo] * (1.0 - frac) + x[..., hi] * frac


def _gather_shift(h: torch.Tensor, lengths: torch.Tensor, d: int) -> torch.Tensor:
    """Per-sample ``h[i, min(t + d, len_i - 1)]`` (length-aware version of ``ContentStudent._shift``)."""
    B, T, C = h.shape
    t = torch.arange(T, device=h.device)[None, :] + d
    idx = torch.minimum(t, (lengths.to(h.device)[:, None] - 1).clamp_min(0))
    return torch.gather(h, 1, idx[..., None].expand(B, T, C))


def _autocast(device: torch.device, enabled: bool, allow_cpu: bool = False):
    if enabled and (device.type == "cuda" or allow_cpu):
        return torch.autocast(device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def backbone_mixed(model, mel: torch.Tensor, bf16: bool, allow_cpu_bf16: bool = False) -> torch.Tensor:
    """``model.backbone`` with the conv stem + stem norm in FP32 (autocast explicitly OFF) and BF16 autocast scoped to
    the Transformer blocks only. Identical to ``model.backbone`` when ``bf16`` is false."""
    with torch.autocast(mel.device.type, enabled=False):
        x = model.stem_norm(model.stem(mel.float()))
    with _autocast(mel.device, bf16, allow_cpu_bf16):
        for blk in model.blocks:
            x = blk(x)
    return x.float()


def content_windows(model, w16: torch.Tensor, lengths: torch.Tensor, heads_ms: Sequence[int],
                    bf16: bool = False, allow_cpu_bf16: bool = False) -> torch.Tensor:
    """Batched causal ContentStudent on right-padded 16 kHz windows.

    ``w16 [B, max_T * 160]``, ``lengths [B]`` (valid frames ``T_ext_i``), ``heads_ms`` per-sample lookahead head.
    Returns FP32 ``[B, max_T, 768]``; rows ``>= T_ext_i`` are don't-care. Must be called under ``torch.no_grad()``.
    """
    if torch.is_inference_mode_enabled():
        raise RuntimeError("frontend extraction must use torch.no_grad(), not torch.inference_mode()")
    mel = model.mel(w16.float())  # FP32 FFT
    h = backbone_mixed(model, mel, bf16, allow_cpu_bf16)
    out = torch.empty(h.shape[0], h.shape[1], model.heads[0].fc.out_features, device=h.device)
    heads_t = torch.as_tensor(list(heads_ms), device=h.device)
    for ms in sorted(set(int(m) for m in heads_ms)):
        idx = torch.nonzero(heads_t == ms, as_tuple=True)[0]
        hs = _gather_shift(h[idx], lengths[idx], model.delay_frames(ms))
        out[idx] = model.heads[model.head_index(ms)](hs).float()
    return out.contiguous()


def content_segment_batch(model, w16_windows: List[torch.Tensor], L: Sequence[int], heads_ms: Sequence[int],
                          seg: int = SEG_FRAMES, bf16: bool = False) -> torch.Tensor:
    """``[B, seg, 768]`` features for the target segment of each (unpadded) 16 kHz window."""
    lens = [int(w.shape[-1]) // HOP16 for w in w16_windows]
    max_t = max(lens)
    w = torch.stack([F.pad(x[: n * HOP16], (0, (max_t - n) * HOP16)) for x, n in zip(w16_windows, lens)])
    lengths = torch.tensor(lens, device=w.device)
    feats = content_windows(model, w, lengths, heads_ms, bf16=bf16)
    return torch.stack([feats[i, int(L[i]):int(L[i]) + seg] for i in range(len(lens))]).contiguous()


def content_full_utterance(model, w16: torch.Tensor, lookahead_ms: int) -> torch.Tensor:
    """Reference full-utterance features ``[T, 768]`` (``ContentStudent.forward_all`` semantics, FP32)."""
    return model.forward_all(w16[None].float())[int(lookahead_ms)][0].float()


def rmvpe_full_utterance(p_stu, w16_list: Sequence[torch.Tensor], lookahead_ms: int = 20) -> List[np.ndarray]:
    """Full-utterance ``RMVPEStudent`` on a length-sorted batch -> list of ``[T, 2]`` float32 ``(f0_hz, uv_prob)``.

    ``f0_hz`` is the 9-bin weighted-cent decode at the argmax, clamped to ``[50, 1100]`` (no unvoiced fill: training
    masks with ``uv_prob > 0.5`` exactly like Swift). The head shift is clamped per sample at its own last frame.
    """
    from neon_vc.mvc_rmvpe_student import cents_to_hz, decode_cents_from_probs

    lens = [int(w.shape[-1]) // HOP16 for w in w16_list]
    max_t = max(lens)
    w = torch.stack([F.pad(x[: n * HOP16].float(), (0, (max_t - n) * HOP16)) for x, n in zip(w16_list, lens)])
    lengths = torch.tensor(lens, device=w.device)
    with torch.no_grad():
        h = p_stu.backbone(p_stu.mel(w))
        hs = _gather_shift(h, lengths, p_stu.delay_frames(lookahead_ms))
        sal, uvl = p_stu.heads[p_stu.head_index(lookahead_ms)](hs)
        p = torch.sigmoid(sal.float())
        _, center = p.max(-1)
        hz = cents_to_hz(decode_cents_from_probs(p, center)).clamp(50.0, 1100.0)
        uvp = torch.sigmoid(uvl.float())
    out = torch.stack([hz, uvp], dim=-1).cpu().numpy().astype(np.float32)
    return [out[i, :n] for i, n in enumerate(lens)]


def f0_from_cache(feat: torch.Tensor) -> torch.Tensor:
    """``[..., 2]`` ``(f0_hz, uv_prob)`` -> Swift-masked ``f0 = where(uv > 0.5, hz.clamp(50, 1100), 0)``."""
    hz, uv = feat[..., 0].float(), feat[..., 1].float()
    return torch.where(uv > 0.5, hz.clamp(50.0, 1100.0), torch.zeros_like(hz))


def check_frontend_parity(model, w48: torch.Tensor, starts: Sequence[int] = (0, 40, 300, -1),
                          heads: Sequence[int] = (20, 40), tol: float = 5e-4) -> Dict[str, float]:
    """Assert windowed extraction == full-utterance extraction (FP32) at onset / early / interior / end crops."""
    T = w48.shape[-1] // HOP48
    if T < SEG_FRAMES:
        raise ValueError("parity clip shorter than one segment")
    w48 = w48[: T * HOP48]
    full16 = sinc_48k_to_16k(w48)
    res: Dict[str, float] = {}
    with torch.no_grad():
        ref = {ms: content_full_utterance(model, full16, ms) for ms in heads}
        for st in starts:
            st = T - SEG_FRAMES if st < 0 else st
            if st > T - SEG_FRAMES:
                continue
            L, R = window_geometry(st, T)
            win16 = sinc_48k_to_16k(w48[(st - L) * HOP48:(st + SEG_FRAMES + R) * HOP48])
            for ms in heads:
                got = content_segment_batch(model, [win16], [L], [ms])[0]
                mae = float((got - ref[ms][st:st + SEG_FRAMES]).abs().mean())
                res[f"st{st}_h{ms}"] = mae
                if not mae < tol:
                    raise AssertionError(f"frontend parity failed at st={st}, head={ms} ms: MAE {mae:.3e} >= {tol}")
    return res
