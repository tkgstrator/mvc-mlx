"""Same-condition evaluation metrics for ``eval_base48k.py`` (design v2 §5.0). Every metric is explicitly defined here.

* ``sfm_3_10k``           48 kHz Hann STFT (2048 / 480), power bins 3-10 kHz, mean over voiced (source ``uv``) AND active
                          (``frame_rms_db > -35``) frames of ``exp(mean log P) / mean P``.
* ``hf_ratio_db``         long-term power ratio of a band to the 1-6 kHz core (``12-16`` and ``16-20`` kHz), in dB.
* ``cutoff_hz``           highest bin whose long-term average spectrum is within 50 dB of its 1-6 kHz mean.
* ``comb50_db``           the repo's STFT comb excess (``train_mvc_v5_voice_s35.py:suruto_diagnostics``): per 100 ms
                          Hann segment, ``P = |rfft(seg * hann, n=32768)|^2``, ``on = max P within +-6 Hz of 350, 400, ...,
                          1350 Hz``, ``off = mean P within +-6 Hz of those + 25 Hz``, ``10 log10(mean(on) / mean(off))``;
                          averaged over active (and voiced) 100 ms windows hopped by 50 ms. Clips shorter than 100 ms use
                          the whole clip as one segment (``nan`` below 10 ms). White noise reads ~+2 dB, not 0.
* ``lag_aligned_cos``     best mean frame cosine over lags ``[-max_lag, +max_lag]`` between two feature sequences.
* ``OnlinePitchTracker``  exact port of Swift ``OnlinePitchTracker`` (P2 policy) used by every synthesis path.
* ``paired_delta``        per-clip paired difference ``mean +- SE`` (``SE = sd / sqrt(n)``), ``n_positive`` and, for
                          metrics with a known direction (:data:`METRIC_DIRECTIONS`), ``n_improved``.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

SR48, HOP48 = 48000, 480


def _stft_power(y: np.ndarray, n_fft: int = 2048, hop: int = HOP48) -> np.ndarray:
    y = np.asarray(y, np.float64)
    yp = np.pad(y, (n_fft // 2, n_fft // 2))
    n = 1 + (len(yp) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    win = np.hanning(n_fft + 1)[:-1]
    return np.abs(np.fft.rfft(yp[idx] * win, axis=1)) ** 2


def _frame_rms_db(y: np.ndarray, win: int = 960, hop: int = HOP48) -> np.ndarray:
    yp = np.pad(np.asarray(y, np.float64), (win // 2, win // 2))
    n = 1 + (len(yp) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    return 10.0 * np.log10(np.mean(yp[idx] ** 2, axis=1) + 1e-20)


def sfm_3_10k(y48: np.ndarray, voiced: Optional[np.ndarray] = None, sr: int = SR48) -> float:
    P = _stft_power(y48)
    r = _frame_rms_db(y48)
    T = min(len(P), len(r)) if voiced is None else min(len(P), len(r), len(voiced))
    mask = r[:T] > -35.0
    if voiced is not None:
        mask &= np.asarray(voiced[:T]) > 0.5
    if mask.sum() < 3:
        return float("nan")
    f = np.fft.rfftfreq(2048, 1.0 / sr)
    Pb = P[:T][mask][:, (f >= 3000.0) & (f <= 10000.0)] + 1e-12
    return float(np.mean(np.exp(np.mean(np.log(Pb), axis=1)) / np.mean(Pb, axis=1)))


def ltas_db(y48: np.ndarray, sr: int = SR48):
    P = _stft_power(y48)
    r = _frame_rms_db(y48)
    T = min(len(P), len(r))
    act = r[:T] > max(-45.0, np.percentile(r[:T], 90) - 15.0)
    ltas = P[:T][act].mean(0) if act.any() else P.mean(0)
    return np.fft.rfftfreq(2048, 1.0 / sr), ltas


def hf_metrics(y48: np.ndarray, sr: int = SR48) -> Dict[str, float]:
    f, L = ltas_db(y48, sr)
    core = L[(f >= 1000) & (f < 6000)].mean() + 1e-20
    out = {f"hf_ratio_{a}_{b}k_db": float(10 * np.log10(L[(f >= a * 1000) & (f < b * 1000)].mean() / core + 1e-20))
           for a, b in ((12, 16), (16, 20))}
    ok = np.flatnonzero(10 * np.log10(L / core + 1e-20) >= -50.0)
    out["cutoff_hz"] = float(f[ok[-1]]) if ok.size else 0.0
    return out


COMB_NFFT = 32768
COMB_SEG_S = 0.1


def comb50_segment_db(seg: np.ndarray, sr: int = SR48) -> float:
    """Exact repo Comb50 of ONE segment (normally 100 ms = 4800 samples at 48 kHz)."""
    seg = np.asarray(seg, np.float64)
    P = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=COMB_NFFT)) ** 2
    f = np.fft.rfftfreq(COMB_NFFT, 1.0 / sr)
    on50 = [P[np.abs(f - hz) <= 6].max() for hz in range(350, 1400, 50)]
    off50 = [P[np.abs(f - (hz + 25)) <= 6].mean() for hz in range(350, 1400, 50)]
    return float(10.0 * np.log10((np.mean(on50) + 1e-12) / (np.mean(off50) + 1e-12)))


def comb50_db(y48: np.ndarray, sr: int = SR48, voiced: Optional[np.ndarray] = None, hop_s: float = 0.05,
              min_seg_s: float = 0.01) -> float:
    """Mean exact Comb50 over active (and, with ``voiced`` per 10 ms frame, mostly voiced) 100 ms windows."""
    y = np.asarray(y48, np.float64).reshape(-1)
    n = int(round(COMB_SEG_S * sr))
    if y.size < int(round(min_seg_s * sr)) or not np.any(y):
        return float("nan")
    if y.size <= n:
        return comb50_segment_db(y, sr)
    hop = max(1, int(round(hop_s * sr)))
    starts = np.arange(0, y.size - n + 1, hop)
    rms_db = np.array([10.0 * np.log10(np.mean(y[s0:s0 + n] ** 2) + 1e-20) for s0 in starts])
    keep = rms_db >= max(-45.0, float(rms_db.max()) - 30.0)
    if voiced is not None:
        v = np.asarray(voiced, np.float64).reshape(-1) > 0.5
        fr = sr // 100
        vf = np.array([v[s0 // fr:(s0 + n) // fr].mean() if v[s0 // fr:(s0 + n) // fr].size else 0.0
                       for s0 in starts])
        keep &= vf >= 0.5
    if not keep.any():
        return float("nan")
    return float(np.mean([comb50_segment_db(y[s0:s0 + n], sr) for s0 in starts[keep]]))


def suruto_diagnostics(y48: np.ndarray, sr: int = SR48, seg_start: Optional[int] = None) -> Dict[str, float]:
    """README-comparable single-segment Comb50 for the ``suruto`` clip. ``seg_start`` (samples) reproduces a specific
    100 ms segment; ``None`` uses the highest-energy 100 ms window (hop 10 ms)."""
    y = np.asarray(y48, np.float64).reshape(-1)
    n = int(round(COMB_SEG_S * sr))
    if y.size <= n:
        return {"comb50_db": comb50_segment_db(y, sr), "seg_start": 0, "seg_len": int(y.size)}
    if seg_start is None:
        hop = sr // 100
        starts = np.arange(0, y.size - n + 1, hop)
        seg_start = int(starts[np.argmax([np.sum(y[s0:s0 + n] ** 2) for s0 in starts])])
    seg_start = int(min(max(0, seg_start), y.size - n))
    return {"comb50_db": comb50_segment_db(y[seg_start:seg_start + n], sr), "seg_start": seg_start, "seg_len": n}


def lag_aligned_cos(a: np.ndarray, b: np.ndarray, max_lag: int = 8) -> float:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9)
    best = -1.0
    for lag in range(-max_lag, max_lag + 1):
        x, y = (a[lag:], b) if lag >= 0 else (a, b[-lag:])
        n = min(len(x), len(y))
        if n > 0:
            best = max(best, float(np.mean(np.sum(x[:n] * y[:n], axis=1))))
    return best


METRIC_DIRECTIONS: Dict[str, str] = {  # "higher" / "lower" is better; unlisted metrics have no direction
    "utmos": "higher", "content_cos_student": "higher", "content_cos_contentvec": "higher", "sim_target": "higher",
    "sim_target_minus_source": "higher", "sfm_3_10k": "lower", "comb50_db": "lower", "sim_source": "lower",
}


def metric_direction(name: str) -> Optional[str]:
    if name in METRIC_DIRECTIONS:
        return METRIC_DIRECTIONS[name]
    for k, v in METRIC_DIRECTIONS.items():
        if name.endswith("_" + k):
            return v
    return None


def paired_delta(new: Sequence[float], old: Sequence[float], direction: Optional[str] = None,
                 metric: Optional[str] = None) -> Dict[str, object]:
    """``new - old`` per clip. ``direction`` (or ``metric_direction(metric)``) = ``higher`` / ``lower``: ``n_improved``
    counts clips that moved in the better direction (e.g. LOWER SFM / Comb50 / source Sim)."""
    direction = direction or (metric_direction(metric) if metric else None)
    d = np.asarray(new, np.float64) - np.asarray(old, np.float64)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return {"n": 0, "direction": direction}
    se = float(d.std(ddof=1) / math.sqrt(d.size)) if d.size > 1 else float("nan")
    out: Dict[str, object] = {"n": int(d.size), "mean": float(d.mean()), "se": se, "n_positive": int((d > 0).sum()),
                              "direction": direction}
    if direction in ("higher", "lower"):
        out["n_improved"] = int((d > 0).sum() if direction == "higher" else (d < 0).sum())
    return out


class OnlinePitchTracker:
    """Exact port of Swift ``OnlinePitchTracker`` (P2: cap 12 st, 3 s history, 100 ms update, 200 ms acquire)."""

    def __init__(self, target_hz: float = 285.0, offset_st: float = 0.0, cap: float = 12.0, hist_s: float = 3.0,
                 update_ms: int = 100, acquire_ms: int = 200, smooth_ms: float = 300.0, min_conf: float = 0.30,
                 octave_reject: float = 0.75, fallback_hz: float = 180.0, frame_ms: int = 10):
        self.target_hz, self.offset, self.cap = float(target_hz), float(offset_st), float(cap)
        self.hist_frames = int(round(hist_s * 1000.0 / frame_ms))
        self.update_frames = max(1, int(round(update_ms / frame_ms)))
        self.acquire_frames = int(round(acquire_ms / frame_ms))
        self.alpha = 1.0 - math.exp(-frame_ms / (smooth_ms / 3.0))
        self.min_conf, self.octave_reject, self.fallback = min_conf, octave_reject, fallback_hz
        self.reset()

    def reset(self) -> None:
        self.hist: List = []
        self.t = 0
        self.median_hz: Optional[float] = None
        self.s_target = self._shift(self.fallback)
        self.s_app = self.s_target
        self.last_hz = self.fallback

    def _shift(self, med: float) -> float:
        base = min(max(_swift_round(12.0 * math.log2(self.target_hz / max(med, 50.0))), -self.cap), self.cap)
        return min(max(base + self.offset, -16.0), 16.0)

    def step(self, hz: np.ndarray, uv: np.ndarray, conf: np.ndarray) -> np.ndarray:
        out = np.zeros(len(hz), np.float32)
        for i in range(len(hz)):
            ht, ut, ct = float(hz[i]), float(uv[i]), float(conf[i])
            voiced = ut > 0.5 and math.isfinite(ht) and ht > 1.0
            while self.hist and self.hist[0][0] <= self.t - self.hist_frames:
                self.hist.pop(0)
            reliable = voiced and ct >= self.min_conf
            if reliable and self.median_hz is not None and abs(math.log2(ht / self.median_hz)) >= self.octave_reject:
                reliable = False
            if reliable:
                self.hist.append((self.t, math.log2(ht)))
                if self.median_hz is None:
                    self.median_hz = ht
                    self.s_target = self._shift(ht)
                    self.s_app = self.s_target
            if self.hist and self.t % self.update_frames == 0:
                vals = sorted(v for _, v in self.hist)
                mid = len(vals) // 2
                med_log = vals[mid] if len(vals) % 2 else 0.5 * (vals[mid - 1] + vals[mid])
                self.median_hz = 2.0 ** med_log
                self.s_target = self._shift(self.median_hz)
            if voiced:
                self.s_app = self.s_target if self.t < self.acquire_frames else self.s_app + self.alpha * (
                    self.s_target - self.s_app)
                self.last_hz = ht
            held = ht if voiced else self.last_hz
            out[i] = np.float32(min(max(held * 2.0 ** (self.s_app / 12.0), 50.0), 1100.0))
            self.t += 1
        return out


def _swift_round(x: float) -> float:
    """Swift ``Double.rounded()`` = round half away from zero."""
    return float(math.floor(x + 0.5)) if x >= 0 else -float(math.floor(-x + 0.5))
