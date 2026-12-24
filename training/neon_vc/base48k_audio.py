"""Stage 1A clip-level DSP for the ``mvc_v6_base_jp_48k`` curation (design v2 §1.2): pure numpy / scipy.

* :func:`condition_clip` -- DC removal, raw clipping + flat-top guards, -50 dBFS trim with a 100 ms margin, duration /
  active-ratio / active-RMS / crest guards, and peak (``0.9 / peak``) or active-RMS target normalisation with post-norm
  guards. Returns the decision, the reason and every statistic (so Stage 1B / packing re-derive identical audio from
  ``trim_start``, ``trim_end`` and ``gain``).
* :func:`spectral_features` -- paired-frame 48 kHz bandwidth / codec-HF-fill features (band ratios, brickwall slopes,
  voiced 8-16 kHz SFM, HF temporal modulation) on a noise-floor-subtracted Hann STFT aligned with the RMS frames.
* :func:`calibrate_gates` / :func:`apply_gates` -- ROC calibration on F0-stratified verified 48 kHz positives vs
  controlled 16 / 24 / 32 kHz down-up (+ codec, + down-up-then-codec) negatives, and the resulting fail-closed gate.
* :func:`canonical_audio_hash` -- raw-audio canonical hash shared by candidates and held-out benchmark clips.
* :func:`resample_linear_swift` -- exact port of Swift ``resampleLinear`` (``LiveAudioEngine`` / ``MVCLoRATrainer``).
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

SR = 48000
HOP = 480
RMS_WIN = 960
N_FFT = 2048
EPS = 1e-12

# --------------------------------------------------------------------------------------------- primitives


def db(x: np.ndarray | float) -> np.ndarray | float:
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-10))


def frame_rms(x: np.ndarray, win: int = RMS_WIN, hop: int = HOP) -> np.ndarray:
    """``center=True`` frame RMS (zero padding ``win // 2``): frame ``t`` is centred on sample ``hop * t``."""
    xp = np.pad(np.asarray(x, np.float64), (win // 2, win // 2))
    n = 1 + (len(xp) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    return np.sqrt(np.mean(xp[idx] ** 2, axis=1) + 1e-20)


def stft_power(x: np.ndarray, n_fft: int = N_FFT, hop: int = HOP) -> np.ndarray:
    """Hann ``|X(t, f)|^2`` with ``center=True`` (zero pad) -> ``[T, n_fft // 2 + 1]`` aligned to :func:`frame_rms`."""
    xp = np.pad(np.asarray(x, np.float64), (n_fft // 2, n_fft // 2))
    n = 1 + (len(xp) - n_fft) // hop
    win = np.hanning(n_fft + 1)[:-1]
    out = np.empty((n, n_fft // 2 + 1))
    for s in range(0, n, 256):  # bounded memory on 20 s clips
        e = min(n, s + 256)
        idx = np.arange(n_fft)[None, :] + hop * np.arange(s, e)[:, None]
        out[s:e] = np.abs(np.fft.rfft(xp[idx] * win, axis=1)) ** 2
    return out


def resample_linear_swift(x: np.ndarray, src_sr: float, dst_sr: float) -> np.ndarray:
    """Bit-faithful numpy port of Swift ``resampleLinear`` (float64 positions, float32 lerp, no anti-aliasing)."""
    x = np.asarray(x, np.float32)
    if x.size == 0:
        return x
    if abs(src_sr - dst_sr) < 1.0:
        return x
    n_out = max(1, int(round(x.size * dst_sr / src_sr)))
    ratio = (x.size - 1) / max(1, n_out - 1)
    pos = np.arange(n_out, dtype=np.float64) * ratio
    lo = pos.astype(np.int64)
    hi = np.minimum(x.size - 1, lo + 1)
    frac = (pos - lo).astype(np.float32)
    return x[lo] * (np.float32(1.0) - frac) + x[hi] * frac


def flat_top_fraction(x: np.ndarray, peak: float, min_run: int = 4, tol: float = 1e-6) -> float:
    """Fraction of samples inside runs of ``>= min_run`` equal-valued samples above ``0.5 * peak`` (flat-top clipping)."""
    x = np.asarray(x, np.float64)
    if x.size < min_run or peak <= 0:
        return 0.0
    cond = (np.abs(np.diff(x)) < tol) & (np.abs(x[1:]) > 0.5 * peak)  # cond[n-1] <-> sample pair (n-1, n)
    padded = np.concatenate([[False], cond, [False]]).astype(np.int8)
    d = np.diff(padded)
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    k = ends - starts  # a run of k equal steps covers k + 1 samples
    return float(np.sum(k[k + 1 >= min_run] + 1)) / float(x.size)


def _active_bounds(d: np.ndarray, trim_db: float) -> Optional[Tuple[int, int]]:
    pk = float(np.max(np.abs(d))) if d.size else 0.0
    if pk <= 0.0:
        return None
    act = np.flatnonzero(np.abs(d) >= pk * 10.0 ** (trim_db / 20.0))
    return int(act[0]), int(act[-1]) + 1


CANON_BANDS_HZ = ((0.0, 500.0), (500.0, 1000.0), (1000.0, 2000.0), (2000.0, 4000.0), (4000.0, 8000.0))


def canonical_audio_hash(x: np.ndarray, sr: int, trim_db: float = -50.0, step_db: float = 1.0,
                         floor_db: float = -70.0, max_iter: int = 16) -> str:
    """SHA-256 of a canonical fingerprint of RAW decoded mono audio (same function for candidates AND holdouts).

    1. DC offset = mean of the active region, solved as a fixed point (region <- ``|x - c| >= peak * 10^(trim_db/20)``,
       ``c <- mean(x[region])``) so it never sees leading / trailing padding (digital silence or a constant offset).
    2. Sample-exact trim to that region, then polyphase resample to 16 kHz (after the trim, so padding of any length is
       removed exactly), peak-normalise.
    3. Fingerprint = 5 band log-energies (0-0.5-1-2-4-8 kHz) of 20 ms Hann frames (hop 10 ms), relative to the
       loudest band-frame, floored at ``floor_db`` and quantised to ``step_db`` + the 16 kHz length.

    Bit-identical sample hashing is NOT stable under non-power-of-2 gain or DC offset (float32 rounding flips int16
    rounding on a few samples); the quantised band envelope is invariant at that error level while any real content
    difference changes hundreds of cells. Container / subtype, gain, silence padding and DC offset therefore map to the
    same hash. Lossy re-encodes are caught by the clip-level ECAPA holdout match (``leakage_check`` ``*_clip_drop``).
    """
    from scipy.signal import resample_poly

    x = np.asarray(x, np.float64).reshape(-1)
    c = float(np.median(x)) if x.size else 0.0
    bounds = _active_bounds(x - c, trim_db)
    for _ in range(max_iter):
        if bounds is None:
            break
        c = float(np.mean(x[bounds[0]:bounds[1]]))
        nb = _active_bounds(x - c, trim_db)
        if nb == bounds:
            break
        bounds = nb
    if bounds is None:
        return hashlib.sha256(b"canonical-v2:silent").hexdigest()
    y = x[bounds[0]:bounds[1]] - c
    if int(sr) != 16000:
        g = math.gcd(int(sr), 16000)
        y = resample_poly(y, 16000 // g, int(sr) // g)
    y = y / max(float(np.max(np.abs(y))), 1e-12)
    n = y.size
    win, hop = 320, 160
    yp = np.pad(y, (win // 2, win // 2))
    nf = 1 + (yp.size - win) // hop
    frames = yp[np.arange(win)[None, :] + hop * np.arange(nf)[:, None]] * np.hanning(win)[None]
    P = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    f = np.fft.rfftfreq(win, 1.0 / 16000)
    E = np.stack([P[:, (f >= lo) & (f < hi)].sum(1) for lo, hi in CANON_BANDS_HZ], 1)
    e_db = 10.0 * np.log10(E / max(float(E.max()), 1e-30) + 1e-30)
    q = np.floor(np.maximum(e_db, floor_db) / step_db).astype("<i2")
    return hashlib.sha256(b"canonical-v2:" + np.int64(n).tobytes() + q.tobytes()).hexdigest()


canonical_pcm_sha256 = canonical_audio_hash  # backwards-compatible name


def estimate_f0_median(x: np.ndarray, sr: int = SR, fmin: float = 60.0, fmax: float = 500.0) -> float:
    """Cheap normalised-autocorrelation median F0 (Hz, 0 when unvoiced) -- calibration F0 stratification only."""
    from scipy.signal import resample_poly

    y = np.asarray(x, np.float64)
    if int(sr) != 16000:
        g = math.gcd(int(sr), 16000)
        y = resample_poly(y, 16000 // g, int(sr) // g)
    win, hop = 640, 160
    if y.size < win:
        return 0.0
    n = 1 + (y.size - win) // hop
    frames = y[np.arange(win)[None, :] + hop * np.arange(n)[:, None]]
    frames = frames - frames.mean(1, keepdims=True)
    e = np.sum(frames ** 2, axis=1)
    act = e >= 10.0 ** (-3.0) * e.max() if e.size else e
    lo, hi = int(16000 / fmax), int(16000 / fmin)
    spec = np.fft.rfft(frames * np.hanning(win), n=2 * win, axis=1)
    ac = np.fft.irfft(np.abs(spec) ** 2, axis=1)[:, :win]
    ac = ac / np.maximum(ac[:, :1], 1e-12)
    lag = lo + np.argmax(ac[:, lo:hi], axis=1)
    peak = ac[np.arange(n), lag]
    voiced = act & (peak > 0.5)
    return float(np.median(16000.0 / lag[voiced])) if voiced.any() else 0.0


# --------------------------------------------------------------------------------------------- Stage 1A conditioning


@dataclass
class ConditionConfig:
    min_peak: float = 0.01
    hard_clip_level: float = 0.995
    max_hard_clip_frac: float = 0.005
    max_flat_top_frac: float = 0.001
    trim_db: float = -50.0
    margin: int = 4800
    min_dur_s: float = 1.0
    max_dur_s: float = 20.0
    min_active_ratio: float = 0.35
    min_active_rms_db: float = -38.0
    max_crest: float = 18.0
    norm_mode: str = "peak"  # "peak" (0.9 / peak, default) or "active_rms" (pilot ablation)
    peak_target: float = 0.9
    active_rms_target_db: float = -20.0
    active_rms_ceiling: float = 0.92
    post_rms_range_db: Tuple[float, float] = (-28.0, -10.0)


@dataclass
class ConditionResult:
    ok: bool
    reason: str
    stats: Dict[str, float] = field(default_factory=dict)
    trim_start: int = 0
    trim_end: int = 0
    gain: float = 1.0
    dc: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def active_stats(x: np.ndarray) -> Tuple[float, float, np.ndarray]:
    """``(active_ratio, active_rms_db, active_mask)`` with the relative-to-clip active frame mask."""
    r = db(frame_rms(x))
    thr = max(-45.0, float(np.percentile(r, 90)) - 15.0) if r.size else -45.0
    mask = r >= thr
    if not mask.any():
        return 0.0, -120.0, mask
    rms = float(np.sqrt(np.mean(frame_rms(x)[mask] ** 2)))
    return float(mask.mean()), float(db(rms)), mask


def condition_clip(x: np.ndarray, sr: int, cfg: ConditionConfig = ConditionConfig()) -> ConditionResult:
    """Stage 1A physical checks + normalisation decision (does NOT apply the spectral gate)."""
    if sr != SR:
        return ConditionResult(False, f"sr_{sr}")
    x = np.asarray(x, np.float64)
    if x.ndim != 1 or x.size < SR * cfg.min_dur_s:
        return ConditionResult(False, "too_short_raw")
    dc = float(x.mean())
    x = x - dc
    peak = float(np.max(np.abs(x)))
    st: Dict[str, float] = {"raw_peak": peak}
    if peak < cfg.min_peak:
        return ConditionResult(False, "low_peak", st, dc=dc)
    st["hard_clip_frac"] = float(np.mean(np.abs(x + dc) >= cfg.hard_clip_level))
    if st["hard_clip_frac"] > cfg.max_hard_clip_frac:
        return ConditionResult(False, "hard_clipping", st, dc=dc)
    st["flat_top_frac"] = flat_top_fraction(x, peak)
    if st["flat_top_frac"] > cfg.max_flat_top_frac:
        return ConditionResult(False, "flat_top_clipping", st, dc=dc)
    act = np.flatnonzero(db(frame_rms(x)) >= cfg.trim_db)
    if act.size == 0:
        return ConditionResult(False, "silent", st, dc=dc)
    a = max(0, int(act[0]) * HOP - RMS_WIN // 2 - cfg.margin)
    b = min(x.size, int(act[-1]) * HOP + RMS_WIN // 2 + cfg.margin)
    n = (b - a) // HOP * HOP  # whole 10 ms frames
    b = a + n
    y = x[a:b]
    st["dur_s"] = n / SR
    if not cfg.min_dur_s <= st["dur_s"] <= cfg.max_dur_s:
        return ConditionResult(False, "duration", st, a, b, dc=dc)
    ratio, arms_db, _ = active_stats(y)
    ypk = float(np.max(np.abs(y)))
    st.update(active_ratio=ratio, active_rms_db=arms_db, crest=ypk / max(10 ** (arms_db / 20.0), 1e-10))
    if ratio < cfg.min_active_ratio:
        return ConditionResult(False, "active_ratio", st, a, b, dc=dc)
    if arms_db < cfg.min_active_rms_db:
        return ConditionResult(False, "active_rms", st, a, b, dc=dc)
    if st["crest"] > cfg.max_crest:
        return ConditionResult(False, "crest", st, a, b, dc=dc)
    if cfg.norm_mode == "peak":
        gain = cfg.peak_target / ypk
    elif cfg.norm_mode == "active_rms":
        gain = min(10 ** ((cfg.active_rms_target_db - arms_db) / 20.0), cfg.active_rms_ceiling / ypk)
    else:
        raise ValueError(f"unknown norm_mode {cfg.norm_mode!r}")
    st["post_active_rms_db"] = arms_db + float(db(gain))
    st["post_peak"] = ypk * gain
    lo, hi = cfg.post_rms_range_db
    if not lo <= st["post_active_rms_db"] <= hi:
        return ConditionResult(False, "post_norm_rms", st, a, b, gain, dc)
    return ConditionResult(True, "ok", st, a, b, float(gain), dc)


def apply_conditioning(x: np.ndarray, res: Mapping) -> np.ndarray:
    """Re-derive the conditioned float32 waveform from a stored :class:`ConditionResult` dict."""
    y = (np.asarray(x, np.float64) - float(res["dc"]))[int(res["trim_start"]):int(res["trim_end"])]
    return np.clip(y * float(res["gain"]), -1.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------------------------- spectral features

BANDS = {"core": (1000.0, 6000.0), "r_8_12": (8000.0, 12000.0), "r_12_16": (12000.0, 16000.0),
         "r_16_20": (16000.0, 20000.0)}
# "min": reject when below threshold; "max": reject when above. The SFM features are "min": on real 48 kHz speech the
# voiced-frame spectral flatness of 8-20 kHz is high (noise-like floor), while band-limited / AAC audio collapses toward 0.
FEATURE_DIRECTIONS = {
    "r_8_12_db": "min", "r_12_16_db": "min", "r_16_20_db": "min",
    "drop_8k_db": "max", "drop_12k_db": "max", "drop_16k_db": "max",
    "sfm_voiced_8_16": "min", "sfm_voiced_16_20": "min", "tmod_8_16": "min",
}
GATES_VERSION = 2  # v2: + sfm_voiced_16_20, F0-stratified group budgets, speaker-level gates, codec cohorts
# (calibration-only fixes -- per-class AUC enabling, SFM "min" direction, diagnostic classes -- do not change the schema)


def _band(freqs: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (freqs >= lo) & (freqs < hi)


def spectral_features(x: np.ndarray, sr: int = SR, min_active: int = 10, min_voiced: int = 5) -> Dict[str, float]:
    """Paired-frame bandwidth features on the noise-floor-subtracted spectrum (``nan`` = not evaluable).

    ``status`` is ``ok``, ``insufficient_active_frames`` (< ``min_active`` active frames) -- callers must reject.
    ``sfm_voiced_8_16`` / ``sfm_voiced_16_20`` use a cheap voicing proxy (``E[80-1000 Hz] > E[1-8 kHz]`` on active
    frames); with fewer than ``min_voiced`` qualifying frames they are ``nan`` and simply not used by the gate.
    """
    P = stft_power(x)
    r = db(frame_rms(x))
    T = min(P.shape[0], r.shape[0])
    P, r = P[:T], r[:T]
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / sr)
    out: Dict[str, float] = {k: float("nan") for k in FEATURE_DIRECTIONS}
    thr = max(-45.0, float(np.percentile(r, 90)) - 15.0)
    active = np.flatnonzero(r >= thr)
    out["n_active"] = float(active.size)
    if active.size < min_active:
        out["status"] = "insufficient_active_frames"  # type: ignore[assignment]
        return out
    quiet = np.argsort(P.sum(1))[:max(1, int(round(0.2 * T)))]
    noise = np.percentile(P[quiet], 10, axis=0)
    Pc = np.maximum(P - noise[None, :], 0.0)
    e_act = Pc[active].sum(1)
    top = active[e_act >= np.percentile(e_act, 70)]
    core = Pc[top][:, _band(freqs, *BANDS["core"])].sum(1) + EPS
    for name in ("r_8_12", "r_12_16", "r_16_20"):
        band = Pc[top][:, _band(freqs, *BANDS[name])].sum(1)
        out[f"{name}_db"] = float(np.median(10.0 * np.log10(band / core + EPS)))
    for fc in (8000.0, 12000.0, 16000.0):
        below = Pc[top][:, _band(freqs, fc - 2000.0, fc)].mean()
        above = Pc[top][:, _band(freqs, fc + 500.0, fc + 2500.0)].mean()
        out[f"drop_{int(fc / 1000)}k_db"] = float(10.0 * np.log10((below + EPS) / (above + EPS)))
    low = P[active][:, _band(freqs, 80.0, 1000.0)].sum(1)
    mid = P[active][:, _band(freqs, 1000.0, 8000.0)].sum(1)
    voiced = active[low > mid]
    hb = _band(freqs, 8000.0, 16000.0)
    if voiced.size >= min_voiced:
        for key, band in (("sfm_voiced_8_16", hb), ("sfm_voiced_16_20", _band(freqs, 16000.0, 20000.0))):
            Pv = P[voiced][:, band] + EPS
            out[key] = float(np.mean(np.exp(np.mean(np.log(Pv), axis=1)) / np.mean(Pv, axis=1)))
    hb_db = 10.0 * np.log10(Pc[active][:, hb].sum(1) + EPS)
    out["tmod_8_16"] = float(np.std(np.diff(hb_db))) if active.size > 2 else float("nan")
    out["status"] = "ok"  # type: ignore[assignment]
    return out


# --------------------------------------------------------------------------------------------- calibration / gating


def down_up(x: np.ndarray, mid_sr: int, sr: int = SR) -> np.ndarray:
    """Controlled negative: polyphase sinc resample ``sr -> mid_sr -> sr`` (hidden-upsample simulation)."""
    from scipy.signal import resample_poly

    g = math.gcd(sr, mid_sr)
    y = resample_poly(np.asarray(x, np.float64), mid_sr // g, sr // g)
    y = resample_poly(y, sr // g, mid_sr // g)
    return y[:len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))


def _auc(pos: np.ndarray, neg: np.ndarray, direction: str) -> float:
    """P(score_pos ranks 'more real' than score_neg); ties count 0.5."""
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    p, n = (pos, neg) if direction == "min" else (-pos, -neg)
    gt = (p[:, None] > n[None, :]).mean()
    eq = (p[:, None] == n[None, :]).mean()
    return float(gt + 0.5 * eq)


def calibrate_gates(pos_feats: Sequence[Mapping[str, float]], neg_feats: Mapping[str, Sequence[Mapping[str, float]]],
                    max_frr: float = 0.03, min_auc: float = 0.85, pos_groups: Optional[Sequence[str]] = None,
                    required_groups: Sequence[str] = (), required_neg_classes: Sequence[str] = (),
                    min_per_class: int = 1, max_group_frr: Optional[float] = None,
                    min_neg_rejection: float = 0.99,
                    diagnostic_neg_classes: Sequence[str] = ()) -> Dict[str, object]:
    """Per-feature thresholds with a Bonferroni-split false-rejection budget over discriminative features only.

    ``pos_groups`` (e.g. F0 bins) makes the budget group-specific: each threshold is the most permissive of the
    per-group quantiles, so EVERY group (incl. low-F0 male voices) stays within ``max_group_frr``. ``meets_targets`` is
    false (fail-closed) when a required group / negative class is missing or has fewer than ``min_per_class`` members,
    a group exceeds its budget, or any negative class is rejected below ``min_neg_rejection``; reasons are listed in
    ``failures``.

    Feature enabling is **per negative class**: band-cutoff detectors (``drop_*``, ``r_*``) only separate the class whose
    cutoff they sit on, so a pooled AUC over all classes dilutes them to ~0.5-0.75. A feature is enabled when its best
    per-class AUC (``max_class_auc``, over non-diagnostic classes) is >= ``min_auc``. ``auc`` keeps the pooled AUC for
    reference and ``per_class_auc`` lists every class (diagnostics included).

    ``diagnostic_neg_classes`` (e.g. fullband perceptual codecs that no bandwidth gate can reject) are still scored in
    ``report`` and still count for ``missing_negative_class``, but never produce ``negative_rejection`` failures and
    never drive feature enabling.
    """
    diagnostic = set(diagnostic_neg_classes)
    groups = list(pos_groups) if pos_groups is not None else ["all"] * len(pos_feats)
    if len(groups) != len(pos_feats):
        raise ValueError("pos_groups must align with pos_feats")
    max_group_frr = max_frr if max_group_frr is None else max_group_frr
    feats: Dict[str, Dict[str, object]] = {}
    neg_all = [f for fs in neg_feats.values() for f in fs]
    usable = []

    def _vals(fs: Sequence[Mapping[str, float]], name: str) -> np.ndarray:
        return np.array([f[name] for f in fs if np.isfinite(f.get(name, np.nan))], np.float64)

    for name, direction in FEATURE_DIRECTIONS.items():
        pv = _vals(pos_feats, name)
        per_class = {cls: _auc(pv, _vals(fs, name), direction) for cls, fs in sorted(neg_feats.items())}
        gate_aucs = [a for cls, a in per_class.items() if cls not in diagnostic and np.isfinite(a)]
        max_class_auc = max(gate_aucs) if gate_aucs else float("nan")
        feats[name] = {"direction": direction, "auc": _auc(pv, _vals(neg_all, name), direction),
                       "max_class_auc": max_class_auc, "per_class_auc": per_class,
                       "enabled": bool(np.isfinite(max_class_auc) and max_class_auc >= min_auc)}
        if feats[name]["enabled"]:
            usable.append(name)
    budget = max_frr / max(1, len(usable))
    for name in usable:
        lo = feats[name]["direction"] == "min"
        qs = []
        for g in sorted(set(groups)):
            pv = np.array([f[name] for f, gg in zip(pos_feats, groups)
                           if gg == g and np.isfinite(f.get(name, np.nan))], np.float64)
            if pv.size:  # snap to an observed positive value (small-n safe)
                qs.append(float(np.quantile(pv, budget if lo else 1.0 - budget, method="lower" if lo else "higher")))
        feats[name]["threshold"] = min(qs) if lo else max(qs)
    gates: Dict[str, object] = {"version": GATES_VERSION, "features": feats, "max_frr": max_frr, "min_auc": min_auc}
    pos_rej = [not apply_gates(f, gates)[0] for f in pos_feats]
    by_group: Dict[str, Dict[str, object]] = {}
    for g in sorted(set(groups) | set(required_groups)):
        r = [rj for rj, gg in zip(pos_rej, groups) if gg == g]
        by_group[g] = {"n": len(r), "false_rejection": float(np.mean(r)) if r else None}
    report: Dict[str, object] = {"positives": {"n": len(pos_feats),
                                               "false_rejection": float(np.mean(pos_rej)) if pos_rej else None,
                                               "by_group": by_group}}
    for cls in sorted(set(neg_feats) | set(required_neg_classes)):
        fs = neg_feats.get(cls, [])
        rej = [not apply_gates(f, gates)[0] for f in fs]
        report[cls] = {"n": len(fs), "rejection": float(np.mean(rej)) if rej else None,
                       "diagnostic": cls in diagnostic}
    failures: List[str] = []
    frr = report["positives"]["false_rejection"]
    if frr is None or frr > max_frr:
        failures.append(f"positive_frr:{frr}")
    for g, v in by_group.items():
        if g in required_groups and v["n"] < min_per_class:
            failures.append(f"missing_group:{g}:{v['n']}")
        elif v["false_rejection"] is not None and v["false_rejection"] > max_group_frr:
            failures.append(f"group_frr:{g}:{v['false_rejection']:.3f}")
    neg_classes = [k for k in report if k != "positives"]
    if not neg_classes:
        failures.append("no_negatives")
    for cls in neg_classes:
        v = report[cls]
        if cls in required_neg_classes and v["n"] < min_per_class:
            failures.append(f"missing_negative_class:{cls}:{v['n']}")
        elif cls not in diagnostic and v["rejection"] is not None and v["rejection"] < min_neg_rejection:
            failures.append(f"negative_rejection:{cls}:{v['rejection']:.3f}")
    gates["report"] = report
    gates["failures"] = failures
    gates["meets_targets"] = not failures
    return gates


def apply_gates(feat: Mapping[str, float], gates: Mapping) -> Tuple[bool, List[str]]:
    """``(keep, failed_feature_names)``. Clips without enough active frames always fail (fail-closed)."""
    if feat.get("status") != "ok":
        return False, [str(feat.get("status", "no_features"))]
    failed = []
    for name, g in gates["features"].items():
        if not g.get("enabled") or "threshold" not in g:
            continue
        v = feat.get(name, float("nan"))
        if not np.isfinite(v):
            continue  # not evaluable on this clip (e.g. no voiced proxy frames)
        if (g["direction"] == "min" and v < g["threshold"]) or (g["direction"] == "max" and v > g["threshold"]):
            failed.append(name)
    return not failed, failed


def speaker_median_features(feats: Sequence[Mapping[str, float]]) -> Dict[str, float]:
    """Per-speaker median of each gate feature (``status`` ok when any clip contributed)."""
    out: Dict[str, float] = {}
    for name in FEATURE_DIRECTIONS:
        v = np.array([f[name] for f in feats if np.isfinite(f.get(name, np.nan))], np.float64)
        out[name] = float(np.median(v)) if v.size else float("nan")
    out["status"] = "ok" if feats else "no_clips"  # type: ignore[assignment]
    return out


def default_gates_for_smoke_test() -> Dict[str, object]:
    """Uncalibrated, permissive clip + speaker gates (only the > 16 kHz ratio) -- for synthetic smoke tests ONLY."""
    feats = {"r_16_20_db": {"direction": "min", "threshold": -45.0, "enabled": True}}
    return {"version": GATES_VERSION, "features": feats, "speaker": {"features": dict(feats)}, "uncalibrated": True}


def summarize_features(values: Sequence[float]) -> Optional[Dict[str, float]]:
    v = np.asarray([x for x in values if np.isfinite(x)], np.float64)
    if v.size == 0:
        return None
    return {"n": int(v.size), "p5": float(np.percentile(v, 5)), "p50": float(np.median(v)),
            "p95": float(np.percentile(v, 95))}
