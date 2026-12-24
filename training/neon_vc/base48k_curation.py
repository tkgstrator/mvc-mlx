"""Stage 1.0 / 1A / holdout helpers for ``scripts/curate_base48k_jp.py`` (design v2 §1.1-1.2), importable for tests.

* :func:`load_manifest_jobs` -- validates non-null, non-empty, globally unique ``clip_id`` s BEFORE Stage 1A and assigns
  an internal unique ``uid`` used for dedup / split / packing.
* :func:`stage1a_one` -- physical guards + conditioning + spectral features; the raw SHA-256 and the canonical hash
  (:func:`neon_vc.base48k_audio.canonical_audio_hash`) are computed on the RAW decoded mono audio, exactly like holdouts.
* :func:`load_holdouts` -- fail-closed benchmark inventory (existing dirs, non-empty matching WAVs, finite non-zero
  embeddings) computed BEFORE the corpus is processed.
* :func:`apply_spectral_gate` -- speaker-level gate on medians of ALL physically eligible clips, THEN clip-level gate.
* :func:`calibrate` -- F0-stratified positives, down-up / codec / down-up+codec negatives, group-specific budgets,
  separate speaker-level thresholds; incomplete cohorts fail closed.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from neon_vc import base48k_audio as A
from neon_vc import base48k_speaker as S

HOLDOUT_NAMES = ("zhezhi_48k", "eval_inputs")
CODECS = (("opus", "24k"), ("mp3", "64k"), ("m4a", "64k"))
DOWN_UP_MIDS = (16000, 24000, 32000)
# Fullband Opus (24 kbps) keeps 0-20 kHz energy and the 16-20 kHz noise floor, so NO bandwidth gate can reject it at
# 99 % with <= 3 % FRR: it is generated, scored and reported but excluded from the hard negative-rejection targets.
# Band-limited cohorts (down_up_*, down*k_codec_*) and mp3 / m4a stay hard-gated.
DIAGNOSTIC_NEG_CLASSES = ("codec_opus", "down32k_codec_opus")
MIN_NEG_REJECTION = 0.95


def read_mono(path: Path) -> Tuple[np.ndarray, int]:
    import soundfile as sf

    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return x.mean(1), int(sr)


def read_clip_raw_and_mono(job_or_rec: Mapping, with_raw: bool = True) -> Tuple[bytes, np.ndarray, int]:
    """``(raw_bytes, mono float32, sr)`` for a manifest job / Stage-1A record.

    PCM-shard rows (``pcm_offset`` + ``pcm_length`` present, in 48 kHz samples) seek into ``<path>`` (raw int16 LE mono
    48 kHz) and decode exactly that slice; otherwise the file at ``path`` is read whole and decoded by ``soundfile``.
    ``with_raw=False`` skips the raw bytes of whole files (returned as ``b""``) when only the audio is needed.
    """
    path = Path(job_or_rec["path"])
    off, n = job_or_rec.get("pcm_offset"), job_or_rec.get("pcm_length")
    if off is not None and n is not None:
        off, n = int(off), int(n)
        with open(path, "rb") as f:
            f.seek(off * 2)
            raw = f.read(n * 2)
        if len(raw) != n * 2:
            raise ValueError(f"short PCM read in {path}: wanted {n * 2} bytes at {off * 2}, got {len(raw)}")
        return raw, np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0, A.SR
    raw = path.read_bytes() if with_raw else b""
    x, sr = read_mono(path)
    return raw, x, sr


class Progress:
    """Concise ``flush=True`` progress lines every ``max(1, min(every, total // 10))`` items (and at the end)."""

    def __init__(self, tag: str, total: int, every: int = 10000):
        self.tag, self.total = tag, int(total)
        self.step = max(1, min(int(every), self.total // 10 or 1))
        self.last = 0

    def update(self, done: int) -> None:
        if done >= self.total or done - self.last >= self.step:
            self.last = done
            print(f"[{self.tag}] {done}/{self.total} ({100.0 * done / max(1, self.total):.0f}%)", flush=True)


def pack_name(spk: str) -> str:
    return spk.rsplit("-", 1)[0] if "-" in spk else spk


def f0_group(f0: float) -> str:
    b = S.f0_bin(f0)
    return "f0_unbinned" if b is None else f"f0bin{b}_{int(S.F0_BINS[b][0])}_{int(S.F0_BINS[b][1])}"


F0_GROUPS = tuple(f0_group(lo) for lo, _ in S.F0_BINS)  # f0bin0_85_145 (low-F0 male) ... f0bin3_265_360


# --------------------------------------------------------------------------------------------- manifest (C3)


def _parse_manifest_row(m, root: Path, path_key: str, spk_key: str, clip_id_key: str) -> Tuple[Optional[str], Dict]:
    """Normalise one manifest row to ``(clip_id | None, {"spk", "path", "orig_sr", ["pcm_offset", "pcm_length"]})``.

    Two formats are auto-detected: JSON objects (``clip_id`` / ``path`` / ``speaker`` / ``orig_sr``) and the PCM-shard
    lists ``[shard_name, sample_offset, sample_len, speaker_id, hash_hex, orig_sr]`` (``manifest_game48.jsonl``) whose
    audio is ``<root>/<shard_name>.pcm`` (raw int16 LE mono 48 kHz, offsets / lengths in samples). Malformed rows give
    ``clip_id None`` (reported by the caller).
    """
    if isinstance(m, list):
        try:
            shard, off, n, spk, h, osr = m
            if not (isinstance(shard, str) and shard.strip() and isinstance(h, str)):
                return None, {}
            off, n, osr = int(off), int(n), int(osr)
            if off < 0 or n <= 0:
                return None, {}
        except (TypeError, ValueError):
            return None, {}
        cid = f"{shard}:{off}:{n}:{h[:12]}"
        return cid, {"spk": str(spk), "path": str(Path(root) / f"{shard}.pcm"), "orig_sr": osr,
                     "pcm_offset": off, "pcm_length": n}
    if not isinstance(m, dict):
        return None, {}
    cid = m.get(clip_id_key)
    if cid is None or not isinstance(cid, (str, int)) or not str(cid).strip():
        return None, {}
    p = Path(m[path_key])
    return str(cid), {"spk": str(m[spk_key]), "path": str(p if p.is_absolute() else Path(root) / p),
                      "orig_sr": int(m.get("orig_sr", 0))}


def load_manifest_jobs(manifest: Path, root: Path, path_key: str, spk_key: str, cond: Mapping,
                       clip_id_key: str = "clip_id", limit: int = 0) -> List[Dict]:
    """Parse + validate the manifest (JSON-object rows or ``manifest_game48.jsonl`` list rows, auto-detected per row).
    Every row needs a non-null, non-empty, globally unique ``clip_id`` (all rows, not just 48 kHz ones; list rows get
    ``shard:offset:len:hash[:12]``); violations raise ``ValueError`` listing the offending lines. Only
    ``orig_sr == 48000`` rows become jobs."""
    rows, bad, seen, dup = [], [], {}, []
    with open(manifest) as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            cid, rec = _parse_manifest_row(json.loads(line), root, path_key, spk_key, clip_id_key)
            if cid is None:
                bad.append(i + 1)
                continue
            if cid in seen:
                dup.append(f"{cid!r} (lines {seen[cid]} and {i + 1})")
            else:
                seen[cid] = i + 1
            rows.append((i, cid, rec))
    if bad:
        raise ValueError(f"manifest rows with null / empty {clip_id_key!r}: lines {bad[:20]} ({len(bad)} total)")
    if dup:
        raise ValueError(f"duplicate {clip_id_key!r} values: {dup[:20]} ({len(dup)} total)")
    jobs = []
    for i, cid, rec in rows:
        if rec["orig_sr"] != 48000:
            continue
        job = {"uid": f"u{i:09d}", "clip_id": cid, "spk": rec["spk"], "path": rec["path"], "cond": dict(cond)}
        if "pcm_offset" in rec:
            job.update(pcm_offset=rec["pcm_offset"], pcm_length=rec["pcm_length"])
        jobs.append(job)
        if limit and len(jobs) >= limit:
            break
    return jobs


def load_manifest_items(manifest: Path, root: Path, path_key: str = "path", spk_key: str = "speaker",
                        clip_id_key: str = "clip_id") -> List[Dict]:
    """All native 48 kHz manifest rows as ``{"path", "speaker", ["pcm_offset", "pcm_length"]}`` (calibration input)."""
    items = []
    with open(manifest) as f:
        for line in f:
            if not line.strip():
                continue
            cid, rec = _parse_manifest_row(json.loads(line), root, path_key, spk_key, clip_id_key)
            if cid is None or rec["orig_sr"] != 48000:
                continue
            it = {"path": rec["path"], "speaker": rec["spk"]}
            if "pcm_offset" in rec:
                it.update(pcm_offset=rec["pcm_offset"], pcm_length=rec["pcm_length"])
            items.append(it)
    return items


# --------------------------------------------------------------------------------------------- Stage 1A (C2)


def stage1a_one(job: Dict) -> Dict:
    path = Path(job["path"])
    rec = {"uid": job["uid"], "clip_id": job["clip_id"], "spk": job["spk"], "path": str(path)}
    if "pcm_offset" in job:  # PCM-shard slice: later stages re-read it through read_clip_raw_and_mono
        rec.update(pcm_offset=int(job["pcm_offset"]), pcm_length=int(job["pcm_length"]))
    try:
        raw, x, sr = read_clip_raw_and_mono(job)
    except Exception as e:  # noqa: BLE001
        return {**rec, "ok": False, "reason": f"read_error:{type(e).__name__}"}
    res = A.condition_clip(x, sr, A.ConditionConfig(**job["cond"]))
    # both hashes from the RAW decoded mono audio, before candidate-only trim / truncation / normalisation
    rec.update(res.to_dict(), raw_sha256=hashlib.sha256(raw).hexdigest(), canon_sha256=A.canonical_audio_hash(x, sr))
    if res.ok:
        rec["feat"] = A.spectral_features(A.apply_conditioning(x, res.to_dict()))
    return rec


def run_stage1a(jobs: List[Dict], workers: int) -> List[Dict]:
    prog, out = Progress("stage1a", len(jobs)), []
    if workers <= 1:
        for j in jobs:
            out.append(stage1a_one(j))
            prog.update(len(out))
        return out
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(stage1a_one, jobs, chunksize=64):
            out.append(r)
            prog.update(len(out))
    return out


# --------------------------------------------------------------------------------------------- holdouts (C1)


def holdout_hashes_for(path: Path) -> Tuple[set, np.ndarray, int]:
    """``({raw sha256, canonical hash}, mono audio, sr)`` for one held-out clip (same functions as candidates)."""
    raw = path.read_bytes()
    x, sr = read_mono(path)
    return {hashlib.sha256(raw).hexdigest(), A.canonical_audio_hash(x, sr)}, x, sr


def load_holdouts(dirs: Mapping[str, Optional[str]], embed: Callable[[np.ndarray], np.ndarray],
                  to16: Callable[[np.ndarray, int], np.ndarray], required: bool,
                  min_clips: Optional[Mapping[str, int]] = None) -> Tuple[Dict, set, Dict]:
    """Embed + hash every held-out benchmark clip BEFORE the corpus is processed.

    ``required``: every named dir must exist, contain ``>= min_clips[name]`` (default 1) ``*.wav`` files, and every clip
    must yield a finite, non-zero embedding; otherwise ``RuntimeError`` (fail-closed). Returns
    ``(embeddings {name: [N, D]}, hashes, checks {name: {...}})``.
    """
    embs, hashes, checks = {}, set(), {}
    for name, d in dirs.items():
        chk = {"dir": d, "exists": bool(d) and Path(d).is_dir(), "n_wav": 0, "n_embedded": 0, "ok": False}
        checks[name] = chk
        if not chk["exists"]:
            if required:
                raise RuntimeError(f"fail-closed: holdout {name} dir {d!r} does not exist")
            continue
        paths = sorted(Path(d).rglob("*.wav"))
        chk["n_wav"] = len(paths)
        need = int((min_clips or {}).get(name, 1))
        if len(paths) < max(1, need):
            if required:
                raise RuntimeError(f"fail-closed: holdout {name} has {len(paths)} .wav files < {max(1, need)}")
            continue
        E = []
        for p in paths:
            hs, x, sr = holdout_hashes_for(p)
            hashes |= hs
            e = np.asarray(embed(to16(x, sr)), np.float64).reshape(-1)
            if not np.all(np.isfinite(e)) or float(np.linalg.norm(e)) < 1e-8:
                if required:
                    raise RuntimeError(f"fail-closed: holdout {name} clip {p} has a non-finite / zero embedding")
                continue
            E.append(e)
        chk["n_embedded"] = len(E)
        chk["ok"] = len(E) == len(paths) and len(E) >= max(1, need)
        embs[name] = np.stack(E) if E else np.zeros((0, 1))
    return embs, hashes, checks


def purity_verified(smoke: bool, emb_name: str, gates: Mapping, holdout_checks: Mapping,
                    leakage_checked: Mapping[str, Sequence[str]]) -> Dict[str, object]:
    """``purity_verified`` is true only if EVERY required check actually ran and passed."""
    reasons = []
    if smoke:
        reasons.append("smoke_test")
    if emb_name == "unverified-smoke-test":
        reasons.append("unverified_embedder")
    if gates.get("uncalibrated") or not gates.get("meets_targets") or not gates.get("complete"):
        reasons.append("spectral_gate_not_calibrated")
    if not (gates.get("speaker") or {}).get("meets_targets"):
        reasons.append("speaker_gate_not_calibrated")
    for name in HOLDOUT_NAMES:
        if not (holdout_checks.get(name) or {}).get("ok"):
            reasons.append(f"holdout_unchecked:{name}")
    for spk, names in leakage_checked.items():
        missing = [n for n in HOLDOUT_NAMES if n not in names]
        if missing:
            reasons.append(f"leakage_unchecked:{spk}:{','.join(missing)}")
            break
    return {"purity_verified": not reasons, "unverified_reasons": reasons}


# --------------------------------------------------------------------------------------------- spectral gate (M2)


def apply_spectral_gate(recs: List[Dict], gates: Mapping) -> Dict[str, object]:
    """Speaker-level gate on the median over ALL physically eligible clips (``ok`` after Stage 1A), then clip gate."""
    spk_gates = gates.get("speaker") or gates
    by_spk = defaultdict(list)
    for r in recs:
        if r.get("ok"):
            by_spk[r["spk"]].append(r["feat"])
    rejected = {}
    for spk, feats in by_spk.items():
        keep, failed = A.apply_gates(A.speaker_median_features(feats), spk_gates)
        if not keep:
            rejected[spk] = failed
    for r in recs:
        if not r.get("ok"):
            continue
        if r["spk"] in rejected:
            r.update(ok=False, reason="spectral_speaker:" + ",".join(rejected[r["spk"]]))
            continue
        keep, failed = A.apply_gates(r["feat"], gates)
        if not keep:
            r.update(ok=False, reason="spectral_clip:" + ",".join(failed))
    return {"speakers_rejected": len(rejected), "speakers_evaluated": len(by_spk)}


# --------------------------------------------------------------------------------------------- calibration (M3)


def codec_roundtrip(x: np.ndarray, codec: str, bitrate: str) -> Optional[np.ndarray]:
    if shutil.which("ffmpeg") is None:
        return None
    import soundfile as sf

    with tempfile.TemporaryDirectory() as td:
        src, enc, dec = Path(td) / "a.wav", Path(td) / f"b.{codec}", Path(td) / "c.wav"
        sf.write(src, np.clip(x, -1.0, 1.0), A.SR, subtype="PCM_16")
        cmd = ["ffmpeg", "-loglevel", "error", "-y"]
        if subprocess.run(cmd + ["-i", str(src), "-b:a", bitrate, str(enc)]).returncode != 0:
            return None
        if subprocess.run(cmd + ["-i", str(enc), "-ar", str(A.SR), "-ac", "1", str(dec)]).returncode != 0:
            return None
        y, _ = read_mono(dec)
    return y[:len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))


def required_negative_classes(codec: bool = True) -> List[str]:
    out = [f"down_up_{m // 1000}k" for m in DOWN_UP_MIDS]
    if codec:
        out += [f"codec_{c}" for c, _ in CODECS]
        out += [f"down{m // 1000}k_codec_{c}" for m in DOWN_UP_MIDS for c, _ in CODECS]
    return out


def select_positives(paths: Sequence[Path], per_group: int, max_scan: int, cond: A.ConditionConfig) -> List[Dict]:
    """F0-stratified positive selection: scan in sorted-path order, keep at most ``per_group`` per F0 bin."""
    items = [{"path": str(p), "speaker": p.parent.name} for p in sorted(paths)]
    return select_positive_items(items, per_group, max_scan, cond)


def strided_scan_order(n: int, max_scan: int, seed: int = 2026) -> List[int]:
    """Deterministic scan order over ``n`` items: ``<= max_scan`` evenly strided indices (all of them if ``n`` fits),
    shuffled with a fixed seed so an early stop (all F0 bins full) still samples the whole manifest, not its head."""
    idx = np.arange(n) if not max_scan or n <= max_scan else np.unique(np.linspace(0, n - 1, max_scan).astype(np.int64))
    return [int(i) for i in np.random.default_rng(seed).permutation(idx)]


def select_positive_items(items: Sequence[Mapping], per_group: int, max_scan: int, cond: A.ConditionConfig,
                          order: Optional[Sequence[int]] = None, max_per_speaker: int = 0) -> List[Dict]:
    """F0-stratified selection over ``{"path", "speaker", ["pcm_offset", "pcm_length"]}`` items (whole wav files or
    PCM-shard slices), scanned in ``order`` (default: given order, ``max_scan`` items). Keeps at most ``per_group`` per
    F0 bin and (when ``max_per_speaker``) at most that many per speaker, so every bin sees many speakers."""
    taken: Dict[str, int] = defaultdict(int)
    per_spk: Dict[str, int] = defaultdict(int)
    out = []
    scan = list(order) if order is not None else list(range(min(len(items), max_scan or len(items))))
    prog = Progress("calibrate-scan", len(scan), every=500)
    for k, i in enumerate(scan, 1):
        it = items[i]
        prog.update(k)
        if max_per_speaker and per_spk[it["speaker"]] >= max_per_speaker:
            continue
        try:
            _, x, sr = read_clip_raw_and_mono(it, with_raw=False)
        except Exception:  # noqa: BLE001
            continue
        res = A.condition_clip(x, sr, cond)
        if not res.ok:
            continue
        y = A.apply_conditioning(x, res.to_dict())
        g = f0_group(A.estimate_f0_median(y, A.SR))
        if g not in F0_GROUPS or taken[g] >= per_group:
            continue
        taken[g] += 1
        per_spk[it["speaker"]] += 1
        name = it["path"] if "pcm_offset" not in it else f"{it['path']}#{it['pcm_offset']}+{it['pcm_length']}"
        out.append({"path": name, "speaker": it["speaker"], "group": g, "y": y})
        if all(taken[k2] >= per_group for k2 in F0_GROUPS):
            break
    return out


def calibrate_from_positives(pos: Sequence[Mapping], codec: bool, max_frr: float, min_per_class: int,
                             max_group_frr: float, smoke: bool = False,
                             codec_fn: Callable = codec_roundtrip) -> Dict[str, object]:
    """Clip- and speaker-level gate calibration on F0-stratified positives (``{"y", "group", "speaker"}``)."""
    feats = [A.spectral_features(p["y"]) for p in pos]
    neg: Dict[str, List] = defaultdict(list)
    neg_spk: Dict[str, Dict[str, List]] = defaultdict(lambda: defaultdict(list))
    failed: Dict[str, int] = defaultdict(int)
    for p in pos:
        variants = {f"down_up_{m // 1000}k": A.down_up(p["y"], m) for m in DOWN_UP_MIDS}
        if codec:
            for c, br in CODECS:
                variants[f"codec_{c}"] = codec_fn(p["y"], c, br)
                for m in DOWN_UP_MIDS:
                    variants[f"down{m // 1000}k_codec_{c}"] = codec_fn(variants[f"down_up_{m // 1000}k"], c, br)
        for cls, z in variants.items():
            if z is None:
                failed[cls] += 1
                continue
            f = A.spectral_features(z)
            neg[cls].append(f)
            neg_spk[cls][p["speaker"]].append(f)
    req_neg = required_negative_classes(codec)
    req_groups = () if smoke else F0_GROUPS
    gates = A.calibrate_gates(feats, dict(neg), max_frr=max_frr, pos_groups=[p["group"] for p in pos],
                              required_groups=req_groups, required_neg_classes=() if smoke else req_neg,
                              min_per_class=min_per_class, max_group_frr=max_group_frr,
                              min_neg_rejection=MIN_NEG_REJECTION, diagnostic_neg_classes=DIAGNOSTIC_NEG_CLASSES)
    pos_spk: Dict[str, List] = defaultdict(list)
    spk_group: Dict[str, str] = {}
    for f, p in zip(feats, pos):
        pos_spk[p["speaker"]].append(f)
        spk_group.setdefault(p["speaker"], p["group"])
    spk_names = sorted(pos_spk)
    spk_gates = A.calibrate_gates([A.speaker_median_features(pos_spk[s]) for s in spk_names],
                                  {c: [A.speaker_median_features(v) for v in d.values()] for c, d in neg_spk.items()},
                                  max_frr=max_frr, pos_groups=[spk_group[s] for s in spk_names],
                                  required_neg_classes=() if smoke else req_neg, max_group_frr=max_group_frr,
                                  min_neg_rejection=MIN_NEG_REJECTION,
                                  diagnostic_neg_classes=DIAGNOSTIC_NEG_CLASSES)
    gates["speaker"] = spk_gates
    for cls, n in failed.items():
        if not smoke:
            gates["failures"].append(f"negative_generation_failed:{cls}:{n}")
    gates["negative_generation_failures"] = dict(failed)
    gates["complete"] = not failed and all(neg.get(c) for c in req_neg)
    if not smoke and not gates["complete"]:
        gates["failures"].append("incomplete_negative_cohorts")
    gates["meets_targets"] = bool(not gates["failures"] and spk_gates["meets_targets"])
    low = gates["report"]["positives"]["by_group"].get(F0_GROUPS[0], {})
    gates["low_f0_male_false_rejection"] = low.get("false_rejection")
    gates["positives"] = [{"path": p["path"], "speaker": p["speaker"], "group": p["group"]} for p in pos]
    gates["feature_summary"] = {name: {"pos": A.summarize_features([f[name] for f in feats]),
                                       **{k: A.summarize_features([f[name] for f in v]) for k, v in neg.items()}}
                                for name in A.FEATURE_DIRECTIONS}
    gates["smoke_calibration"] = bool(smoke)
    return gates


def calibrate(args) -> int:
    paths = [p for d in args.positives_dir for p in Path(d).rglob("*.wav")]
    pman = getattr(args, "positives_manifest", None)
    if not paths and not pman:
        raise SystemExit("--calibrate-roc needs --positives-dir (verified native 48 kHz .wav files) "
                         "and/or --positives-manifest (manifest_game48.jsonl / JSON-object manifest)")
    smoke = bool(getattr(args, "allow_incomplete_calibration_for_smoke_test", False))
    codec = not getattr(args, "no_codec_negatives", False)
    if not codec and not smoke:
        raise SystemExit("fail-closed: codec negatives are required (use the smoke flag only for synthetic tests)")
    per_group = max(1, -(-args.max_positives // len(F0_GROUPS)))
    cond = A.ConditionConfig(norm_mode=args.norm_mode)
    pos = select_positives(paths, per_group, args.max_scan, cond) if paths else []
    if pman:
        root = getattr(args, "audio_root", None) or Path(pman).parent
        items = load_manifest_items(Path(pman), Path(root), getattr(args, "path_key", "path"),
                                    getattr(args, "spk_key", "speaker"), getattr(args, "clip_id_key", "clip_id"))
        if not items:
            raise SystemExit(f"--positives-manifest {pman} has no usable native 48 kHz rows")
        cap = int(getattr(args, "max_positives_per_speaker", 0) or max(1, -(-args.max_positives // 20)))
        order = strided_scan_order(len(items), args.max_scan, int(getattr(args, "seed", 2026)))
        print(f"[calibrate] manifest rows={len(items)} scanning<={len(order)} max/speaker={cap}", flush=True)
        pos += select_positive_items(items, per_group, args.max_scan, cond, order, cap)
    gates = calibrate_from_positives(pos, codec, args.max_frr, args.min_per_class, args.max_group_frr, smoke)
    out = Path(args.calibration_out or Path(args.out_dir) / "spectral_gate_calibration.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(gates, indent=2, default=float))
    print(json.dumps({"report": gates["report"], "failures": gates["failures"]}, indent=2, default=float),
          f"\nmeets_targets={gates['meets_targets']} complete={gates['complete']} -> {out}")
    return 0 if gates["meets_targets"] else 2


def check_production_gates(gates: Mapping) -> None:
    """Fail-closed acceptance of a calibration file for a production curation run."""
    if int(gates.get("version", 1)) < A.GATES_VERSION:
        raise SystemExit("fail-closed: spectral gate calibration predates v2 (re-run --calibrate-roc)")
    if gates.get("smoke_calibration") or gates.get("uncalibrated"):
        raise SystemExit("fail-closed: smoke-test calibration cannot gate a production run")
    if not gates.get("meets_targets", False) or not gates.get("complete", False):
        raise SystemExit(f"fail-closed: spectral gate calibration did not meet targets: {gates.get('failures')}")
    if not (gates.get("speaker") or {}).get("meets_targets", False):
        raise SystemExit("fail-closed: speaker-level spectral gate missing or not calibrated")
