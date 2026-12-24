"""Curate native 48 kHz Japanese speech for ``mvc_v6_base_jp_48k`` (design v2 §1): Stage 1.0 / 1A / 1B + split + pack.

Stage 1.0 ``--calibrate-roc``: F0-stratified verified 48 kHz positives vs controlled 16 / 24 / 32 kHz down-up, codec and
down-up-then-codec negatives -> ``spectral_gate_calibration.json`` (clip + speaker thresholds, group-specific budgets,
ROC / retention tables). Missing / failed negative cohorts fail closed.

Main run:
  0  (CPU)        manifest validation (non-null, non-empty, globally unique ``clip_id``), held-out benchmark inventory
                  (``--zhezhi-dir`` / ``--eval-inputs-dir`` must exist, hold WAVs and embed finitely) -- BEFORE Stage 1A.
  1A (CPU pool)   header / clipping / flat-top / trim (-50 dBFS, 100 ms margin) / duration / loudness guards, raw +
                  canonical hashes of the RAW decoded audio, peak (``0.9 / peak``) or ``--norm-mode active_rms``
                  normalisation, speaker-median spectral gate (all eligible clips) THEN clip-level spectral gate.
  1B (GPU)        full-utterance RMVPEStudent (f0_hz, uv_prob) + voicing gate, exact / canonical hash dedup vs held-out
                  sets, curation embedder on EVERY clip (ECAPA-TDNN by default; WavLM-SV refused), catch-all audit /
                  reject / split, outlier-clip removal, centroid / sub-cluster / residual / clip leakage vs
                  ``zhezhi_48k`` and ``eval_inputs`` (fail-closed).
  split + pack    strict 4-way speaker-disjoint split with role-eligible unseen speakers, replenished val_seen and a
                  cross-split ECAPA identity check, 64 int16 PCM shards + aligned float16 RMVPE shards, JSONL indices,
                  ``speakers.json``, ``curation_report.json``.

``--allow-unverified-purity-for-smoke-test`` (synthetic unit tests ONLY) permits an unverified embedder, missing held-out
sets and an uncalibrated spectral gate; ``purity_verified`` is derived from the checks that actually ran.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neon_vc import base48k_audio as A  # noqa: E402
from neon_vc import base48k_curation as C  # noqa: E402
from neon_vc import base48k_speaker as S  # noqa: E402
from neon_vc.base48k_data import ShardWriter, write_index  # noqa: E402

# --------------------------------------------------------------------------------------------- Stage 1B


def _resample16(x: np.ndarray, sr: int, device: str):
    import torch
    from torchaudio.functional import resample

    t = torch.from_numpy(np.asarray(x, np.float32)).to(device)
    return t if sr == 16000 else resample(t, sr, 16000)


def to16_np(device: str):
    return lambda x, sr: _resample16(x, sr, device).cpu().numpy()


def run_stage1b(recs: List[Dict], args, embed, holdout_hashes: set) -> Dict[str, Dict]:
    """Returns ``{uid: {"feat16": [T, 2] float16, "emb": [D], "f0_med_hz", "voiced_ratio"}}`` for survivors."""
    from neon_vc.base48k_frontend import rmvpe_full_utterance
    from neon_vc.mvc_rmvpe_student import RMVPEStudent

    p_stu = RMVPEStudent.from_checkpoint(str(args.rmvpe_ckpt), device=args.device).eval()
    alive = sorted((r for r in recs if r.get("ok")), key=lambda r: r["trim_end"] - r["trim_start"])
    out: Dict[str, Dict] = {}
    seen_hash: Dict[str, str] = {}
    prog = C.Progress("stage1b", len(alive))
    for i in range(0, len(alive), args.gpu_batch):
        batch = alive[i:i + args.gpu_batch]
        w16 = []
        for r in batch:
            _, x, _ = C.read_clip_raw_and_mono(r, with_raw=False)
            w16.append(_resample16(A.apply_conditioning(x, r), A.SR, args.device))
        feats = rmvpe_full_utterance(p_stu, w16, lookahead_ms=20)
        kept = []
        for r, w, f in zip(batch, w16, feats):
            for h in (r["raw_sha256"], r["canon_sha256"]):
                if h in holdout_hashes:
                    r.update(ok=False, reason="holdout_hash_match")
                elif h in seen_hash and seen_hash[h] != r["uid"]:
                    r.update(ok=False, reason=f"duplicate_of:{seen_hash[h]}")
            if not r.get("ok"):
                continue
            seen_hash.setdefault(r["raw_sha256"], r["uid"])
            seen_hash.setdefault(r["canon_sha256"], r["uid"])
            n_frames = (r["trim_end"] - r["trim_start"]) // A.HOP
            f = f[:n_frames]
            if f.shape[0] < n_frames:
                f = np.pad(f, ((0, n_frames - f.shape[0]), (0, 0)), mode="edge")
            v = f[:, 1] > 0.5
            vr = float(v.mean())
            f0m = float(np.median(f[v, 0])) if v.any() else 0.0
            if vr < args.min_voiced_ratio or not 55.0 <= f0m <= 700.0:
                r.update(ok=False, reason="voicing")
                continue
            kept.append((r, w.cpu().numpy(), f, f0m, vr))
        if kept:  # batched GPU ECAPA when the embedder supports it (per-clip fallback otherwise)
            embs = S.embed_many(embed, [w for _, w, _, _, _ in kept], max_batch=args.gpu_batch)
            for (r, _, f, f0m, vr), emb in zip(kept, embs):
                out[r["uid"]] = {"feat16": f.astype(np.float16), "emb": np.asarray(emb, np.float32),
                                 "f0_med_hz": f0m, "voiced_ratio": vr}
        prog.update(min(i + args.gpu_batch, len(alive)))
    return out


def purity_and_leakage(recs: List[Dict], s1b: Dict[str, Dict], holdout_embs: Dict, args,
                       required=()) -> Dict[str, object]:
    """Purity audit + leakage per (sub-)speaker. Sub-cluster labels / residual masks from the audit stay aligned with the
    surviving clip indices and are passed to ``leakage_check`` (required holdouts must be present)."""
    pcfg = S.PurityConfig(tau_same_spk=args.tau_same_spk, tau_clip_keep=args.tau_clip_keep,
                          catch_all_policy=args.catch_all_policy, residual_cos=args.residual_cos)
    by_spk = defaultdict(list)
    for r in recs:
        if r.get("ok") and r["uid"] in s1b:
            by_spk[r["spk"]].append(r)
    reports = {}
    for spk, rs in sorted(by_spk.items()):
        E = np.stack([s1b[r["uid"]]["emb"] for r in rs])
        dur = sum((r["trim_end"] - r["trim_start"]) / A.SR for r in rs)
        rep = S.audit_speaker(E, dur, pcfg, seed=args.seed)
        labels, resid = np.asarray(rep["labels"]), np.asarray(rep["residual_mask"])
        groups = [(spk, np.arange(len(rs)))]
        if rep["action"] == "reject":
            for r in rs:
                r.update(ok=False, reason=f"purity:{rep.get('reason')}")
            groups = []
        elif rep["action"] == "split":
            groups = [(f"{spk}#c{k}", idx) for k, idx in enumerate(S.split_bucket(E, labels, pcfg))]
            kept = {int(i) for _, idx in groups for i in idx}
            for j, r in enumerate(rs):
                if j not in kept:
                    r.update(ok=False, reason="purity:split_residual")
        else:
            for j, r in enumerate(rs):
                if not rep["keep_mask"][j]:
                    r.update(ok=False, reason="purity:outlier_clip")
        for new_spk, idx in groups:
            idx = [int(i) for i in idx if rs[int(i)].get("ok")]
            if not idx:
                continue
            lk = S.leakage_check(new_spk, E[idx], holdout_embs, tau=args.leak_tau, sub_labels=labels[idx],
                                 residual_mask=resid[idx], required=required)
            for name in holdout_embs:
                for j in lk.get(f"{name}_clip_drop", []):
                    rs[idx[int(j)]].update(ok=False, reason=f"leak_clip:{name}")
            for i in idx:
                if lk["leak"]:
                    rs[i].update(ok=False, reason="leak_speaker:" + ";".join(lk["reasons"]))
                elif rs[i].get("ok"):
                    rs[i]["spk_final"] = new_spk
            lk = {k: v for k, v in lk.items() if not k.endswith("_clip_drop")}
            reports[new_spk] = {**{k: v for k, v in rep.items() if k not in ("keep_mask", "labels", "residual_mask")},
                                "leakage": lk}
    return reports


# --------------------------------------------------------------------------------------------- Stage 1A+1B cache

CACHE_VERSION = 1


def _stage1_meta(args, gates: Dict) -> Dict[str, object]:
    """Inputs that determine Stage 1A+1B output; a cache is only reused when all of them match."""
    return {"version": CACHE_VERSION, "manifest": str(args.manifest), "norm_mode": args.norm_mode,
            "limit": int(args.limit), "embedder": args.embedder,
            "smoke": bool(args.allow_unverified_purity_for_smoke_test),
            "gates_sha256": hashlib.sha256(json.dumps(gates, sort_keys=True, default=str).encode()).hexdigest()}


def save_stage1_cache(path: Path, meta: Dict, payload: Dict) -> None:
    """Atomic pickle (protocol 5) write: ``<path>.tmp`` then ``os.replace``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump({"meta": meta, "payload": payload}, f, protocol=5)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_stage1_cache(path: Path, meta: Dict) -> Dict:
    with open(path, "rb") as f:
        blob = pickle.load(f)
    got = blob.get("meta", {}) if isinstance(blob, dict) else {}
    bad = sorted(k for k in set(meta) | set(got) if meta.get(k) != got.get(k))
    if bad:
        raise SystemExit(f"fail-closed: --stage1-cache {path} does not match this run (mismatched: "
                         + ", ".join(f"{k}: cache={got.get(k)!r} vs run={meta.get(k)!r}" for k in bad)
                         + "); delete it to recompute Stage 1A+1B")
    return blob["payload"]


def f0_bin_summary(speakers: List[Dict], args) -> List[str]:
    """Per-F0-bin speaker counts (total / unseen-duration-eligible / enroll-eligible) and the top-5 clip counts."""
    need = args.n_enroll_clips + args.n_ref_clips
    lines = []
    for b, (lo, hi) in enumerate(S.F0_BINS):
        ss = [s for s in speakers if S.f0_bin(s["f0_med_hz"]) == b]
        top = sorted((s["n_clips"] for s in ss), reverse=True)[:5]
        lines.append(f"[split] F0 bin ({lo}, {hi}): speakers={len(ss)} dur>={args.min_unseen_sec:g}s="
                     f"{sum(s['dur_s'] >= args.min_unseen_sec for s in ss)} clips>={need}="
                     f"{sum(s['n_clips'] >= need for s in ss)} top5_clips={top}")
    out_of_range = sum(S.f0_bin(s["f0_med_hz"]) is None for s in speakers)
    lines.append(f"[split] speakers total={len(speakers)} outside F0 bins={out_of_range}")
    return lines


# --------------------------------------------------------------------------------------------- split + pack


def split_and_pack(recs: List[Dict], s1b: Dict[str, Dict], args) -> Dict[str, object]:
    clips = defaultdict(list)
    for r in recs:
        if r.get("ok") and "spk_final" in r:
            clips[r["spk_final"]].append({"clip_id": r["uid"], "dur_s": (r["trim_end"] - r["trim_start"]) / A.SR,
                                          "rec": r})
    speakers, centroids, clip_embs = [], {}, {}
    for spk, cl in clips.items():
        f0 = [s1b[c["clip_id"]]["f0_med_hz"] for c in cl]
        speakers.append({"spk": spk, "dur_s": sum(c["dur_s"] for c in cl), "n_clips": len(cl),
                         "f0_med_hz": float(np.median(f0))})
        clip_embs[spk] = np.stack([s1b[c["clip_id"]]["emb"] for c in cl])
        centroids[spk] = clip_embs[spk].mean(0)
    scfg = S.SplitConfig(seed=args.seed, allow_short_bins=args.allow_short_bins or args.allow_unverified_purity_for_smoke_test,
                         min_unseen_sec=args.min_unseen_sec, min_train_sec=args.min_train_sec,
                         min_train_clips=args.min_train_clips, n_val_seen_speakers=args.n_val_seen_speakers,
                         min_source_clips=args.min_source_clips, n_enroll_clips=args.n_enroll_clips,
                         n_ref_clips=args.n_ref_clips, cross_split_tau=args.cross_split_tau)
    for line in f0_bin_summary(speakers, args):
        print(line, flush=True)
    sp = S.make_splits(speakers, clips, scfg, centroids=centroids, clip_embs=clip_embs)
    train_spk = sorted(s for s, v in sp["assign"].items() if v == "train_48k")
    spk_idx = {s: i for i, s in enumerate(train_spk)}
    unseen = sorted(s for s, v in sp["assign"].items() if v != "train_48k")
    for i, s in enumerate(unseen):
        spk_idx[s] = len(train_spk) + i  # unseen speakers never index emb_g (>= n_train)
    out_dir = Path(args.out_dir) / "data_shards"
    writer = ShardWriter(out_dir, args.n_shards)
    rows = defaultdict(list)
    prog = C.Progress("pack", sum(len(v) for v in clips.values()))
    n_done = 0
    for spk in sorted(clips):
        split = sp["assign"].get(spk)
        if split is None:
            continue
        for c in sorted(clips[spk], key=lambda c: c["clip_id"]):
            r, f = c["rec"], s1b[c["clip_id"]]
            name = "val_seen_48k" if c["clip_id"] in sp["val_seen_clips"] else split
            _, x, _ = C.read_clip_raw_and_mono(r, with_raw=False)
            loc = writer.add(A.apply_conditioning(x, r), f["feat16"])
            row = {"clip_id": r["clip_id"], "spk_idx": spk_idx[spk], "spk_raw_id": spk, **loc,
                   "f0_med_hz": f["f0_med_hz"], "voiced_ratio": f["voiced_ratio"],
                   "r_12_16_db": r["feat"]["r_12_16_db"], "r_16_20_db": r["feat"]["r_16_20_db"],
                   "active_rms_db": r["stats"]["post_active_rms_db"]}
            if c["clip_id"] in sp["clip_roles"]:
                row["role"] = sp["clip_roles"][c["clip_id"]]
            rows[name].append(row)
            n_done += 1
            prog.update(n_done)
    writer.close()
    for name in S.SPLITS:
        write_index(out_dir / f"{name.replace('_48k', '')}_index.jsonl", rows.get(name, []))
    by_spk = {sp_["spk"]: sp_ for sp_ in speakers}
    spk_json = {"train": [{"spk_idx": spk_idx[s], "spk_raw_id": s, **{k: v for k, v in by_spk[s].items() if k != "spk"}}
                          for s in train_spk],
                "assign": sp["assign"], "roles": sp["roles"], "n_train_speakers": len(train_spk)}
    (out_dir / "speakers.json").write_text(json.dumps(spk_json, indent=2))
    return {"split": sp["report"], "rows": {k: len(v) for k, v in rows.items()},
            "hours": {k: sum(r["n_samples"] for r in v) / A.SR / 3600 for k, v in rows.items()}}


# --------------------------------------------------------------------------------------------- main


def build_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--audio-root", type=Path, default=None, help="base for relative manifest paths")
    ap.add_argument("--path-key", default="path")
    ap.add_argument("--spk-key", default="speaker")
    ap.add_argument("--clip-id-key", default="clip_id")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--gates", type=Path, default=None, help="spectral_gate_calibration.json")
    ap.add_argument("--calibrate-roc", action="store_true")
    ap.add_argument("--positives-dir", nargs="*", default=[])
    ap.add_argument("--positives-manifest", type=Path, default=None,
                    help="manifest_game48.jsonl (or JSON-object manifest): F0-stratified native 48 kHz positives are "
                         "sampled by deterministic strided scan across ALL rows (up to --max-scan)")
    ap.add_argument("--max-positives-per-speaker", type=int, default=0,
                    help="cap per speaker for --positives-manifest (0 = auto: ceil(max_positives / 20))")
    ap.add_argument("--max-positives", type=int, default=200)
    ap.add_argument("--max-scan", type=int, default=4000, help="positive files scanned for F0 stratification")
    ap.add_argument("--min-per-class", type=int, default=20, help="min positives per F0 group / negatives per class")
    ap.add_argument("--no-codec-negatives", action="store_true", help="only with the calibration smoke flag")
    ap.add_argument("--allow-incomplete-calibration-for-smoke-test", action="store_true")
    ap.add_argument("--max-frr", type=float, default=0.03)
    ap.add_argument("--max-group-frr", type=float, default=0.05, help="per-F0-group (incl. low-F0 male) budget")
    ap.add_argument("--calibration-out", type=Path, default=None)
    ap.add_argument("--norm-mode", choices=("peak", "active_rms"), default="peak")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rmvpe-ckpt", type=Path)
    ap.add_argument("--embedder", default="speechbrain-ecapa")
    ap.add_argument("--embedder-savedir", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpu-batch", type=int, default=32)
    ap.add_argument("--zhezhi-dir", default=None)
    ap.add_argument("--eval-inputs-dir", default=None)
    ap.add_argument("--zhezhi-min-clips", type=int, default=1)
    ap.add_argument("--eval-inputs-min-clips", type=int, default=1)
    ap.add_argument("--min-voiced-ratio", type=float, default=0.25)
    ap.add_argument("--tau-same-spk", type=float, default=0.75)
    ap.add_argument("--tau-clip-keep", type=float, default=0.47)
    ap.add_argument("--residual-cos", type=float, default=0.55)
    ap.add_argument("--leak-tau", type=float, default=0.70)
    ap.add_argument("--cross-split-tau", type=float, default=0.70)
    ap.add_argument("--catch-all-policy", choices=("reject", "split"), default="reject")
    ap.add_argument("--min-unseen-sec", type=float, default=600.0)
    ap.add_argument("--min-source-clips", type=int, default=16)
    ap.add_argument("--n-enroll-clips", type=int, default=200)
    ap.add_argument("--n-ref-clips", type=int, default=32)
    ap.add_argument("--min-train-sec", type=float, default=300.0)
    ap.add_argument("--min-train-clips", type=int, default=40)
    ap.add_argument("--n-val-seen-speakers", type=int, default=64)
    ap.add_argument("--n-shards", type=int, default=64)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--stage1-cache", type=Path, default=None,
                    help="pickle of the Stage 1A + spectral gate + Stage 1B result: reused when it exists (split / pack "
                         "parameters can then be changed without recomputing), written before purity / split otherwise")
    ap.add_argument("--allow-short-bins", action="store_true",
                    help="permit F0 bins with fewer eligible speakers than required (default: fail closed)")
    ap.add_argument("--allow-unverified-purity-for-smoke-test", action="store_true",
                    help="SYNTHETIC UNIT TESTS ONLY: unverified embedder / missing held-out sets / uncalibrated gates")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = build_args(argv)
    if args.calibrate_roc:
        return C.calibrate(args)
    smoke = args.allow_unverified_purity_for_smoke_test
    if args.manifest is None:
        raise SystemExit("--manifest is required")
    if args.rmvpe_ckpt is None and not (args.stage1_cache and Path(args.stage1_cache).exists()):
        raise SystemExit("--manifest and --rmvpe-ckpt are required")
    if args.gates is None and not smoke:
        raise SystemExit("fail-closed: run --calibrate-roc first and pass --gates spectral_gate_calibration.json")
    if not smoke and not (args.zhezhi_dir and args.eval_inputs_dir):
        raise SystemExit("fail-closed: --zhezhi-dir and --eval-inputs-dir are required for leakage dedup")
    gates = json.loads(args.gates.read_text()) if args.gates else A.default_gates_for_smoke_test()
    if not smoke:
        C.check_production_gates(gates)
    cache = args.stage1_cache
    meta = _stage1_meta(args, gates)
    if cache is not None and Path(cache).exists():
        c = load_stage1_cache(cache, meta)
        recs, reasons_1a, gate_rep, s1b = c["recs"], c["reasons_1a"], c["gate_rep"], c["s1b"]
        holdout_embs, holdout_hashes, holdout_checks = c["holdout_embs"], c["holdout_hashes"], c["holdout_checks"]
        emb_name, n_manifest_48k = c["emb_name"], c["n_manifest_48k"]
        print(f"[stage1-cache] loaded {cache} ({len(recs)} clips, {len(s1b)} stage1b survivors)", flush=True)
    else:
        if args.rmvpe_ckpt is None:
            raise SystemExit("--rmvpe-ckpt is required to compute Stage 1B")
        root = args.audio_root or args.manifest.parent
        try:  # C3: clip-id validation before ANY audio is touched
            jobs = C.load_manifest_jobs(args.manifest, root, args.path_key, args.spk_key,
                                        vars(A.ConditionConfig(norm_mode=args.norm_mode)), args.clip_id_key, args.limit)
        except ValueError as e:
            raise SystemExit(f"fail-closed: {e}") from e
        try:
            embed, emb_name = S.load_embedder(args.embedder, args.device, args.embedder_savedir, allow_unverified=smoke)
        except S.EmbedderUnavailable as e:
            raise SystemExit(f"fail-closed: {e}") from e
        try:  # C1: held-out inventory + embeddings BEFORE the corpus is processed
            holdout_embs, holdout_hashes, holdout_checks = C.load_holdouts(
                {"zhezhi_48k": args.zhezhi_dir, "eval_inputs": args.eval_inputs_dir}, embed, to16_np(args.device),
                required=not smoke, min_clips={"zhezhi_48k": args.zhezhi_min_clips,
                                               "eval_inputs": args.eval_inputs_min_clips})
        except RuntimeError as e:
            raise SystemExit(str(e)) from e
        recs = C.run_stage1a(jobs, args.workers)
        reasons_1a = Counter(r.get("reason") for r in recs)
        gate_rep = C.apply_spectral_gate(recs, gates)
        s1b = run_stage1b(recs, args, embed, holdout_hashes)
        n_manifest_48k = len(jobs)
        if cache is not None:
            save_stage1_cache(cache, meta, {
                "recs": recs, "reasons_1a": reasons_1a, "gate_rep": gate_rep, "s1b": s1b,
                "holdout_embs": holdout_embs, "holdout_hashes": holdout_hashes, "holdout_checks": holdout_checks,
                "emb_name": emb_name, "n_manifest_48k": n_manifest_48k})
            print(f"[stage1-cache] saved {cache} ({len(recs)} clips, {len(s1b)} stage1b survivors)", flush=True)
    required = () if smoke else C.HOLDOUT_NAMES
    spk_reports = purity_and_leakage(recs, s1b, holdout_embs, args, required=required)
    packed = split_and_pack(recs, s1b, args)
    by_pack = defaultdict(Counter)
    for r in recs:
        by_pack[C.pack_name(r["spk"])]["kept" if r.get("ok") and "spk_final" in r else r.get("reason", "?")] += 1
    audit = [{"clip_id": r["clip_id"], "path": r["path"], "trim": [r["trim_start"], r["trim_end"]]}
             for r in recs if r.get("ok")][:20]
    verified = C.purity_verified(smoke, emb_name, gates, holdout_checks,
                                 {k: v["leakage"].get("checked", []) for k, v in spk_reports.items()})
    report = {**verified, "embedder": emb_name, "norm_mode": args.norm_mode,
              "gates_uncalibrated": bool(gates.get("uncalibrated")), "holdout_checks": holdout_checks,
              "spectral_gate": gate_rep, "n_manifest_48k": n_manifest_48k, "stage1a_reasons": dict(reasons_1a),
              "final_reasons": dict(Counter(r.get("reason") for r in recs)), "by_pack": {k: dict(v) for k, v in by_pack.items()},
              "speakers": spk_reports, "packed": packed, "boundary_audit": audit}
    (Path(args.out_dir) / "curation_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({k: report[k] for k in ("purity_verified", "unverified_reasons", "n_manifest_48k",
                                             "final_reasons", "packed")}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
