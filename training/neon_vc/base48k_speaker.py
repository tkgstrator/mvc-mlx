"""Stage 1B speaker purity, benchmark-leakage dedup and the strict 4-way speaker-disjoint split (design v2 §1.2-1.3).

Embedders are *curation-only* (ECAPA-TDNN by default, or any TorchScript ``wav16 [B, N] -> [B, D]`` module). WavLM-SV is
reserved for evaluation and is rejected here to avoid circular purity / evaluation. If no embedder can be loaded the
pipeline halts (fail-closed) unless the caller explicitly opts into the synthetic-test-only unverified embedder.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

F0_BINS: Tuple[Tuple[float, float], ...] = ((85.0, 145.0), (145.0, 200.0), (200.0, 265.0), (265.0, 360.0))
SPLITS = ("train_48k", "val_seen_48k", "val_dev_unseen_48k", "val_gate_unseen_48k")


class EmbedderUnavailable(RuntimeError):
    pass


def _l2n(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), 1e-12)


def load_embedder(spec: str, device: str = "cpu", savedir: Optional[str] = None,
                  allow_unverified: bool = False) -> Tuple[Callable[[np.ndarray], np.ndarray], str]:
    """Return ``(embed_fn(wav16 float32 [N]) -> [D], name)``.

    ``spec``: ``speechbrain-ecapa[:<source>]`` (default source ``speechbrain/spkrec-ecapa-voxceleb``) or
    ``torchscript:<path>``. ``unverified-smoke-test`` is accepted only with ``allow_unverified=True``.
    """
    if "wavlm" in spec.lower():
        raise ValueError("WavLM-SV is reserved for evaluation; use ECAPA-TDNN (or another embedder) for curation")
    if spec == "unverified-smoke-test":
        if not allow_unverified:
            raise EmbedderUnavailable("unverified embedder requires --allow-unverified-purity-for-smoke-test")
        return _unverified_embed, "unverified-smoke-test"
    import torch

    if spec.startswith("torchscript:"):
        try:
            mod = torch.jit.load(spec.split(":", 1)[1], map_location=device).eval()
        except Exception as e:  # noqa: BLE001
            raise EmbedderUnavailable(f"cannot load {spec}: {e}") from e

        def _ts(w: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                return mod(torch.from_numpy(np.asarray(w, np.float32))[None].to(device))[0].float().cpu().numpy()

        return _ts, spec
    if spec.startswith("speechbrain-ecapa"):
        source = spec.split(":", 1)[1] if ":" in spec else "speechbrain/spkrec-ecapa-voxceleb"
        try:
            try:
                from speechbrain.inference.speaker import EncoderClassifier
            except ImportError:
                from speechbrain.pretrained import EncoderClassifier  # type: ignore[no-redef]
            enc = EncoderClassifier.from_hparams(source=source, savedir=savedir, run_opts={"device": device})
        except Exception as e:  # noqa: BLE001
            raise EmbedderUnavailable(f"ECAPA-TDNN unavailable ({source}): {e}") from e

        def _sb(w: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                x = torch.from_numpy(np.asarray(w, np.float32))[None].to(device)
                return enc.encode_batch(x).reshape(-1).float().cpu().numpy()

        def _sb_batch(wavs: Sequence[np.ndarray]) -> np.ndarray:
            """ONE forward pass over right-zero-padded clips with relative ``wav_lens`` -> ``[B, D]``."""
            ws = [np.asarray(w, np.float32).reshape(-1) for w in wavs]
            if not ws:
                return np.zeros((0, 0), np.float32)
            max_len = max(len(w) for w in ws)
            x = np.zeros((len(ws), max_len), np.float32)
            for i, w in enumerate(ws):
                x[i, :len(w)] = w
            with torch.no_grad():
                lens = torch.tensor([len(w) / max_len for w in ws], dtype=torch.float32, device=device)
                e = enc.encode_batch(torch.from_numpy(x).to(device), wav_lens=lens)
            return e.reshape(len(ws), -1).float().cpu().numpy()

        _sb.embed_batch = _sb_batch  # type: ignore[attr-defined]
        return _sb, f"speechbrain-ecapa:{source}"
    raise ValueError(f"unknown embedder spec {spec!r}")


def embed_many(embed: Callable[[np.ndarray], np.ndarray], wavs: Sequence[np.ndarray], max_batch: int = 32) -> np.ndarray:
    """``[N, D]`` embeddings: uses ``embed.embed_batch`` (one GPU pass per ``max_batch`` clips) when the embedder has it,
    otherwise falls back to per-clip ``embed(w)`` (unverified smoke embedder, custom test stubs)."""
    batch = getattr(embed, "embed_batch", None)
    if batch is None:
        return np.stack([np.asarray(embed(w), np.float32).reshape(-1) for w in wavs]) if len(wavs) else np.zeros((0, 0))
    parts = [np.asarray(batch(wavs[i:i + max_batch]), np.float32) for i in range(0, len(wavs), max(1, max_batch))]
    return np.concatenate(parts) if parts else np.zeros((0, 0), np.float32)


def _unverified_embed(w16: np.ndarray) -> np.ndarray:
    """Deterministic log-spectral-envelope vector. Carries NO speaker-purity guarantee (synthetic tests only)."""
    w = np.asarray(w16, np.float64)
    n = 512
    frames = w[: (len(w) // n) * n].reshape(-1, n) if len(w) >= n else np.pad(w, (0, n - len(w)))[None]
    spec = np.log(np.abs(np.fft.rfft(frames * np.hanning(n), axis=1)) ** 2 + 1e-9).mean(0)
    ceps = np.fft.irfft(spec)[1:65]
    return ceps.astype(np.float32)


# --------------------------------------------------------------------------------------------- purity audit


@dataclass
class PurityConfig:
    audit_mean_cos: float = 0.72
    audit_p10_cos: float = 0.50
    audit_max_hours: float = 3.0
    tau_same_spk: float = 0.75
    reject_secondary_frac: float = 0.10
    reject_inter_cos: float = 0.65
    reject_mean_cos: float = 0.65
    reject_p10_cos: float = 0.45
    tau_clip_keep: float = 0.47
    max_cluster_n: int = 3000
    catch_all_policy: str = "reject"  # or "split"
    min_split_clips: int = 40
    residual_cos: float = 0.55  # large buckets: clips below this cosine to their centroid are audited as residuals


def cluster_with_residuals(E: np.ndarray, threshold_dist: float, max_n: int = 3000, seed: int = 0,
                           residual_cos: float = 0.55) -> Tuple[np.ndarray, np.ndarray]:
    """Average-linkage cosine clustering (scipy) -> ``(labels, residual_mask)``.

    Buckets larger than ``max_n``: cluster a seeded subsample, assign the rest to the nearest sub-centroid, and treat
    every assigned clip whose cosine to its centroid is ``< residual_cos`` as a *residual*. Residuals are re-clustered
    independently (recursively) into their own labels, so rare identities absent from the subsample still form their own
    clusters for the purity audit and the sub-cluster leakage check.
    """
    from scipy.cluster.hierarchy import fcluster, linkage

    E = _l2n(E)
    n = E.shape[0]
    resid = np.zeros(n, bool)
    if n == 1:
        return np.zeros(1, np.int64), resid
    if n <= max_n:
        lab = fcluster(linkage(E, method="average", metric="cosine"), t=threshold_dist, criterion="distance") - 1
        return lab.astype(np.int64), resid
    idx = np.sort(np.random.default_rng(seed).choice(n, max_n, replace=False))
    lab_sub = fcluster(linkage(E[idx], method="average", metric="cosine"), t=threshold_dist, criterion="distance") - 1
    cents = _l2n(np.stack([E[idx][lab_sub == c].mean(0) for c in range(lab_sub.max() + 1)]))
    sims = E @ cents.T
    labels = np.argmax(sims, axis=1).astype(np.int64)
    labels[idx] = lab_sub
    resid = sims[np.arange(n), labels] < residual_cos
    resid[idx] = False
    if resid.any():
        r_idx = np.flatnonzero(resid)
        r_lab, _ = cluster_with_residuals(E[r_idx], threshold_dist, max_n, seed + 1, residual_cos)
        labels[r_idx] = int(lab_sub.max()) + 1 + r_lab
    return labels, resid


def agglomerative_cosine(E: np.ndarray, threshold_dist: float, max_n: int = 3000, seed: int = 0) -> np.ndarray:
    return cluster_with_residuals(E, threshold_dist, max_n, seed)[0]


def audit_speaker(E: np.ndarray, dur_s: float, cfg: PurityConfig, seed: int = 0) -> Dict[str, object]:
    """Purity decision for one speaker bucket: ``{"action": keep|reject|split, "keep_mask", "labels", ...}``.

    ``labels`` / ``residual_mask`` (aligned with the rows of ``E``) are ALWAYS returned so callers can run the
    sub-cluster / residual leakage check on the surviving clips.
    """
    E = _l2n(E)
    c = _l2n(E.mean(0))
    u = E @ c
    rep: Dict[str, object] = {"n": int(E.shape[0]), "dur_h": dur_s / 3600.0, "mean_cos": float(u.mean()),
                              "p10_cos": float(np.percentile(u, 10)), "audited": False}
    labels, resid = cluster_with_residuals(E, 1.0 - cfg.tau_same_spk, cfg.max_cluster_n, seed, cfg.residual_cos)
    rep.update(labels=labels, residual_mask=resid, n_residual=int(resid.sum()))
    audit = (rep["mean_cos"] < cfg.audit_mean_cos or rep["p10_cos"] < cfg.audit_p10_cos
             or dur_s > cfg.audit_max_hours * 3600.0 or bool(resid.any()))
    if audit:
        rep["audited"] = True
        sizes = np.bincount(labels)
        order = np.argsort(-sizes)
        cents = _l2n(np.stack([E[labels == k].mean(0) if sizes[k] else np.zeros(E.shape[1])
                               for k in range(sizes.size)]))
        rep["cluster_sizes"] = sizes[order][:10].tolist()
        secondary = [int(k) for k in order[1:] if sizes[k] >= cfg.reject_secondary_frac * E.shape[0]]
        inter = [float(cents[order[0]] @ cents[k]) for k in secondary]
        rep["secondary_inter_cos"] = inter
        multi = any(ic < cfg.reject_inter_cos for ic in inter)
        weak = rep["mean_cos"] < cfg.reject_mean_cos or rep["p10_cos"] < cfg.reject_p10_cos
        if multi or weak:
            if cfg.catch_all_policy == "split":
                rep.update(action="split")
                return rep
            rep.update(action="reject", reason="multi_speaker" if multi else "low_purity",
                       keep_mask=np.zeros(E.shape[0], bool))
            return rep
    keep = u >= cfg.tau_clip_keep
    rep.update(action="keep", keep_mask=keep, outliers_removed=int((~keep).sum()))
    return rep


def split_bucket(E: np.ndarray, labels: np.ndarray, cfg: PurityConfig) -> List[np.ndarray]:
    """For ``catch_all_policy='split'``: clip-index arrays of clusters that are large and internally pure."""
    out = []
    for k in np.unique(labels):
        idx = np.flatnonzero(labels == k)
        if idx.size < cfg.min_split_clips:
            continue
        sub = _l2n(E[idx])
        u = sub @ _l2n(sub.mean(0))
        if u.mean() >= cfg.audit_mean_cos and np.percentile(u, 10) >= cfg.audit_p10_cos:
            out.append(idx[u >= cfg.tau_clip_keep])
    return out


# --------------------------------------------------------------------------------------------- leakage


def leakage_check(spk_id: str, E: np.ndarray, holdouts: Mapping[str, np.ndarray], tau: float = 0.70,
                  max_clip_frac: float = 0.05, id_patterns: Sequence[str] = ("zhezhi",),
                  sub_labels: Optional[np.ndarray] = None, residual_mask: Optional[np.ndarray] = None,
                  required: Sequence[str] = (), min_sub_n: int = 2) -> Dict[str, object]:
    """Speaker-level leak verdict vs every held-out benchmark set (id match, centroid, sub-cluster, residual, clip).

    ``required`` holdouts must be present with a non-empty finite embedding matrix (``ValueError`` otherwise -- a
    missing benchmark never silently disables the check). ``sub_labels`` (aligned with ``E``) flags any sub-cluster of
    ``>= min_sub_n`` clips whose centroid matches a holdout centroid, so a small contaminated subgroup cannot hide below
    the bucket centroid / ``max_clip_frac`` thresholds; ``residual_mask`` does the same for the low-similarity residual
    set of large buckets. ``rep[f"{name}_clip_drop"]`` lists clip indices whose best held-out match exceeds ``tau``.
    """
    E = _l2n(E)
    c = _l2n(E.mean(0))
    rep: Dict[str, object] = {"leak": False, "reasons": [], "checked": []}
    for name in required:
        H = holdouts.get(name)
        if H is None or len(H) == 0 or not np.all(np.isfinite(H)):
            raise ValueError(f"required holdout {name!r} is missing, empty or non-finite")
    for pat in id_patterns:
        if pat.lower() in spk_id.lower():
            rep["leak"] = True
            rep["reasons"].append(f"id_match:{pat}")
    groups: List[Tuple[str, np.ndarray]] = []
    if sub_labels is not None:
        sub_labels = np.asarray(sub_labels)
        if sub_labels.shape[0] != E.shape[0]:
            raise ValueError("sub_labels must align with E")
        groups += [(f"subcluster{int(k)}", sub_labels == k) for k in np.unique(sub_labels)]
    if residual_mask is not None and np.asarray(residual_mask).any():
        groups.append(("residual", np.asarray(residual_mask, bool)))
    for name, H in holdouts.items():
        if H is None or len(H) == 0:
            continue
        H = _l2n(H)
        hc = _l2n(H.mean(0))
        cc = max(float(c @ hc), float((H @ c).max()))  # vs holdout centroid AND each holdout clip (multi-spk sets)
        sims = E @ H.T
        clip_frac = float((sims.max(1) > tau).mean())
        rep["checked"].append(name)
        rep[f"{name}_centroid_cos"] = cc
        rep[f"{name}_clip_match_frac"] = clip_frac
        if cc > tau:
            rep["leak"] = True
            rep["reasons"].append(f"centroid:{name}:{cc:.3f}")
        for gname, m in groups:
            if int(m.sum()) < min_sub_n:
                continue
            gm = _l2n(E[m].mean(0))
            sc = max(float(gm @ hc), float((H @ gm).max()))
            if sc > tau:
                rep["leak"] = True
                rep["reasons"].append(f"{gname}:{name}:{sc:.3f}")
        if clip_frac > max_clip_frac:
            rep["leak"] = True
            rep["reasons"].append(f"clips:{name}:{clip_frac:.3f}")
        rep[f"{name}_clip_drop"] = np.flatnonzero(sims.max(1) > tau)
    return rep


# --------------------------------------------------------------------------------------------- 4-way split


@dataclass
class SplitConfig:
    seed: int = 2026
    n_gate_per_bin: int = 3
    n_dev_per_bin: int = 3
    min_unseen_sec: float = 600.0
    n_val_seen_speakers: int = 64
    val_seen_clips: int = 2
    min_train_sec: float = 300.0
    min_train_clips: int = 40
    n_source: int = 8
    n_enroll_per_side: int = 2  # enrollment speakers taken from the lowest AND the highest F0 bin
    min_source_clips: int = 16  # source role: exactly this many "source" clips are reserved
    n_enroll_clips: int = 200  # enroll role: n_ref_clips ref_eval + n_enroll_clips enroll clips are reserved
    n_ref_clips: int = 32
    cross_split_tau: float = 0.70  # ECAPA identity threshold across speaker buckets / splits
    max_cross_clip_frac: float = 0.05
    allow_short_bins: bool = False


def f0_bin(f0: float) -> Optional[int]:
    for i, (lo, hi) in enumerate(F0_BINS):
        if lo <= f0 < hi:
            return i
    return None


def identity_groups(centroids: Mapping[str, np.ndarray], tau: float) -> Dict[str, int]:
    """Union-find over speaker buckets whose ECAPA centroids exceed ``tau`` (one physical voice under several IDs)."""
    names = sorted(centroids)
    parent = list(range(len(names)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if names:
        C = _l2n(np.stack([np.asarray(centroids[n], np.float64) for n in names]))
        ii, jj = np.nonzero(np.triu(C @ C.T, 1) > tau)
        for i, j in zip(ii.tolist(), jj.tolist()):
            parent[find(i)] = find(j)
    return {n: find(i) for i, n in enumerate(names)}


def cross_split_identity_check(assign: Mapping[str, str], centroids: Mapping[str, np.ndarray],
                               clip_embs: Mapping[str, np.ndarray], tau: float = 0.70,
                               max_clip_frac: float = 0.05) -> Dict[str, object]:
    """ECAPA centroid AND clip-level identity check between every pair of splits.

    Returns ``{"violations": [...], "flagged": sorted unseen speakers sharing a physical voice with another split,
    "max_cross_centroid_cos": float}``.
    """
    spks = sorted(s for s in assign if s in centroids and assign[s] in SPLITS)
    rep: Dict[str, object] = {"violations": [], "flagged": [], "max_cross_centroid_cos": float("nan")}
    if len(spks) < 2:
        return rep
    C = _l2n(np.stack([np.asarray(centroids[s], np.float64) for s in spks]))
    split = np.array([assign[s] for s in spks])
    S = C @ C.T
    cross = split[:, None] != split[None, :]
    rep["max_cross_centroid_cos"] = float(S[cross].max()) if cross.any() else float("nan")
    flagged = set()
    for i, j in zip(*np.nonzero(np.triu(S > tau, 1) & cross)):
        rep["violations"].append({"kind": "centroid", "a": spks[i], "b": spks[j], "cos": float(S[i, j])})
        flagged.update(s for s in (spks[i], spks[j]) if assign[s] != "train_48k")
    for i, s in enumerate(spks):
        if assign[s] == "train_48k" or s not in clip_embs:
            continue
        other = cross[i]
        if not other.any():
            continue
        best = (_l2n(np.asarray(clip_embs[s], np.float64)) @ C[other].T).max(1)
        frac = float((best > tau).mean())
        if frac > max_clip_frac:
            rep["violations"].append({"kind": "clips", "a": s, "frac": frac})
            flagged.add(s)
    rep["flagged"] = sorted(flagged)
    return rep


def _clip_roles(spk: str, role: str, clips: Sequence[Mapping], cfg: SplitConfig,
                rng: np.random.Generator) -> Dict[str, str]:
    cl = sorted(clips, key=lambda c: c["clip_id"])
    order = rng.permutation(len(cl))
    out = {}
    for rank_i, j in enumerate(order):
        cid = cl[int(j)]["clip_id"]
        if role == "enroll":
            out[cid] = ("ref_eval" if rank_i < cfg.n_ref_clips else
                        "enroll" if rank_i < cfg.n_ref_clips + cfg.n_enroll_clips else "enroll_unused")
        elif role == "source":
            out[cid] = "source" if rank_i < cfg.min_source_clips else "source_unused"
        else:
            out[cid] = role
    return out


def make_splits(speakers: Sequence[Mapping], clips_by_spk: Mapping[str, Sequence[Mapping]], cfg: SplitConfig,
                centroids: Optional[Mapping[str, np.ndarray]] = None,
                clip_embs: Optional[Mapping[str, np.ndarray]] = None) -> Dict[str, object]:
    """Deterministic speaker-disjoint split. ``speakers``: dicts with ``spk``, ``dur_s``, ``n_clips``, ``f0_med_hz``.

    * Unseen (gate / dev) speakers need ``>= min_unseen_sec``, ``>= min_source_clips`` clips and a singleton ECAPA
      identity group; the lowest / highest F0 bins each contribute ``n_enroll_per_side`` enroll speakers with
      ``>= n_ref_clips + n_enroll_clips`` clips. Exactly ``min_source_clips`` / ``n_ref_clips + n_enroll_clips`` clips
      are reserved per source / enroll speaker (``clip_roles``).
    * ``val_seen`` speakers are accepted only if they still satisfy the train minimums AFTER removing their val clips,
      and failures are replenished until ``n_val_seen_speakers * val_seen_clips`` clips are reached.
    * With ``centroids`` a post-split cross-split ECAPA identity check (centroid + clip level) excludes flagged unseen
      speakers; any resulting cardinality shortfall raises unless ``allow_short_bins``.

    Returns ``{"assign", "val_seen_clips", "roles", "clip_roles", "report"}``.
    """
    rng = np.random.default_rng(cfg.seed)
    spks = sorted(speakers, key=lambda s: s["spk"])
    assign: Dict[str, str] = {}
    report: Dict[str, object] = {"bins": {}, "config": asdict(cfg)}
    roles: Dict[str, str] = {}
    clip_roles: Dict[str, str] = {}
    groups = identity_groups(centroids, cfg.cross_split_tau) if centroids else {}
    gsize: Dict[int, int] = {}
    for g in groups.values():
        gsize[g] = gsize.get(g, 0) + 1
    report["shared_identity_speakers"] = sorted(s for s, g in groups.items() if gsize[g] > 1)

    def unseen_ok(s) -> bool:
        return (s["dur_s"] >= cfg.min_unseen_sec and s["n_clips"] >= cfg.min_source_clips
                and gsize.get(groups.get(s["spk"], -1), 1) == 1)

    def short(msg: str) -> None:
        if not cfg.allow_short_bins:
            raise RuntimeError(msg)

    last = len(F0_BINS) - 1
    for split, n_per in (("val_gate_unseen_48k", cfg.n_gate_per_bin), ("val_dev_unseen_48k", cfg.n_dev_per_bin)):
        chosen: List[dict] = []
        for b in range(len(F0_BINS)):
            pool = [s for s in spks if s["spk"] not in assign and unseen_ok(s) and f0_bin(s["f0_med_hz"]) == b]
            perm = [pool[i] for i in rng.permutation(len(pool))]
            enroll: List[dict] = []
            if b in (0, last):
                need = cfg.n_ref_clips + cfg.n_enroll_clips
                enroll = [s for s in perm if s["n_clips"] >= need][: cfg.n_enroll_per_side]
                if len(enroll) < cfg.n_enroll_per_side:
                    short(f"{split}: F0 bin {F0_BINS[b]} has {len(enroll)} enroll-eligible speakers "
                          f"(>= {need} clips) < {cfg.n_enroll_per_side}")
            rest = [s for s in perm if s not in enroll][: max(0, n_per - len(enroll))]
            pick = enroll + rest
            if len(pick) < n_per:
                short(f"{split}: F0 bin {F0_BINS[b]} has {len(pick)} eligible speakers < {n_per}")
            for s in pick:
                assign[s["spk"]] = split
            for s in enroll:
                roles[s["spk"]] = "enroll"
            chosen += rest
            report["bins"][f"{split}:{b}"] = len(pick)
        for i, s in enumerate(chosen):
            roles[s["spk"]] = "source" if i < cfg.n_source else "spare"
    remaining = [s for s in spks if s["spk"] not in assign]
    vs_pool = [s for s in remaining if s["n_clips"] >= cfg.min_train_clips + cfg.val_seen_clips]
    vs_spk: List[str] = []
    val_seen_clips: set = set()
    replaced = 0
    for i in rng.permutation(len(vs_pool)):
        if len(vs_spk) >= cfg.n_val_seen_speakers:
            break
        spk = vs_pool[int(i)]["spk"]
        cl = sorted(clips_by_spk[spk], key=lambda c: c["clip_id"])
        pick = {cl[int(j)]["clip_id"] for j in rng.permutation(len(cl))[: cfg.val_seen_clips]}
        kept = [c for c in cl if c["clip_id"] not in pick]
        if float(sum(c["dur_s"] for c in kept)) >= cfg.min_train_sec and len(kept) >= cfg.min_train_clips:
            vs_spk.append(spk)
            val_seen_clips |= pick
        else:
            replaced += 1
    if len(vs_spk) < cfg.n_val_seen_speakers:
        short(f"val_seen: only {len(vs_spk)} eligible speakers < {cfg.n_val_seen_speakers}")
    dropped = []
    for s in remaining:
        cl = [c for c in clips_by_spk[s["spk"]] if c["clip_id"] not in val_seen_clips]
        if float(sum(c["dur_s"] for c in cl)) >= cfg.min_train_sec and len(cl) >= cfg.min_train_clips:
            assign[s["spk"]] = "train_48k"
        else:
            dropped.append(s["spk"])
    if centroids:
        xs = cross_split_identity_check(assign, centroids, clip_embs or {}, cfg.cross_split_tau,
                                        cfg.max_cross_clip_frac)
        for spk in xs["flagged"]:
            report["bins"][f"{assign[spk]}:{f0_bin(next(s['f0_med_hz'] for s in spks if s['spk'] == spk))}"] -= 1
            assign.pop(spk)
            roles.pop(spk, None)
        report["cross_split"] = xs
        if xs["flagged"]:
            short(f"cross-split identity violations excluded unseen speakers {xs['flagged']}")
    for spk, split in assign.items():
        if split != "train_48k":
            clip_roles.update(_clip_roles(spk, roles.get(spk, "spare"), clips_by_spk[spk], cfg, rng))
    report.update(n_train=sum(v == "train_48k" for v in assign.values()), n_val_seen_speakers=len(vs_spk),
                  n_val_seen_clips=len(val_seen_clips), val_seen_replenished=replaced, dropped_short=len(dropped))
    return {"assign": assign, "val_seen_clips": val_seen_clips, "roles": roles, "clip_roles": clip_roles,
            "report": report}
