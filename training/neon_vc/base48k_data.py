"""Packed mmap shards + speaker-balanced sampling for ``mvc_v6_base_jp_48k`` (design v2 §1.4-1.5).

Layout of ``data_dir``::

    pcm48_shard_XX.bin   int16 little-endian 48 kHz mono PCM, clips back to back
    rmvpe_shard_XX.bin   float16 [T, 2] = (f0_hz, uv_prob) per 10 ms frame, aligned 1:1 with T = n_samples // 480
    {split}_index.jsonl  one row per clip: clip_id, spk_idx, spk_raw_id, shard_id, sample_offset, n_samples,
                         frame_offset, n_frames, f0_med_hz, voiced_ratio, r_12_16_db, r_16_20_db, active_rms_db
                         (+ "role" on unseen splits: source / enroll / ref_eval / spare)
    speakers.json        {"train": [{spk_idx, spk_raw_id, dur_s, n_clips, f0_med_hz}], "roles": {...}, ...}
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Sequence

import numpy as np
import torch

from neon_vc.base48k_frontend import HOP48, L_MAX, R_MAX, SEG_FRAMES, window_geometry

INDEX_FIELDS = ("clip_id", "spk_idx", "spk_raw_id", "shard_id", "sample_offset", "n_samples", "frame_offset",
                "n_frames", "f0_med_hz", "voiced_ratio", "r_12_16_db", "r_16_20_db", "active_rms_db")
OPTIONAL_FIELDS = ("role",)  # unseen splits: source / enroll / ref_eval / spare


# --------------------------------------------------------------------------------------------- writing


class ShardWriter:
    """Round-robins clips into ``n_shards`` balanced shards (each new clip goes to the currently smallest shard)."""

    def __init__(self, out_dir: Path, n_shards: int = 64):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.n = int(n_shards)
        self.pcm = [open(self.out_dir / f"pcm48_shard_{i:02d}.bin", "wb") for i in range(self.n)]
        self.feat = [open(self.out_dir / f"rmvpe_shard_{i:02d}.bin", "wb") for i in range(self.n)]
        self.samples = [0] * self.n
        self.frames = [0] * self.n

    def add(self, pcm48: np.ndarray, feat: np.ndarray) -> Dict[str, int]:
        """``pcm48`` float in [-1, 1] (length multiple of 480), ``feat [T, 2]`` with ``T == len // 480``."""
        n_frames = pcm48.shape[0] // HOP48
        if pcm48.shape[0] != n_frames * HOP48 or feat.shape != (n_frames, 2):
            raise ValueError(f"pcm {pcm48.shape} / feat {feat.shape} misaligned")
        i = int(np.argmin(self.samples))
        rec = {"shard_id": i, "sample_offset": self.samples[i], "n_samples": int(pcm48.shape[0]),
               "frame_offset": self.frames[i], "n_frames": int(n_frames)}
        self.pcm[i].write(np.clip(np.round(pcm48 * 32767.0), -32768, 32767).astype("<i2").tobytes())
        self.feat[i].write(np.asarray(feat, "<f2").tobytes())
        self.samples[i] += int(pcm48.shape[0])
        self.frames[i] += int(n_frames)
        return rec

    def close(self) -> None:
        for f in self.pcm + self.feat:
            f.close()


def write_index(path: Path, rows: Sequence[Mapping]) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in INDEX_FIELDS + OPTIONAL_FIELDS if k in r}) + "\n")


def read_index(path: Path) -> List[Dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# --------------------------------------------------------------------------------------------- reading


class ShardStore:
    """Lazily opened read-only ``np.memmap`` views (open once per DataLoader worker)."""

    def __init__(self, data_dir: Path):
        self.dir = Path(data_dir)
        self._pcm: Dict[int, np.memmap] = {}
        self._feat: Dict[int, np.memmap] = {}

    def _open(self, sid: int):
        if sid not in self._pcm:
            self._pcm[sid] = np.memmap(self.dir / f"pcm48_shard_{sid:02d}.bin", dtype="<i2", mode="r")
            f = np.memmap(self.dir / f"rmvpe_shard_{sid:02d}.bin", dtype="<f2", mode="r")
            self._feat[sid] = f.reshape(-1, 2)
        return self._pcm[sid], self._feat[sid]

    def pcm(self, row: Mapping, f0: int = 0, f1: Optional[int] = None) -> np.ndarray:
        p, _ = self._open(int(row["shard_id"]))
        f1 = int(row["n_frames"]) if f1 is None else f1
        a = int(row["sample_offset"]) + f0 * HOP48
        return p[a:a + (f1 - f0) * HOP48].astype(np.float32) / 32768.0

    def feat(self, row: Mapping, f0: int = 0, f1: Optional[int] = None) -> np.ndarray:
        _, ft = self._open(int(row["shard_id"]))
        f1 = int(row["n_frames"]) if f1 is None else f1
        a = int(row["frame_offset"])
        return ft[a + f0:a + f1].astype(np.float32)


# --------------------------------------------------------------------------------------------- sampling


def speaker_probs(durations: Sequence[float], alpha: float = 0.5, d_cap: float = 3600.0) -> np.ndarray:
    """``p(s) ∝ min(D_s, D_cap) ** alpha``."""
    w = np.minimum(np.asarray(durations, np.float64), d_cap) ** alpha
    return w / w.sum()


def draw_rng(base_seed: int, rank: int, draw_idx: int) -> np.random.Generator:
    """Counter-based RNG: draw ``draw_idx`` of rank ``rank`` depends ONLY on ``(base_seed, draw_idx, rank)``."""
    return np.random.default_rng(np.random.SeedSequence([int(base_seed) % (2 ** 63), int(rank), int(draw_idx)]))


class SegmentSampler(torch.utils.data.IterableDataset):
    """Infinite, resumable stream of training segments with exact ContentStudent context windows.

    Item ``j`` of batch ``b`` (global draw ``b * batch_size + j`` of this rank) is drawn from
    :func:`draw_rng` ``(base_seed, rank, draw)``. DataLoader worker ``w`` of ``W`` produces exactly the batches
    ``b = start_batch + w, start_batch + w + W, ...`` and the DataLoader returns worker batches round-robin in order, so
    the batch sequence is independent of ``num_workers`` and a resume at ``start_batch = global_step`` reproduces the
    uninterrupted trajectory bit-exactly. Each item: ``w48`` (``[(L + seg + R) * 480]``), ``feat`` (``[seg, 2]``), ``L``,
    ``R``, ``sid``, ``clip_id``, ``st``, ``draw``.
    """

    def __init__(self, data_dir: Path, rows: Sequence[Mapping], n_speakers: int, *, seg: int = SEG_FRAMES,
                 alpha: float = 0.5, d_cap: float = 3600.0, base_seed: int = 2026, rank: int = 0,
                 batch_size: int = 1, start_batch: int = 0, l_max: int = L_MAX, r_max: int = R_MAX):
        super().__init__()
        self.data_dir, self.seg, self.l_max, self.r_max = Path(data_dir), int(seg), int(l_max), int(r_max)
        self.rows = [r for r in rows if int(r["n_frames"]) >= self.seg]
        by_spk: Dict[int, List[int]] = {}
        for i, r in enumerate(self.rows):
            by_spk.setdefault(int(r["spk_idx"]), []).append(i)
        self.spk_ids = sorted(by_spk)
        if not self.spk_ids or max(self.spk_ids) >= n_speakers:
            raise ValueError("speaker indices must be in [0, n_speakers)")
        dur = [sum(self.rows[i]["n_samples"] for i in by_spk[s]) / 48000.0 for s in self.spk_ids]
        self.p_spk = speaker_probs(dur, alpha, d_cap)
        self.clips = [np.asarray(by_spk[s]) for s in self.spk_ids]
        self.p_clip = []
        for s, idx in zip(self.spk_ids, self.clips):
            w = np.array([max(1, int(self.rows[i]["n_frames"]) - self.seg + 1) for i in idx], np.float64)
            self.p_clip.append(w / w.sum())
        self.base_seed, self.rank = int(base_seed), int(rank)
        self.batch_size, self.start_batch = max(1, int(batch_size)), int(start_batch)

    def draw(self, rng: np.random.Generator, store: ShardStore) -> Dict:
        k = int(rng.choice(len(self.spk_ids), p=self.p_spk))
        row = self.rows[int(self.clips[k][rng.choice(len(self.clips[k]), p=self.p_clip[k])])]
        T = int(row["n_frames"])
        st = int(rng.integers(0, T - self.seg + 1))
        L, R = window_geometry(st, T, self.seg, self.l_max, self.r_max)
        return {"w48": store.pcm(row, st - L, st + self.seg + R), "feat": store.feat(row, st, st + self.seg),
                "L": L, "R": R, "st": st, "sid": int(row["spk_idx"]), "clip_id": str(row["clip_id"])}

    def item(self, draw_idx: int, store: ShardStore) -> Dict:
        return {**self.draw(draw_rng(self.base_seed, self.rank, draw_idx), store), "draw": int(draw_idx)}

    def __iter__(self) -> Iterator[Dict]:
        info = torch.utils.data.get_worker_info()
        wid, n_w = (0, 1) if info is None else (info.id, info.num_workers)
        store = ShardStore(self.data_dir)
        for b in itertools.count(self.start_batch + wid, n_w):
            for j in range(self.batch_size):
                yield self.item(b * self.batch_size + j, store)


def make_train_loader(ds: "SegmentSampler", batch_size: int, num_workers: int, seed: int, rank: int,
                      pin_memory: bool = False):
    """DataLoader over :class:`SegmentSampler` with a PRIVATE generator, so constructing / iterating it never consumes
    the (restored) global Torch RNG."""
    gen = torch.Generator().manual_seed(int(seed) * 7919 + int(rank))
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, num_workers=num_workers, collate_fn=collate_segments,
                                       pin_memory=pin_memory, persistent_workers=num_workers > 0, generator=gen)


def dataset_fingerprint(data_dir: Path, splits: Sequence[str] = ("train",)) -> str:
    """SHA-256 over ``speakers.json`` and the given split indices (resume compatibility check)."""
    h = hashlib.sha256()
    d = Path(data_dir)
    for name in ["speakers.json"] + [f"{s}_index.jsonl" for s in splits]:
        p = d / name
        h.update(name.encode())
        h.update(p.read_bytes() if p.is_file() else b"<missing>")
    return h.hexdigest()


def speaker_table(spk_json: Mapping) -> List[List[object]]:
    """Canonical ``[[spk_idx, spk_raw_id], ...]`` (sorted by index) -- the emb_g row binding."""
    return sorted([[int(r["spk_idx"]), str(r["spk_raw_id"])] for r in spk_json.get("train", [])])


def collate_segments(items: Sequence[Mapping]) -> Dict:
    n = [it["w48"].shape[0] for it in items]
    w = np.zeros((len(items), max(n)), np.float32)
    for i, it in enumerate(items):
        w[i, :n[i]] = it["w48"]
    return {"w48": torch.from_numpy(w), "n48": torch.tensor(n), "feat": torch.from_numpy(np.stack([it["feat"] for it in items])),
            "L": torch.tensor([it["L"] for it in items]), "R": torch.tensor([it["R"] for it in items]),
            "sid": torch.tensor([it["sid"] for it in items]), "st": torch.tensor([it["st"] for it in items]),
            "clip_id": [it["clip_id"] for it in items], "draw": torch.tensor([it.get("draw", -1) for it in items])}


def load_speakers(data_dir: Path) -> Dict:
    return json.loads((Path(data_dir) / "speakers.json").read_text())


def frames_to_seconds(n: int) -> float:
    return n * HOP48 / 48000.0


def synth_voice(n_frames: int, f0: float, formant: float, rng: np.random.Generator, sr: int = 48000) -> np.ndarray:
    """Deterministic harmonic 'voice' with a vibrato, a resonance and a 2 % noise floor (full 24 kHz bandwidth)."""
    n = n_frames * HOP48
    t = np.arange(n) / sr
    inst = f0 * (1.0 + 0.03 * np.sin(2 * np.pi * 4.0 * t + rng.uniform(0, 6.28)))
    ph = 2 * np.pi * np.cumsum(inst) / sr
    y = np.zeros(n)
    for k in range(1, int(20000 // (f0 * 1.05))):
        y += np.exp(-((k * f0 - formant) / 1500.0) ** 2) * np.sin(k * ph) + 0.15 / k * np.sin(k * ph)
    env = np.minimum(1.0, np.minimum(t, t[-1] - t) / 0.05)
    y = y * env + 0.02 * rng.standard_normal(n)
    return (0.9 * y / np.max(np.abs(y))).astype(np.float32)


def make_synthetic_dataset(out_dir: Path, n_spk: int = 4, clips_per_spk: int = 3, seed: int = 0,
                           n_shards: int = 2) -> Path:
    """Tiny packed dataset (train / val_seen indices + speakers.json) for smoke tests only."""
    rng = np.random.default_rng(seed)
    d = Path(out_dir) / "data_shards"
    w = ShardWriter(d, n_shards)
    rows: Dict[str, List[Dict]] = {"train": [], "val_seen": [], "val_dev_unseen": []}
    spks = []
    for s in range(n_spk):
        f0 = 110.0 + 50.0 * s
        for c in range(clips_per_spk):
            T = int(rng.integers(300, 420))
            pcm = synth_voice(T, f0, 700.0 + 300.0 * s, rng)
            feat = np.stack([np.full(T, f0, np.float32), np.ones(T, np.float32)], 1)
            feat[:10, 1] = 0.0
            row = {"clip_id": f"syn{s}_{c}", "spk_idx": s, "spk_raw_id": f"synthetic-{s}", **w.add(pcm, feat),
                   "f0_med_hz": f0, "voiced_ratio": 0.97, "r_12_16_db": 0.0, "r_16_20_db": 0.0, "active_rms_db": -12.0}
            rows["val_seen" if c == clips_per_spk - 1 else "train"].append(row)
        spks.append({"spk_idx": s, "spk_raw_id": f"synthetic-{s}", "f0_med_hz": f0})
    for u in range(2):  # unseen dev speakers (index >= n_spk never addresses emb_g)
        f0 = 130.0 + 90.0 * u
        T = int(rng.integers(300, 420))
        feat = np.stack([np.full(T, f0, np.float32), np.ones(T, np.float32)], 1)
        rows["val_dev_unseen"].append({"clip_id": f"dev{u}", "spk_idx": n_spk + u, "spk_raw_id": f"unseen-{u}",
                                       **w.add(synth_voice(T, f0, 800.0 + 250.0 * u, rng), feat), "f0_med_hz": f0,
                                       "voiced_ratio": 1.0, "r_12_16_db": 0.0, "r_16_20_db": 0.0,
                                       "active_rms_db": -12.0, "role": "source"})
    w.close()
    for k, v in rows.items():
        write_index(d / f"{k}_index.jsonl", v)
    (d / "speakers.json").write_text(json.dumps({"train": spks, "n_train_speakers": n_spk, "synthetic": True}))
    return d
