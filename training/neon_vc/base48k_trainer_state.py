"""Resume safety, non-finite accounting and dev-unseen EMA evaluation for ``train_mvc_v6_base_jp.py`` (design v2 §4).

* :func:`resume_meta` / :func:`check_resume` -- the speaker table (``emb_g`` row binding) must match exactly; dataset
  fingerprint, world size, per-rank batch size and seed changes are rejected unless ``--allow-new-trajectory``.
* :class:`NonFiniteTracker` -- one count per failed global iteration (D / G failures tracked separately); the caller
  advances each scheduler only after a successful optimizer update.
* :func:`pick_sentinels`, :func:`prepare_dev`, :func:`evaluate_dev` -- deterministic rank-0 EMA evaluation of
  ``val_dev_unseen_48k`` sources converted into fixed low- / high-F0 seen sentinel speakers, clean AND with a fixed
  synthetic microphone perturbation, + source-leakage / target-similarity when a curation embedder is available.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch


class ResumeMismatch(RuntimeError):
    pass


def resume_meta(spk_table: Sequence, fingerprint: str, world: int, batch_size: int, seed: int) -> Dict[str, object]:
    return {"spk_table": [list(x) for x in spk_table], "dataset_fingerprint": str(fingerprint), "world": int(world),
            "batch_size": int(batch_size), "seed": int(seed)}


def check_resume(saved: Optional[Mapping], current: Mapping, allow_new_trajectory: bool = False) -> List[str]:
    """Raise :class:`ResumeMismatch` on incompatible state; returns notes for tolerated (opted-in) differences."""
    if not saved:
        raise ResumeMismatch("checkpoint has no resume metadata (spk_table / fingerprint); cannot verify emb_g binding")
    if [list(x) for x in saved.get("spk_table", [])] != [list(x) for x in current["spk_table"]]:
        raise ResumeMismatch("speaker table (spk_idx -> spk_raw_id) differs from the checkpoint: emb_g rows would be "
                             "silently re-bound to different speakers")
    notes = []
    for key in ("dataset_fingerprint", "world", "batch_size", "seed"):
        if saved.get(key) != current[key]:
            msg = f"{key}: checkpoint={saved.get(key)!r} current={current[key]!r}"
            if not allow_new_trajectory:
                raise ResumeMismatch(f"resume would change the training trajectory ({msg}); pass "
                                     "--allow-new-trajectory to continue on a new trajectory")
            notes.append(msg)
    return notes


class NonFiniteTracker:
    """Counts failed global iterations once (``failed_steps``), with separate ``d_failures`` / ``g_failures``."""

    def __init__(self, max_failed_steps: int = 3):
        self.max_failed_steps = int(max_failed_steps)
        self.failed_steps = self.d_failures = self.g_failures = 0

    def record(self, d_ok: bool, g_ok: bool) -> None:
        self.d_failures += int(not d_ok)
        self.g_failures += int(not g_ok)
        self.failed_steps += int(not (d_ok and g_ok))

    @property
    def exhausted(self) -> bool:
        return self.failed_steps >= self.max_failed_steps

    def state_dict(self) -> Dict[str, int]:
        return {"failed_steps": self.failed_steps, "d_failures": self.d_failures, "g_failures": self.g_failures}

    def load_state_dict(self, st: Mapping) -> None:
        self.failed_steps = int(st.get("failed_steps", 0))
        self.d_failures = int(st.get("d_failures", 0))
        self.g_failures = int(st.get("g_failures", 0))


# --------------------------------------------------------------------------------------------- dev-unseen EMA eval


def pick_sentinels(spk_json: Mapping, n_per_side: int = 1) -> List[Dict[str, float]]:
    """Fixed sentinel targets: the ``n_per_side`` lowest-F0 ("male") and highest-F0 ("female") training speakers."""
    tr = sorted((r for r in spk_json.get("train", []) if "f0_med_hz" in r),
                key=lambda r: (float(r["f0_med_hz"]), int(r["spk_idx"])))
    if not tr:
        return []
    pick = tr[:n_per_side] + [r for r in tr[-n_per_side:] if r not in tr[:n_per_side]]
    return [{"sid": int(r["spk_idx"]), "f0_med_hz": float(r["f0_med_hz"]),
             "tag": "low" if i < n_per_side else "high"} for i, r in enumerate(pick)]


def shift_f0(f0: torch.Tensor, src_med: float, tgt_med: float, cap_st: float = 12.0) -> torch.Tensor:
    """Voiced-frame F0 shift by the rounded, capped semitone ratio of medians (unvoiced stays 0)."""
    st = 0.0 if src_med <= 0 else max(-cap_st, min(cap_st, round(12.0 * math.log2(tgt_med / src_med))))
    return torch.where(f0 > 0, (f0 * 2.0 ** (st / 12.0)).clamp(50.0, 1100.0), f0)


@torch.no_grad()
def prepare_dev(rows: Sequence[Mapping], store, c_stu, device, n: int, max_frames: int, aug_cfg, seed: int,
                content_fn: Callable, sinc_fn: Callable, augment_fn: Callable, f0_fn: Callable) -> List[Dict]:
    """Deterministic dev-unseen items with a clean AND a fixed-seed synthetic-mic phone stream."""
    rows = sorted(rows, key=lambda r: (r.get("role") != "source", str(r["clip_id"])))[:n]
    out = []
    for i, r in enumerate(rows):
        T = min(int(r["n_frames"]), max_frames)
        w48 = torch.from_numpy(store.pcm(r, 0, T)).to(device)
        g = torch.Generator().manual_seed(int(seed) + i)
        w16 = sinc_fn(w48)
        f0 = f0_fn(torch.from_numpy(store.feat(r, 0, T)).to(device))
        voiced = f0[f0 > 0]
        out.append({"clip_id": str(r["clip_id"]), "f0": f0[None].cpu(), "w16": w16.cpu(),
                    "f0_med": float(voiced.median()) if voiced.numel() else 0.0,
                    "phone": {"clean": content_fn(c_stu, w16, 40)[None, :T].cpu(),
                              "mic": content_fn(c_stu, augment_fn(w48, aug_cfg, g), 40)[None, :T].cpu()}})
    return out


def _resample48_16(y: torch.Tensor) -> np.ndarray:
    from torchaudio.functional import resample

    return resample(y.float().cpu(), 48000, 16000).numpy()


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, np.float64).reshape(-1), np.asarray(b, np.float64).reshape(-1)
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


@torch.no_grad()
def evaluate_dev(net_g, ap, items: Sequence[Mapping], sentinels: Sequence[Mapping], z_scale: float,
                 sfm_fn: Callable, coarse_fn: Callable, embed: Optional[Callable] = None,
                 tgt_refs: Optional[Mapping[int, np.ndarray]] = None, seed: int = 4321) -> Dict[str, float]:
    """EMA conversion of every dev item into every sentinel, clean and mic-perturbed. Returns flat means
    ``dev_unseen_{clean|mic}_{metric}`` (+ per-sentinel-side ``..._{low|high}_...``)."""
    net_g.eval()
    dev = next(net_g.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    acc: Dict[str, List[float]] = {}

    def put(k: str, v: float) -> None:
        acc.setdefault(k, []).append(float(v))

    for it in items:
        src_emb = embed(it["w16"].numpy()) if embed is not None else None
        for sen in sentinels:
            f0 = shift_f0(it["f0"].to(dev), it["f0_med"], sen["f0_med_hz"])
            g = net_g.emb_g(torch.tensor([sen["sid"]], device=dev)).unsqueeze(-1)
            for cond, phone in it["phone"].items():
                phone = phone.to(dev)
                T = phone.shape[1]
                m_p, logs_p, x_mask = net_g.enc_p(phone, coarse_fn(f0), torch.tensor([T], device=dev))
                noise = torch.randn(m_p.shape, generator=gen).to(dev)
                z = net_g.flow((m_p + torch.exp(logs_p) * noise * z_scale) * x_mask, x_mask, g=g, reverse=True)
                y = net_g.dec(z * x_mask, f0, g=g)[:, 0]
                for pre in (f"dev_unseen_{cond}", f"dev_unseen_{cond}_{sen['tag']}"):
                    put(f"{pre}_sfm_3_10k", sfm_fn(y[0], f0[0] > 0))
                    put(f"{pre}_gen_rms", float(y.pow(2).mean().sqrt()))
                if embed is not None:
                    e = embed(_resample48_16(y[0]))
                    put(f"dev_unseen_{cond}_sim_source", _cos(e, src_emb))
                    if tgt_refs and sen["sid"] in tgt_refs:
                        put(f"dev_unseen_{cond}_sim_target", _cos(e, tgt_refs[sen["sid"]]))
    net_g.train()
    return {k: float(np.nanmean(v)) if v else float("nan") for k, v in acc.items()}
