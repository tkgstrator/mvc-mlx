"""Multi-GPU DDP trainer for the bounded-lookahead causal RMVPE-distilled pitch student.

    torchrun --standalone --nproc-per-node=4 scripts/train_mvc_rmvpe_student.py \\
        --audio-root v3/audio \\
        --rmvpe-path /tmp/neon.EdAPk26R/mvc05_rvc/Resources/predictors/rmvpe.pt \\
        --lookahead-ms 0 20 40 --batch-per-gpu 32 --crop-sec 2.56 --steps 6000 \\
        --eval-inputs-dir /tmp/neon.EdAPk26R/eval_inputs --out-dir "$OUT/pitch"

* Data: ``manifest.jsonl`` + ``.pcm`` shards (24 kHz int16) read directly, resampled to 16 kHz on the GPU.
  ``speaker`` is excluded, 64 speakers (incl. low-F0 male) are held out, low-register (<165 Hz) speakers fill 50 % of crops.
* Teacher: frozen :class:`BatchedRMVPE` network salience on clean (or matched-noisy) 16 kHz crops.
* Student: all lookahead heads (default 0/20/40 ms) trained from ONE shared causal backbone pass.
* Loss (per head, averaged): 4*BCE(sal,q) + 1*BCE(uv,v) + 0.5*voiced local-cents SmoothL1(err/50) + 0.1*voiced d(err) SmoothL1.
* BF16 autocast, AdamW(5e-4, wd 1e-2), 300-step warmup + cosine to 5e-5, clip 1.0, EMA 0.999.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neon_vc.mvc_rmvpe_student import (  # noqa: E402
    RMVPEStudent, count_params, decode_cents_from_probs, distill_loss, extract_rmvpe_teacher_salience,
)

EXCLUDED_SPK = ""
MALE_NAMES = {
    "common_voice_ja_38853932_16k.wav",
    "common_voice_ja_38898180_16k.wav",
    "common_voice_ja_38925334_16k.wav",
}
LOW_F0_HZ = 165.0
SR_IN, SR = 24000, 16000
HOP = 160
AUG_NAMES = ("clean", "noise", "eq_gain", "rir", "noise_clip")
AUG_PROBS = (0.35, 0.25, 0.20, 0.10, 0.10)


# ============================================================================================ augmentation (GPU)
def _rfft_freqs(n: int, device) -> torch.Tensor:
    return torch.fft.rfftfreq(n, 1.0 / SR).to(device)


def colored_noise(kind: torch.Tensor, n: int) -> torch.Tensor:
    """``kind`` [B] in {0 white, 1 pink, 2 brown, 3 hum} -> unit-variance noise [B, n] (vectorised, GPU)."""
    B, dev = kind.numel(), kind.device
    white = torch.randn(B, n, device=dev)
    spec = torch.fft.rfft(white, dim=-1)
    f = _rfft_freqs(n, dev).clamp_min(20.0)
    shape = torch.ones(B, f.numel(), device=dev)
    shape = torch.where((kind == 1).unsqueeze(1), (f.rsqrt() * math.sqrt(1000.0)).unsqueeze(0).expand(B, -1), shape)
    shape = torch.where((kind == 2).unsqueeze(1), (1.0 / f * 1000.0).unsqueeze(0).expand(B, -1), shape)
    out = torch.fft.irfft(spec * shape, n=n, dim=-1)
    hum = kind == 3
    if bool(hum.any()):
        t = torch.arange(n, device=dev) / SR
        base = torch.where(torch.rand(B, device=dev) < 0.5, 50.0, 60.0).unsqueeze(1)
        h = torch.zeros(B, n, device=dev)
        for k in range(1, 7):
            amp = torch.rand(B, 1, device=dev) / k
            h = h + amp * torch.sin(2 * math.pi * base * k * t + 6.2832 * torch.rand(B, 1, device=dev))
        out = torch.where(hum.unsqueeze(1), h + 0.05 * out, out)
    return out / out.std(dim=-1, keepdim=True).clamp_min(1e-6)


def add_noise(x: torch.Tensor, snr_lo: float, snr_hi: float) -> torch.Tensor:
    B, n = x.shape
    kind = torch.randint(0, 4, (B,), device=x.device)
    noise = colored_noise(kind, n)
    snr = torch.empty(B, 1, device=x.device).uniform_(snr_lo, snr_hi)
    sig_pow = x.pow(2).mean(-1, keepdim=True).clamp_min(1e-8)
    noise = noise * torch.sqrt(sig_pow / (10.0 ** (snr / 10.0)))
    return x + noise


def eq_bandwidth_gain(x: torch.Tensor) -> torch.Tensor:
    """Random home-mic response: spectral tilt + peaking bumps + band-limiting + random gain (-12..+6 dB)."""
    B, n = x.shape
    dev = x.device
    f = _rfft_freqs(n, dev).clamp_min(1.0)
    logf = torch.log2(f / 1000.0).unsqueeze(0)                                    # octaves re 1 kHz
    db = torch.empty(B, 1, device=dev).uniform_(-3.0, 3.0) * logf                 # tilt (dB / octave)
    for _ in range(3):
        c = torch.empty(B, 1, device=dev).uniform_(math.log2(0.2), math.log2(6.0))
        w = torch.empty(B, 1, device=dev).uniform_(0.4, 1.4)
        g = torch.empty(B, 1, device=dev).uniform_(-6.0, 6.0)
        db = db + g * torch.exp(-0.5 * ((logf - c) / w) ** 2)
    hp = torch.empty(B, 1, device=dev).uniform_(60.0, 250.0)
    lp = torch.empty(B, 1, device=dev).uniform_(3500.0, 7800.0)
    use_hp = (torch.rand(B, 1, device=dev) < 0.7).float()
    use_lp = (torch.rand(B, 1, device=dev) < 0.7).float()
    hp_gain = torch.sigmoid((f.unsqueeze(0) - hp) / (0.15 * hp))
    lp_gain = torch.sigmoid((lp - f.unsqueeze(0)) / (0.08 * lp))
    mag = (10.0 ** (db / 20.0)) * (1 - use_hp + use_hp * hp_gain) * (1 - use_lp + use_lp * lp_gain)
    y = torch.fft.irfft(torch.fft.rfft(x, dim=-1) * mag, n=n, dim=-1)
    gain_db = torch.empty(B, 1, device=dev).uniform_(-12.0, 6.0)
    return (y * (10.0 ** (gain_db / 20.0))).clamp(-1.0, 1.0)


def synthetic_rir_conv(x: torch.Tensor) -> torch.Tensor:
    """Direct path + exponentially decaying noise tail (RT60 20-120 ms), FFT convolution, RMS preserving."""
    B, n = x.shape
    dev = x.device
    lh = int(0.14 * SR)
    rt60 = torch.empty(B, 1, device=dev).uniform_(0.02, 0.12)
    t = torch.arange(lh, device=dev).unsqueeze(0) / SR
    tail = torch.randn(B, lh, device=dev) * torch.exp(-6.9078 * t / rt60)
    tail[:, :16] = 0.0
    tail = tail / tail.pow(2).sum(-1, keepdim=True).sqrt().clamp_min(1e-6)
    drr_db = torch.empty(B, 1, device=dev).uniform_(-2.0, 10.0)                   # direct-to-reverberant ratio
    h = tail * (10.0 ** (-drr_db / 20.0))
    h[:, 0] = h[:, 0] + 1.0
    nfft = n + lh
    y = torch.fft.irfft(torch.fft.rfft(x, n=nfft, dim=-1) * torch.fft.rfft(h, n=nfft, dim=-1), n=nfft, dim=-1)[:, :n]
    r0 = x.pow(2).mean(-1, keepdim=True).clamp_min(1e-8).sqrt()
    r1 = y.pow(2).mean(-1, keepdim=True).clamp_min(1e-8).sqrt()
    return y * (r0 / r1)


def soft_clip_or_compress(x: torch.Tensor) -> torch.Tensor:
    B, n = x.shape
    drive = torch.empty(B, 1, device=x.device).uniform_(1.5, 6.0)
    clipped = torch.tanh(drive * x) / torch.tanh(drive)
    env = F.avg_pool1d(x.abs().unsqueeze(1), 321, stride=1, padding=160).squeeze(1)
    ratio = torch.empty(B, 1, device=x.device).uniform_(2.0, 6.0)
    thr = torch.empty(B, 1, device=x.device).uniform_(0.05, 0.2)
    gain = (env.clamp_min(thr) / thr) ** (1.0 / ratio - 1.0)
    comp = x * gain
    pick = (torch.rand(B, 1, device=x.device) < 0.5)
    return torch.where(pick, clipped, comp).clamp(-1.0, 1.0)


def augment_batch(x: torch.Tensor, force_aug: bool = False):
    """Returns ``(x_aug [B, N], cat [B])`` with category ids per ``AUG_NAMES`` (35/25/20/10/10 %)."""
    B = x.size(0)
    dev = x.device
    probs = torch.tensor(AUG_PROBS, device=dev)
    if force_aug:
        probs = probs.clone(); probs[0] = 0.0
    cat = torch.multinomial(probs / probs.sum(), B, replacement=True)
    out = x.clone()
    sel = (cat == 1).nonzero(as_tuple=True)[0]
    if sel.numel():
        out[sel] = add_noise(x[sel], 5.0, 25.0).clamp(-1.0, 1.0)
    sel = (cat == 2).nonzero(as_tuple=True)[0]
    if sel.numel():
        out[sel] = eq_bandwidth_gain(x[sel])
    sel = (cat == 3).nonzero(as_tuple=True)[0]
    if sel.numel():
        out[sel] = synthetic_rir_conv(x[sel]).clamp(-1.0, 1.0)
    sel = (cat == 4).nonzero(as_tuple=True)[0]
    if sel.numel():
        out[sel] = soft_clip_or_compress(add_noise(x[sel], 10.0, 25.0).clamp(-1.0, 1.0))
    return out, cat


# ============================================================================================ data
def load_manifest(audio_root: Path):
    rows = [json.loads(l) for l in (audio_root / "manifest.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r[3] != EXCLUDED_SPK and int(r[2]) >= SR_IN]  # STRICT speaker exclusion; >= 1 s
    by_spk: dict[str, list] = {}
    for r in rows:
        by_spk.setdefault(r[3], []).append(r)
    assert EXCLUDED_SPK not in by_spk, "speaker leaked into the student training manifest!"
    return by_spk


class CropSource:
    """Random 24 kHz crops from packed PCM shards: DC removal, silence rejection, peak normalisation to 0.9."""

    def __init__(self, root: Path, spk_rows: dict, crop: int, seed: int):
        self.root, self.crop = Path(root), int(crop)
        self.spk_rows = spk_rows
        self.rng = np.random.default_rng(seed)
        self.maps: dict = {}
        self.cdf = {s: np.cumsum([r[2] for r in rows]) / float(sum(r[2] for r in rows)) for s, rows in spk_rows.items()}

    def crop_from(self, spk: str):
        rows = self.spk_rows[spk]
        r = rows[int(np.searchsorted(self.cdf[spk], self.rng.random()).clip(0, len(rows) - 1))]
        name, pos, size = r[0], int(r[1]), int(r[2])
        mm = self.maps.get(name)
        if mm is None:
            mm = self.maps[name] = np.memmap(self.root / (name + ".pcm"), dtype="<i2", mode="r")
        n = min(size, self.crop)
        start = pos + int(self.rng.integers(max(1, size - self.crop + 1)))
        x = mm[start:start + n].astype(np.float32) / 32768.0
        x = x - x.mean()
        pk = float(np.max(np.abs(x))) if x.size else 0.0
        if x.std() < 0.003 or pk < 1e-3:
            return None
        x = x / pk * 0.9
        if x.size < self.crop:
            x = np.pad(x, (0, self.crop - x.size))
        return x.astype(np.float32, copy=False)

    def batch(self, spks_pool_low, spks_pool_all, n: int, p_low: float):
        out = []
        for _ in range(50 * n):
            pool = spks_pool_low if (len(spks_pool_low) and self.rng.random() < p_low) else spks_pool_all
            c = self.crop_from(pool[int(self.rng.integers(len(pool)))])
            if c is not None:
                out.append(c)
                if len(out) == n:
                    return np.stack(out)
        raise RuntimeError("too many silent crops")


class Prefetcher:
    def __init__(self, source: CropSource, low, all_, batch: int, p_low: float, depth: int = 4):
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.stop = threading.Event()
        self.args = (source, low, all_, batch, p_low)
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        src, low, all_, b, p = self.args
        try:
            while not self.stop.is_set():
                w = torch.from_numpy(src.batch(low, all_, b, p))
                if torch.cuda.is_available():
                    w = w.pin_memory()
                while not self.stop.is_set():
                    try:
                        self.q.put(w, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:  # surfaced in next()
            self.q.put(e)

    def next(self, device):
        item = self.q.get()
        if isinstance(item, BaseException):
            raise item
        return item.to(device, non_blocking=True)

    def close(self):
        self.stop.set()


def estimate_speaker_f0(audio_root, by_spk, teacher, resampler, device, rank, world, crop, n_clips=2, bs=64, seed=7):
    """Fast per-speaker median voiced F0 (Hz) using the teacher itself; sharded across ranks."""
    names = sorted(by_spk)
    mine = names[rank::world]
    src = CropSource(Path(audio_root), by_spk, crop, seed + rank)
    result: dict[str, float] = {}
    jobs = [(s, c) for s in mine for c in range(n_clips)]
    for i in range(0, len(jobs), bs):
        chunk = jobs[i:i + bs]
        crops, owners = [], []
        for s, _ in chunk:
            x = None
            for _try in range(5):
                x = src.crop_from(s)
                if x is not None:
                    break
            if x is not None:
                crops.append(x); owners.append(s)
        if not crops:
            continue
        w16 = resampler(torch.from_numpy(np.stack(crops)).to(device))
        _, v, hz = extract_rmvpe_teacher_salience(teacher, w16)
        for k, s in enumerate(owners):
            m = v[k] > 0.5
            if int(m.sum()) >= 10:
                result.setdefault(s, []).append(float(hz[k][m].median()))
    out = {s: float(np.median(v)) for s, v in result.items()}
    return out


# ============================================================================================ metrics
class PitchMetrics:
    """Accumulates voiced cent error / UV F1 over many batches."""

    def __init__(self):
        self.err: list[torch.Tensor] = []
        self.cnt = {"uv_tp": 0, "uv_fp": 0, "uv_fn": 0, "sal_tp": 0, "sal_fp": 0, "sal_fn": 0}

    @torch.no_grad()
    def add(self, sal, uvl, q, v, thred=0.03):
        T = min(sal.size(1), q.size(1))
        sal, uvl, q, v = sal[:, :T].float(), uvl[:, :T].float(), q[:, :T].float(), v[:, :T].float()
        p = torch.sigmoid(sal)
        conf, c = p.max(-1)
        err = decode_cents_from_probs(p, c) - decode_cents_from_probs(q, q.argmax(-1))
        m = v > 0.5
        self.err.append(err[m].cpu())
        for tag, pred in (("uv", torch.sigmoid(uvl) >= 0.5), ("sal", conf >= thred)):
            self.cnt[tag + "_tp"] += int((pred & m).sum())
            self.cnt[tag + "_fp"] += int((pred & ~m).sum())
            self.cnt[tag + "_fn"] += int((~pred & m).sum())

    def result(self) -> dict:
        e = torch.cat(self.err) if self.err else torch.zeros(0)
        a = e.abs()
        out = {"n_voiced": int(a.numel())}
        if a.numel():
            wrapped = (a - 1200.0 * torch.round(a / 1200.0)).abs()
            out.update(med_abs_cents=float(a.median()), pct_gt50=float((a > 50).float().mean() * 100),
                       octave_err_pct=float((((a > 600) & (wrapped < 150)).float().mean()) * 100))
        for tag in ("uv", "sal"):
            tp, fp, fn = (self.cnt[f"{tag}_{k}"] for k in ("tp", "fp", "fn"))
            out[f"{tag}_f1"] = 2 * tp / max(1, 2 * tp + fp + fn)
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


# ============================================================================================ small utils
class AllHeads(nn.Module):
    """DDP-friendly wrapper: one backbone pass, every lookahead head."""

    def __init__(self, m: RMVPEStudent):
        super().__init__()
        self.m = m

    def forward(self, w16):
        return self.m.forward_all(w16)


def lr_at(step: int, base: float, final: float, warmup: int, total: int) -> float:
    if step <= warmup:
        return base * step / max(1, warmup)
    pr = (step - warmup) / max(1, total - warmup)
    return final + 0.5 * (base - final) * (1.0 + math.cos(math.pi * min(1.0, pr)))


@torch.no_grad()
def ema_update(ema: nn.Module, model: nn.Module, decay: float):
    e = [p for p in ema.parameters()]
    m = [p.detach() for p in model.parameters()]
    torch._foreach_mul_(e, decay)
    torch._foreach_add_(e, m, alpha=1.0 - decay)


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-root", default="v3/audio")
    ap.add_argument("--rmvpe-path", default="/tmp/neon.EdAPk26R/mvc05_rvc/Resources/predictors/rmvpe.pt")
    ap.add_argument("--applio-root", default="/tmp/neon.EdAPk26R/mvc05_rvc/Applio")
    ap.add_argument("--lookahead-ms", type=int, nargs="+", default=[0, 20, 40])
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--batch-per-gpu", type=int, default=32)
    ap.add_argument("--crop-sec", type=float, default=2.56)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--min-lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-speakers", type=int, default=64)
    ap.add_argument("--val-low-speakers", type=int, default=24)
    ap.add_argument("--val-crops", type=int, default=128)
    ap.add_argument("--p-low", type=float, default=0.5, help="fraction of crops drawn from low-register (<165 Hz) speakers")
    ap.add_argument("--p-noisy-teacher", type=float, default=0.5)
    ap.add_argument("--speaker-f0-json", default="")
    ap.add_argument("--eval-inputs-dir", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out-dir", required=True)
    return ap.parse_args(argv)


def main():
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    distributed = "LOCAL_RANK" in os.environ
    if distributed:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        local_rank, rank, world = 0, 0, 1
    device = torch.device("cuda", local_rank)

    def barrier():
        if distributed:
            dist.barrier()

    def log(rec):
        if rank == 0:
            print(json.dumps(rec), flush=True)

    out = Path(args.out_dir)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    barrier()
    torch.manual_seed(args.seed + rank)

    from neon_vc.mvc_rmvpe import BatchedRMVPE
    from torchaudio.transforms import Resample
    teacher = BatchedRMVPE(model_path=args.rmvpe_path, applio_root=args.applio_root, device=device).eval()
    down = Resample(SR_IN, SR).to(device)
    crop24 = int(round(args.crop_sec * SR_IN))
    crop16 = int(round(args.crop_sec * SR)) // HOP * HOP

    # ------------------------------------------------------------------ speakers, F0 table, split
    by_spk = load_manifest(Path(args.audio_root))
    f0_path = Path(args.speaker_f0_json) if args.speaker_f0_json else out / "speaker_f0.json"
    if not f0_path.exists():
        part = estimate_speaker_f0(args.audio_root, by_spk, teacher, down, device, rank, world, crop24)
        parts = [None] * world
        if distributed:
            dist.all_gather_object(parts, part)
        else:
            parts = [part]
        if rank == 0:
            merged = {}
            for p in parts:
                merged.update(p)
            f0_path.write_text(json.dumps(merged))
        barrier()
    f0_tab = {k: float(v) for k, v in json.loads(f0_path.read_text()).items()}
    names = sorted(by_spk)
    rng = np.random.default_rng(args.seed)
    low_all = [s for s in names if s in f0_tab and f0_tab[s] < LOW_F0_HZ]
    high_all = [s for s in names if s in f0_tab and f0_tab[s] >= LOW_F0_HZ]
    n_low_val = min(args.val_low_speakers, len(low_all) // 4)
    n_high_val = min(args.val_speakers - n_low_val, len(high_all) // 4)
    val_low = list(rng.choice(low_all, n_low_val, replace=False)) if n_low_val else []
    val_high = list(rng.choice(high_all, n_high_val, replace=False)) if n_high_val else []
    val_set = set(val_low) | set(val_high)
    train_all = [s for s in names if s not in val_set]
    train_low = [s for s in train_all if s in f0_tab and f0_tab[s] < LOW_F0_HZ]
    assert EXCLUDED_SPK not in train_all and EXCLUDED_SPK not in val_set
    log({"status": "RMVPE_STUDENT_DATA", "speakers": len(names), "train": len(train_all), "train_low_lt165": len(train_low),
         "val_speakers": len(val_set), "val_low": len(val_low), "speaker_excluded": True, "world": world})

    # ------------------------------------------------------------------ model
    model = RMVPEStudent(width=args.width, blocks=args.blocks, lookaheads_ms=tuple(args.lookahead_ms)).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    cfg = dict(model.cfg)
    wrapped = AllHeads(model)
    net = DDP(wrapped, device_ids=[local_rank]) if distributed else wrapped
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.99), fused=True)
    start_step, best = 0, float("inf")
    latest = out / "latest.pt"
    if args.resume and latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["raw"]); ema.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start_step, best = int(ck["step"]), float(ck.get("best", best))
    log({"status": "RMVPE_STUDENT_START", "params": count_params(model), "lookahead_ms": list(args.lookahead_ms),
         "start_step": start_step, "steps": args.steps, "global_batch": args.batch_per_gpu * world})

    # ------------------------------------------------------------------ data
    src = CropSource(Path(args.audio_root), by_spk, crop24, args.seed * 131 + rank * 17 + start_step)
    pre = Prefetcher(src, train_low, train_all, args.batch_per_gpu, args.p_low)

    # ------------------------------------------------------------------ validation material (rank 0)
    val_sets = {}
    eval_clips = []
    if rank == 0:
        vsrc = CropSource(Path(args.audio_root), by_spk, crop24, 999)
        def mk(pool, n):
            return down(torch.from_numpy(vsrc.batch([], pool, n, 0.0)).to(device))
        w_clean = mk(sorted(val_set), args.val_crops)
        w_low = mk(sorted(val_low), args.val_crops) if val_low else None
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(1234)
            w_noisy, _ = augment_batch(w_clean, force_aug=True)
        val_sets = {"clean": (w_clean, w_clean), "noisy_vs_clean_teacher": (w_noisy, w_clean)}
        if w_low is not None:
            val_sets["male_low_lt165"] = (w_low, w_low)
        if args.eval_inputs_dir:
            import soundfile as sf
            from torchaudio.functional import resample as resample_wav
            for p in sorted(Path(args.eval_inputs_dir).glob("*.wav")):
                x, sr = sf.read(p, dtype="float32")
                if x.ndim > 1:
                    x = x.mean(axis=1)
                eval_clips.append((p.name, resample_wav(torch.from_numpy(x)[None].to(device), sr, SR)[0]))
        log({"status": "RMVPE_STUDENT_VAL_READY", "sets": {k: int(v[0].size(0)) for k, v in val_sets.items()},
             "eval_inputs": len(eval_clips)})

    @torch.no_grad()
    def validate(step):
        res = {}
        for name, (w_in, w_t) in val_sets.items():
            accs = {ms: PitchMetrics() for ms in args.lookahead_ms}
            for i in range(0, w_in.size(0), 32):
                q, v, _ = extract_rmvpe_teacher_salience(teacher, w_t[i:i + 32])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = ema.forward_all(w_in[i:i + 32])
                for ms, (sal, uvl) in o.items():
                    accs[ms].add(sal, uvl, q, v)
            res[name] = {str(ms): a.result() for ms, a in accs.items()}
        if eval_clips:
            for grp, pick in (("eval_all8", lambda n: True), ("eval_male3", lambda n: n in MALE_NAMES)):
                accs = {ms: PitchMetrics() for ms in args.lookahead_ms}
                for nm, w in eval_clips:
                    if not pick(nm):
                        continue
                    q, v, _ = extract_rmvpe_teacher_salience(teacher, w[None])
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        o = ema.forward_all(w[None])
                    for ms, (sal, uvl) in o.items():
                        accs[ms].add(sal, uvl, q, v)
                res[grp] = {str(ms): a.result() for ms, a in accs.items()}
        # model-selection score: mean % > 50 cents over heads on synthetic sets + real eval clips (lower is better)
        keys = [k for k in res if k in ("clean", "noisy_vs_clean_teacher", "male_low_lt165", "eval_all8")]
        vals = [res[k][str(ms)].get("pct_gt50", 100.0) for k in keys for ms in args.lookahead_ms]
        score = float(np.mean(vals)) if vals else float("inf")
        log({"val_step": step, "score_pct_gt50": round(score, 4), **res})
        return score

    def save(path, step, extra=None):
        torch.save({"step": step, "config": cfg, "model": ema.state_dict(), "raw": model.state_dict(),
                    "opt": opt.state_dict(), "best": best, **(extra or {})}, path)

    # ------------------------------------------------------------------ train
    t_win, n_win = time.monotonic(), 0
    torch.cuda.Event(enable_timing=True)
    last = {}
    net.train()
    for step in range(start_step + 1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.lr, args.min_lr, args.warmup, args.steps)
        w24 = pre.next(device)
        with torch.no_grad():
            x16 = down(w24)[:, :crop16]
            x_aug, cat = augment_batch(x16)
            noisy_t = (torch.rand(x16.size(0), device=device) < args.p_noisy_teacher) & (cat != 0)
            tin = torch.where(noisy_t.unsqueeze(1), x_aug, x16)
            q, v, _ = extract_rmvpe_teacher_salience(teacher, tin)
            Ts = crop16 // HOP
            q, v = q[:, :Ts], v[:, :Ts]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = net(x_aug)
        loss, parts = distill_loss(outputs, q, v)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        ema_update(ema, model, args.ema)
        n_win += 1
        if step % args.log_every == 0 or step == args.steps:
            torch.cuda.synchronize(device)
            dt = time.monotonic() - t_win
            last = {"step": step, "loss": round(float(loss), 4), "lr": round(opt.param_groups[0]["lr"], 7),
                    "ms_per_step": round(1000 * dt / n_win, 1),
                    "crops_per_sec": round(n_win * args.batch_per_gpu * world / dt, 1),
                    **{k: round(float(v_), 4) for k, v_ in parts.items()}}
            log(last)
            t_win, n_win = time.monotonic(), 0
        if step % args.val_every == 0 or step == args.steps:
            if rank == 0:
                score = validate(step)
                if score < best:
                    best = score
                    save(out / "rmvpe_student_best.pt", step, {"val_score": score})
                save(out / f"rmvpe_student_step{step}.pt", step, {"val_score": score})
                save(latest, step)
            barrier()

    pre.close()
    if rank == 0:
        log({"status": "RMVPE_STUDENT_DONE", "best_score_pct_gt50": round(best, 4), "out_dir": str(out)})
    barrier()
    if distributed:
        dist.destroy_process_group()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)  # daemon prefetch thread / NCCL teardown must never hang the launcher



if __name__ == "__main__":
    main()
