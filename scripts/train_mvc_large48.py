"""MVC v4 Large (48 kHz) — Multi-GPU DDP Trainer (Student-Matched + Anti-Aliased + Multi-Band STFT).

Trains MVCBaseNet48k (~35M) on native 48 kHz / 44.1->48 kHz audio (v4_audio48/manifest.jsonl,
speaker 100% excluded) using our frozen 16 kHz causal frontends (ContentStudent-v3 + RMVPEStudent)
so the 48 kHz Large vocoder shares the exact same frontends as MVC-Small (24 kHz).

GPU fast path (``--fast``, default on; every item has its own ``--no-*`` ablation switch):

* ``--fused-aa`` / ``--compile-snake``  : ``neon_vc.mvc_large48_fast.apply_large48_optimizations`` (generator only)
* ``--fast-critics``                     : ``FastBalancedCritics48k`` (checkpoint keys stay those of ``BalancedCritics48k``)
* ``--prefetch-stream``                  : double-buffered CUDA ``feat_stream`` prefetch of the NEXT batch's
                                           H2D + 48->16 kHz + RMVPE-student + ContentStudent / HuBERT features
* ``--gan-graph``                        : one CUDA graph for the mature steady GAN step (``gan_scale == 1.0``)
* ``--foreach-ema``                      : ``torch._foreach_lerp_`` EMA (rank 0 only)
* zero per-step CPU<->GPU syncs          : metrics live in a CUDA accumulator, copied to host every ``--log-every``

Gradient ordering contract (needed by the CUDA graph, enforced in ``Trainer.train_step``)::

    opt_g.zero_grad(set_to_none=False)          # 1. static grad storage, zeroed in place
    edge pass (step % 3 == 0, DDP no_sync)      # 2. eager; accumulates edge grads into the same buffers
    main GAN step (eager OR CUDA-graph replay)  # 3. backward ACCUMULATES on top of the edge grads; the
                                                #    captured graph never zeroes / clears G grads

MVC v4.1 (100 Hz comb removal + full-band 48 kHz harmonics)::

    --init-from-v40 <v4.0 ckpt> --nh 32 --h-decay 0.35 --uv-linear --noise-v 0.0004 --noise-uv 0.006 \
    --comb-weight <w> --lin-stft-weight <w> --steps <N>

``--init-from-v40`` loads the v4.0 EMA into ``gen`` and ``ema_gen`` via ``load_v40_to_v41`` (new harmonic merge
columns = 0.02) plus the v4.0 critics, with fresh optimisers, step counter 1..``--steps``, a 300-step LR warmup and
(unless given explicitly) ``--gan-start-step 0 --gan-ramp-steps 300``. ``comb`` / ``lin_stft`` are logged every
``--aux-log-every`` (500) steps, ``uv_nosrc_comb100_db`` (``measure_comb100_db(ema_gen)``) at step 1, every
``--comb-db-every`` (2000) steps and at the final step.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import inspect
import json
import math
import os
import random
import shutil
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torchaudio.transforms import Resample
from transformers import HubertModel

_CODE_ROOT = Path(__file__).resolve().parent.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from neon_vc.mvc_content_student import ContentStudent  # noqa: E402
from neon_vc.mvc_large48 import (  # noqa: E402
    BalancedCritics48k,
    HOP_48K,
    MVCBaseNet48k,
    MVCLarge48Config,
    HighResLinearSTFTLoss48k,
    MultiResMel48k,
    SR_48K,
    conv_transpose_phase_balance_loss,
    load_v40_to_v41,
    measure_comb100_db,
)
from neon_vc.mvc_rmvpe_student import RMVPEStudent  # noqa: E402

EXCLUDED_SPK = ""

#: Metric order of the on-GPU accumulator (see ``Trainer.acc``).
METRIC_NAMES = ("mel", "adv", "fm", "d", "edge")
#: v4.1 auxiliary losses (separate accumulator, popped every ``--aux-log-every`` steps).
AUX_METRIC_NAMES = ("comb", "lin_stft")


def _log(msg: str) -> None:
    print(f"[mvc_large48] {msg}", flush=True)


# ===================================================================================== data
class Audio48kDataset(Dataset):
    """Fast memmap dataset over v4_audio48/manifest.jsonl with real-speech upsampling balance."""

    def __init__(
        self,
        data_dir: Path,
        seg_frames: int = 80,  # 800 ms = 38,400 samples @ 48 kHz
        real_prob: float = 0.25,
        virtual_len: int = 200_000,
    ):
        self.data_dir = Path(data_dir)
        self.seg_frames = seg_frames
        self.seg_samples = seg_frames * HOP_48K
        self.real_prob = real_prob
        self.virtual_len = virtual_len

        manifest = self.data_dir / "manifest.jsonl"
        if not manifest.exists():
            manifest = self.data_dir / "manifest_game48.jsonl"
        rows = [json.loads(l) for l in manifest.read_text().splitlines() if l.strip()]

        self.game_rows: List[Tuple[str, int, int, int]] = []
        self.real_rows: List[Tuple[str, int, int, int]] = []
        spk_set = sorted({r[3] for r in rows if r[3] != EXCLUDED_SPK})
        self.spk_to_id: Dict[str, int] = {s: i for i, s in enumerate(spk_set)}
        min_len = self.seg_samples + HOP_48K
        for stem, start, size, spk, *_ in rows:
            if spk == EXCLUDED_SPK or int(size) < min_len:
                continue
            item = (stem, int(start), int(size), self.spk_to_id[spk])
            if stem.startswith("real_"):
                self.real_rows.append(item)
            else:
                self.game_rows.append(item)
        if not self.game_rows and not self.real_rows:
            raise RuntimeError(f"No valid >= {min_len} sample clips in {manifest}")
        self._mmaps: Dict[str, np.memmap] = {}

    def _mm(self, stem: str) -> np.memmap:
        mm = self._mmaps.get(stem)
        if mm is None:
            mm = np.memmap(self.data_dir / f"{stem}.pcm", dtype="<i2", mode="r")
            self._mmaps[stem] = mm
        return mm

    def __len__(self) -> int:
        return self.virtual_len

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        use_real = bool(self.real_rows) and (not self.game_rows or random.random() < self.real_prob)
        pool = self.real_rows if use_real else self.game_rows
        stem, start, size, spk_id = pool[random.randrange(len(pool))]
        off = random.randint(0, size - self.seg_samples)
        mm = self._mm(stem)
        wav = mm[start + off : start + off + self.seg_samples].astype(np.float32) / 32768.0
        # Gentle random gain augmentation (0.5..1.0 peak norm) without distorting spectral balance
        peak = float(np.max(np.abs(wav)))
        if peak > 1e-4:
            target_peak = random.uniform(0.55, 0.96)
            wav = wav * (target_peak / peak)
        return torch.from_numpy(wav), spk_id


def random_vtlp_16k(w16: torch.Tensor, prob: float = 0.40) -> torch.Tensor:
    """Fast GPU formant/speed perturbation on 16 kHz input for speaker-invariant student features.

    Kept OUTSIDE every ``torch.compile`` region: the warp length is data-dependent (random per call) but the
    output is resampled back to the original length, so the compiled ContentStudent only ever sees [B, N].
    """
    if prob <= 0.0 or random.random() > prob:
        return w16
    alpha = random.uniform(0.88, 1.14)
    n = w16.size(-1)
    n_warp = max(320, int(round(n / alpha)))
    warped = F.interpolate(w16.unsqueeze(1), size=n_warp, mode="linear", align_corners=False)
    return F.interpolate(warped, size=n, mode="linear", align_corners=False).squeeze(1)


@torch.no_grad()
def extract_100hz_hubert(hubert: nn.Module, w16: torch.Tensor, target_t: int) -> torch.Tensor:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = hubert(w16).last_hidden_state.float()  # [B, T50, 768]
    out = F.interpolate(out.transpose(1, 2), size=target_t, mode="linear", align_corners=False).transpose(1, 2)
    return out


# ===================================================================================== CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="MVC v4 Large (48 kHz) DDP Trainer")
    ap.add_argument("--data-dir", type=Path, default=Path("/tmp/neon.EdAPk26R/v4_audio48"))
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/neon.EdAPk26R/mvc_large48_base"))
    ap.add_argument("--resume", default="")
    ap.add_argument("--total-steps", "--steps", dest="total_steps", type=int, default=60000)
    ap.add_argument("--batch-per-gpu", type=int, default=16)
    ap.add_argument("--seg-frames", type=int, default=80)
    ap.add_argument("--h", type=int, default=640)
    ap.add_argument("--ctx-blocks", type=int, default=6)
    ap.add_argument("--lr-g", type=float, default=2.0e-4)
    ap.add_argument("--min-lr-g", type=float, default=2.0e-5)
    ap.add_argument("--lr-d", type=float, default=1.5e-4)
    ap.add_argument("--min-lr-d", type=float, default=1.5e-5)
    ap.add_argument("--mel-w", type=float, default=45.0)
    ap.add_argument("--gan-w", type=float, default=2.5)
    ap.add_argument("--fm-w", type=float, default=5.0)
    ap.add_argument("--gan-start-step", type=int, default=None, help="default 1000 (0 with --init-from-v40)")
    ap.add_argument("--gan-ramp-steps", type=int, default=None, help="default 2000 (300 with --init-from-v40)")
    ap.add_argument("--lr-warmup", type=int, default=None, help="cosine LR warmup (default 500; 300 with --init-from-v40)")
    ap.add_argument("--edge-prob", type=float, default=0.30)
    ap.add_argument("--edge-w", type=float, default=15.0)
    ap.add_argument("--edge-right-frames", type=int, default=4)
    ap.add_argument("--student-mix-prob", type=float, default=0.80)
    ap.add_argument("--vtlp-prob", type=float, default=0.40)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--real-prob", type=float, default=0.25)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--content-student-ckpt", default="/tmp/neon.EdAPk26R/stage3_content_v3/content_student_best.pt")
    ap.add_argument("--rmvpe-student-ckpt", default="/tmp/neon.EdAPk26R/stage2_pitch/rmvpe_student_best.pt")
    ap.add_argument("--hubert-dir", default="/tmp/neon.EdAPk26R/mvc05_rvc/Resources/embedders/contentvec")

    v = ap.add_argument_group("MVC v4.1 (100 Hz comb removal + full-band harmonics)")
    v.add_argument("--init-from-v40", type=Path, default=None,
                   help="v4.0 checkpoint: EMA -> gen & ema_gen (load_v40_to_v41) + critics; fresh step counter")
    v.add_argument("--nh", type=int, default=10, help="excitation harmonics (v4.0: 10, v4.1: 32)")
    v.add_argument("--h-decay", type=float, default=1.15, help="harmonic amplitude 1/h^decay (v4.1: 0.35)")
    v.add_argument("--uv-linear", action="store_true", help="linear (not nearest) uv up-sampling (v4.1)")
    v.add_argument("--noise-v", type=float, default=0.0015, help="voiced excitation noise std (v4.1: 0.0004)")
    v.add_argument("--noise-uv", type=float, default=0.012, help="unvoiced excitation noise std (v4.1: 0.006)")
    v.add_argument("--comb-weight", type=float, default=0.0, help="conv_transpose_phase_balance_loss weight")
    v.add_argument("--lin-stft-weight", type=float, default=0.0, help="HighResLinearSTFTLoss48k weight")
    v.add_argument("--aux-log-every", type=int, default=500, help="log comb / lin_stft losses every N steps")
    v.add_argument("--comb-db-every", type=int, default=2000, help="log uv_nosrc_comb100_db every N steps")

    g = ap.add_argument_group("GPU fast path (each switch is independent for A/B ablation)")
    BOA = argparse.BooleanOptionalAction
    g.add_argument("--fast", action=BOA, default=True,
                   help="master switch; --no-fast forces every fast-path item below OFF (baseline eager trainer)")
    g.add_argument("--fused-aa", action=BOA, default=True, help="fused anti-aliased Snake (generator, train mode)")
    g.add_argument("--compile-snake", action=BOA, default=True, help="torch.compile Snake1d element-wise kernels")
    g.add_argument("--compile-resblocks", action=BOA, default=False, help="also compile ResBlocks (experimental)")
    g.add_argument("--fast-critics", action=BOA, default=True, help="FastBalancedCritics48k")
    g.add_argument("--prefetch-stream", action=BOA, default=True,
                   help="double-buffered CUDA feature prefetch on a separate stream")
    g.add_argument("--compile-frontend", action=BOA, default=False,
                   help="torch.compile(dynamic=False, fullgraph=True) ContentStudent for la=20 / la=40")
    g.add_argument("--gan-graph", action=BOA, default=True, help="CUDA graph for the mature (gan_scale == 1.0) GAN step")
    g.add_argument("--foreach-ema", action=BOA, default=True, help="torch._foreach_lerp_ EMA (rank 0)")
    g.add_argument("--graph-warmup", type=int, default=12, help="eager steps the GAN graph runs before capture")
    g.add_argument("--ddp-bucket-mb", type=int, default=50)
    g.add_argument("--nvtx", action=BOA, default=True, help="NVTX ranges: feature / edge / d_step / g_step / ema")
    g.add_argument("--sync-metrics", action="store_true",
                   help="legacy parity: block on the GPU every step (bench baseline); default is sync-free")
    g.add_argument("--check-finite", action="store_true", help="count non-finite per-step metrics on the GPU")

    b = ap.add_argument_group("benchmark / short runs")
    b.add_argument("--max-steps-override", type=int, default=0,
                   help="run at most N steps after the start step (LR schedule still follows --total-steps)")
    b.add_argument("--benchmark-warmup", type=int, default=15, help="steps skipped before --benchmark-window")
    b.add_argument("--benchmark-window", type=int, default=0,
                   help="if > 0: time this many steps (after warmup) with GPU syncs at the edges and print JSON")
    return ap


def finalize_args(args: argparse.Namespace) -> argparse.Namespace:
    """``--no-fast`` is the master off switch; resolves the v4.0 / ``--init-from-v40`` schedule defaults."""
    init = getattr(args, "init_from_v40", None) is not None
    if getattr(args, "gan_start_step", None) is None:
        args.gan_start_step = 0 if init else 1000
    if getattr(args, "gan_ramp_steps", None) is None:
        args.gan_ramp_steps = 300 if init else 2000
    if getattr(args, "lr_warmup", None) is None:
        args.lr_warmup = 300 if init else 500
    if not args.fast:
        for k in ("fused_aa", "compile_snake", "compile_resblocks", "fast_critics", "prefetch_stream",
                  "compile_frontend", "gan_graph", "foreach_ema"):
            setattr(args, k, False)
    return args


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return finalize_args(build_parser().parse_args(argv))


def cosine_lr(step: int, total: int, hi: float, lo: float, warmup: int = 500) -> float:
    if step < warmup:
        return hi * float(step + 1) / float(max(1, warmup))
    prog = min(1.0, (step - warmup) / float(max(1, total - warmup)))
    return lo + 0.5 * (hi - lo) * (1.0 + math.cos(math.pi * prog))


# ===================================================================================== helpers
def _raise_dynamo_limits(limit: int = 512) -> None:
    """Edge passes feed ~T/4 distinct generator lengths -> many ``dynamic=False`` specialisations."""
    try:
        import torch._dynamo as dynamo

        for name in ("cache_size_limit", "recompile_limit"):
            if hasattr(dynamo.config, name):
                setattr(dynamo.config, name, max(int(getattr(dynamo.config, name)), limit))
        for name in ("accumulated_cache_size_limit", "accumulated_recompile_limit"):
            if hasattr(dynamo.config, name):
                setattr(dynamo.config, name, max(int(getattr(dynamo.config, name)), 4 * limit))
    except Exception:  # pragma: no cover
        pass


def _cpu_tree(x):
    """Detached CPU copy of a (nested) checkpoint object."""
    if torch.is_tensor(x):
        return x.detach().cpu()
    if isinstance(x, dict):
        return {k: _cpu_tree(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_cpu_tree(v) for v in x)
    return x


def _portable_opt_state(opt: torch.optim.Optimizer) -> dict:
    """``state_dict`` with tensor LRs as floats and ``capturable=False`` (checkpoint parity with the old trainer)."""
    sd = opt.state_dict()
    for g in sd["param_groups"]:
        if torch.is_tensor(g.get("lr")):
            g["lr"] = float(g["lr"].item())
        if "capturable" in g:
            g["capturable"] = False
    return sd


def _probe_ema_arg_mode(cls) -> Optional[str]:
    """Return ``'lerp'`` if ``cls(ema, src).update(w)`` does ``ema.lerp_(src, w)`` and ``'decay'`` if it keeps ``w``.

    (``mvc_base_fast.ForeachEMA.update`` takes the *lerp weight*; this guards against the Large48 copy differing.)
    """
    try:
        e, s = nn.Linear(1, 1, bias=False), nn.Linear(1, 1, bias=False)
        e.weight.data.fill_(0.0)
        s.weight.data.fill_(1.0)
        cls(e, s).update(0.25)
        v = float(e.weight.item())
        if abs(v - 0.25) < 1e-4:
            return "lerp"
        if abs(v - 0.75) < 1e-4:
            return "decay"
    except Exception:
        pass
    return None


class PhaseTimer:
    """CUDA-event phase / step timers (bench only; the trainer is sync-free when ``timer is None``)."""

    def __init__(self) -> None:
        self.spans: Dict[str, list] = defaultdict(list)
        self.marks: list = []

    def reset(self) -> None:
        self.spans.clear()
        self.marks.clear()

    def mark(self) -> None:
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        self.marks.append(ev)

    @contextlib.contextmanager
    def span(self, name: str):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        try:
            yield
        finally:
            b.record()
            self.spans[name].append((a, b))

    def step_times_ms(self) -> List[float]:
        return [a.elapsed_time(b) for a, b in zip(self.marks[:-1], self.marks[1:])]

    def phase_ms(self) -> Dict[str, Tuple[float, int]]:
        return {k: (sum(a.elapsed_time(b) for a, b in v), len(v)) for k, v in self.spans.items()}


class _Slot:
    """One pre-allocated per-rank GPU batch buffer (double-buffered)."""

    __slots__ = ("wav", "spk", "ph", "hz", "uv", "ready", "done", "refs", "step")

    def __init__(self, B: int, T: int, in_dim: int, device: torch.device):
        self.wav = torch.zeros(B, T * HOP_48K, device=device)
        self.spk = torch.zeros(B, dtype=torch.long, device=device)
        self.ph = torch.zeros(B, T, in_dim, device=device)
        self.hz = torch.zeros(B, T, device=device)
        self.uv = torch.zeros(B, T, device=device)
        self.ready: Optional[torch.cuda.Event] = None
        self.done: Optional[torch.cuda.Event] = None
        self.refs = None
        self.step = -1

    def tensors(self):
        return self.ph, self.hz, self.uv, self.spk, self.wav


class CheckpointWriter:
    """Atomic, off-thread checkpoint writer.

    * state is copied to host memory synchronously (cheap), serialization/IO runs on a background thread
    * every file is written to ``*.tmp`` then ``os.replace``d (readers never see a half-written file)
    * ``latest.pt`` is an atomically swapped symlink to the step file (no second 1+ GB write)
    """

    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)
        self.thread: Optional[threading.Thread] = None

    def wait(self) -> None:
        if self.thread is not None:
            self.thread.join()
            self.thread = None

    def _atomic_save(self, obj, path: Path) -> None:
        tmp = path.with_name(path.name + ".tmp")
        torch.save(obj, tmp)
        os.replace(tmp, path)

    def _point_latest(self, target: Path) -> None:
        latest = self.out_dir / "latest.pt"
        tmp = self.out_dir / ".latest.pt.tmp"
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()
        try:
            os.symlink(target.name, tmp)
            os.replace(tmp, latest)
            return
        except OSError:
            with contextlib.suppress(FileNotFoundError):
                tmp.unlink()
        try:  # no symlinks on this filesystem -> hard link, else (last resort) copy
            os.link(target, tmp)
            os.replace(tmp, latest)
        except OSError:
            shutil.copyfile(target, tmp)
            os.replace(tmp, latest)

    def save(self, step: int, ckpt_cpu: dict, infer_cpu: dict, blocking: bool = False) -> None:
        self.wait()
        p_step = self.out_dir / f"mvc_large48_step{step}.pt"
        p_inf = self.out_dir / f"mvc_large48_step{step}_infer_fp16.pt"

        def work():
            self._atomic_save(ckpt_cpu, p_step)
            self._point_latest(p_step)
            self._atomic_save(infer_cpu, p_inf)
            _log(f"saved {p_step.name} (+latest.pt, {p_inf.name})")

        if blocking:
            work()
        else:
            self.thread = threading.Thread(target=work, name=f"ckpt-{step}", daemon=False)
            self.thread.start()


# ===================================================================================== Trainer
class Trainer:
    """Everything one rank needs to run ``train_step(step)``; ``scripts/bench_mvc_large48.py`` reuses it."""

    def __init__(
        self,
        args: argparse.Namespace,
        *,
        device: torch.device,
        local_rank: int,
        rank: int,
        world: int,
        distributed: bool,
        num_speakers: int,
        ids: Optional[dict],
        loader,
        start_step: int = 0,
        resume_ck: Optional[dict] = None,
        timer: Optional[PhaseTimer] = None,
        init_ck: Optional[dict] = None,
    ):
        self.args, self.device, self.local_rank = args, device, local_rank
        self.rank, self.world, self.distributed = rank, world, distributed
        self.ids = ids or {}
        self.loader = loader
        self.timer = timer
        self.T = int(args.seg_frames)
        self.B = int(args.batch_per_gpu)
        self.last_step = 0
        self.stats = defaultdict(int)  # step composition counters (teacher / edge / graph / ...)
        self.fast_info: Dict[str, object] = {}

        # ---- side streams: CUDA-graph capture is illegal on the legacy default stream, and PyTorch 2.7 DDP must be
        # constructed on the same non-default stream the graph is captured / replayed on.
        self.stream = torch.cuda.Stream(device=device) if args.fast else None
        if self.stream is not None:
            self.stream.wait_stream(torch.cuda.current_stream(device))
        self.feat_stream = torch.cuda.Stream(device=device) if args.prefetch_stream else None

        if args.compile_snake or args.compile_frontend:
            _raise_dynamo_limits(512)

        with self._on_stream():
            self._build_frontends()
            self._build_models(num_speakers, resume_ck, init_ck)
            self._build_optimizers(resume_ck)
            self._wrap_ddp()
            self._build_step_fns()
            self._build_slots()

        # on-GPU metrics (no per-step host sync)
        self._zero = torch.zeros((), device=device)
        self.acc = torch.zeros(len(METRIC_NAMES), device=device)
        self.acc_n = 0
        self.aux_acc = torch.zeros(len(AUX_METRIC_NAMES), device=device)
        self.aux_n = 0
        self.bad = torch.zeros((), dtype=torch.long, device=device)
        self.writer = CheckpointWriter(args.out_dir) if rank == 0 else None
        self._it = None

    # ------------------------------------------------------------------ construction
    def _on_stream(self):
        return torch.cuda.stream(self.stream) if self.stream is not None else contextlib.nullcontext()

    def _build_frontends(self) -> None:
        a, dev = self.args, self.device
        # Frozen 16 kHz frontends (exact shared frontends with MVC-Small)
        self.down48to16 = Resample(SR_48K, 16000).to(dev)
        self.content_student = ContentStudent.from_checkpoint(a.content_student_ckpt, device=dev).eval().requires_grad_(False)
        self.pitch_student = RMVPEStudent.from_checkpoint(a.rmvpe_student_ckpt, device=dev).eval().requires_grad_(False)
        self.hubert = HubertModel.from_pretrained(a.hubert_dir, local_files_only=True).to(dev).eval().requires_grad_(False)

        # Separate static-shape compiled ContentStudent for each lookahead (la is a Python constant per wrapper).
        self._cs_eager: Dict[int, object] = {}
        for la in (20, 40):
            self._cs_eager[la] = self._make_content_fn(la)
        self._cs_fns = dict(self._cs_eager)
        self._cs_compiled = False
        if a.compile_frontend and hasattr(torch, "compile"):
            try:
                self._cs_fns = {la: torch.compile(fn, dynamic=False, fullgraph=True) for la, fn in self._cs_eager.items()}
                self._cs_compiled = True
            except Exception as e:  # pragma: no cover
                _log(f"WARNING: torch.compile(ContentStudent) unavailable ({e!r}); using eager")

    def _make_content_fn(self, la: int):
        cs = self.content_student

        def fn(w16: torch.Tensor) -> torch.Tensor:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return cs(w16, lookahead_ms=la).float()

        return fn

    def _build_models(self, num_speakers: int, resume_ck: Optional[dict], init_ck: Optional[dict] = None) -> None:
        a, dev = self.args, self.device
        h, ctx_blocks = a.h, a.ctx_blocks
        if resume_ck is None and init_ck is not None and "config" in init_ck:
            c40 = init_ck["config"]  # architecture must match the v4.0 weights
            h, ctx_blocks = int(c40.get("h", h)), int(c40.get("ctx_blocks", ctx_blocks))
            if (h, ctx_blocks) != (a.h, a.ctx_blocks) and self.rank == 0:
                _log(f"--init-from-v40: using checkpoint h={h} ctx_blocks={ctx_blocks}")
        self.cfg = MVCLarge48Config(
            num_speakers=num_speakers, h=h, ctx_blocks=ctx_blocks, nh=a.nh, h_decay=a.h_decay,
            uv_linear=bool(a.uv_linear), noise_v=a.noise_v, noise_uv=a.noise_uv,
        )
        if resume_ck is not None and "config" in resume_ck:
            # resumed runs keep their own excitation / architecture (old v4.0 configs fill v4.0 defaults)
            self.cfg = MVCLarge48Config.from_dict({**resume_ck["config"], "num_speakers": num_speakers})
        self.gen = MVCBaseNet48k(self.cfg).to(dev)
        self.critics = BalancedCritics48k().to(dev)  # raw module: checkpoint keys + frozen G-step critic
        self.mel_loss_fn = MultiResMel48k(sr=SR_48K, f_max=24000.0).to(dev)
        self.lin_stft_fn = HighResLinearSTFTLoss48k(sr=SR_48K).to(dev) if a.lin_stft_weight > 0.0 else None

        if resume_ck is not None:
            self.gen.load_state_dict(resume_ck["gen"])
            if "critics" in resume_ck:
                self.critics.load_state_dict(resume_ck["critics"])
        elif init_ck is not None:
            ema40 = init_ck.get("ema", init_ck.get("gen"))
            load_v40_to_v41(self.gen, ema40)
            if "critics" in init_ck:
                self.critics.load_state_dict(init_ck["critics"])
            if self.rank == 0:
                _log(f"init-from-v40: EMA -> gen/ema_gen (nh {ema40['sine.merge.weight'].shape[1]} -> {self.cfg.nh}), "
                     f"critics={'critics' in init_ck}, v4.0 step={init_ck.get('step')}")

        # EMA lives on rank 0 only (nobody else reads it). Copy BEFORE the fast patches: EMA / eval stay eager.
        self.ema_gen = None
        if self.rank == 0:
            self.ema_gen = copy.deepcopy(self.gen).eval().requires_grad_(False)
            if resume_ck is not None:
                self.ema_gen.load_state_dict(resume_ck.get("ema", resume_ck["gen"]))

        # ---- generator optimisations (fused anti-aliased Snake, compiled Snake)
        self.fast_info["gen_opt"] = None
        if a.fused_aa or a.compile_snake or a.compile_resblocks:
            try:
                from neon_vc.mvc_large48_fast import apply_large48_optimizations

                self.fast_info["gen_opt"] = apply_large48_optimizations(
                    self.gen, fused_aa=a.fused_aa, compile_snake=a.compile_snake,
                    compile_resblocks=a.compile_resblocks,
                )
            except Exception as e:
                _log(f"WARNING: apply_large48_optimizations unavailable ({e!r}); generator stays eager")

        # ---- critics wrapper (keeps optimiser / DDP / state_dict on the same underlying parameters)
        self.critics_mod: nn.Module = self.critics
        self.fast_info["fast_critics"] = False
        if a.fast_critics:
            try:
                from neon_vc.mvc_large48_fast import FastBalancedCritics48k

                wrapped = FastBalancedCritics48k(self.critics)
                same = all(p is q for p, q in zip(wrapped.parameters(), self.critics.parameters())) and \
                    sum(1 for _ in wrapped.parameters()) == sum(1 for _ in self.critics.parameters())
                if same:
                    self.critics_mod = wrapped.to(dev)
                    self.fast_info["fast_critics"] = True
                else:
                    _log("WARNING: FastBalancedCritics48k does not share parameters with BalancedCritics48k; ignoring")
            except Exception as e:
                _log(f"WARNING: FastBalancedCritics48k unavailable ({e!r}); using BalancedCritics48k")

        self.g_params = [p for p in self.gen.parameters()]
        self.d_params = [p for p in self.critics_mod.parameters()]

        # ---- EMA updater
        self.ema_upd = None
        self._ema_arg_is_lerp_weight = True
        if self.ema_gen is not None and a.foreach_ema:
            cls = None
            try:
                from neon_vc.mvc_large48_fast import ForeachEMA as cls  # type: ignore
            except Exception:
                try:
                    from neon_vc.mvc_base_fast import ForeachEMA as cls  # type: ignore
                except Exception:
                    cls = None
            if cls is not None:
                try:
                    self.ema_upd = cls(self.ema_gen, self.gen)
                    mode = _probe_ema_arg_mode(cls)
                    self._ema_arg_is_lerp_weight = mode != "decay"
                except Exception as e:
                    _log(f"WARNING: ForeachEMA unavailable ({e!r}); using per-parameter lerp")
                    self.ema_upd = None
        self.fast_info["foreach_ema"] = self.ema_upd is not None

    def _build_optimizers(self, resume_ck: Optional[dict]) -> None:
        a, dev = self.args, self.device
        # Persistent 0-D CUDA LR tensors, updated in place with fill_() so (graph) replays see the cosine decay.
        lr_g = torch.full((), float(a.lr_g), device=dev, dtype=torch.float32)
        lr_d = torch.full((), float(a.lr_d), device=dev, dtype=torch.float32)
        kw = dict(betas=(0.8, 0.99), weight_decay=1e-4, fused=True, capturable=True)
        self.opt_g = torch.optim.AdamW(self.g_params, lr=lr_g, **kw)
        self.opt_d = torch.optim.AdamW(self.d_params, lr=lr_d, **kw)
        if resume_ck is not None:
            if "opt_g" in resume_ck:
                self.opt_g.load_state_dict(resume_ck["opt_g"])
            if "opt_d" in resume_ck:
                self.opt_d.load_state_dict(resume_ck["opt_d"])
            # load_state_dict restores the checkpoint's float lr / capturable=False -> rebind
            for opt, buf in ((self.opt_g, lr_g), (self.opt_d, lr_d)):
                for g in opt.param_groups:
                    g.update(capturable=True, lr=buf)

    def _wrap_ddp(self) -> None:
        a = self.args
        self.graph_wanted = bool(a.gan_graph)
        if self.distributed:
            kw = dict(device_ids=[self.local_rank], find_unused_parameters=False,
                      gradient_as_bucket_view=True, bucket_cap_mb=a.ddp_bucket_mb)
            if self.graph_wanted:
                # buffer broadcasts / DDP runtime-stat event syncs must stay out of the captured step
                kw["broadcast_buffers"] = False
            self.gen_ddp = DDP(self.gen, **kw)
            self.critics_ddp = DDP(self.critics_mod, **kw)
            if self.graph_wanted:
                for m in (self.gen_ddp, self.critics_ddp):
                    set_rate = getattr(m, "_set_ddp_runtime_logging_sample_rate", None)
                    if set_rate is not None:
                        set_rate(2 ** 31 - 1)
        else:
            self.gen_ddp, self.critics_ddp = self.gen, self.critics_mod

    def _build_step_fns(self) -> None:
        a = self.args
        # static gradient storage is required for CUDA-graph replay; the legacy path drops grads
        self._grad_none = not self.graph_wanted
        self.graph = None
        self.fast_info["gan_graph"] = False
        if a.gan_graph:
            self.graph = self._build_graph_adapter()
            self.fast_info["gan_graph"] = self.graph is not None
        # lr tensors may have been re-bound by the graph wrapper: always fill whatever the groups hold
        self._set_lr(self.opt_g, a.lr_g)
        self._set_lr(self.opt_d, a.lr_d)

    def _build_graph_adapter(self):
        """Thin adapter around ``neon_vc.mvc_large48_fast.MVCGANStepGraph48k`` (see report for assumed signature)."""
        a = self.args
        try:
            from neon_vc.mvc_large48_fast import MVCGANStepGraph48k
        except Exception as e:
            _log(f"WARNING: MVCGANStepGraph48k unavailable ({e!r}); falling back to eager-with-fused-kernels")
            return None
        try:
            want = dict(warmup=a.graph_warmup, gan_w=1.0, ema_decay=None)
            if a.comb_weight > 0.0 or self.lin_stft_fn is not None:
                want.update(comb_weight=a.comb_weight, lin_stft_loss_fn=self.lin_stft_fn,
                            lin_stft_weight=a.lin_stft_weight)
            params = inspect.signature(MVCGANStepGraph48k.__init__).parameters
            has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
            kw = {k: v for k, v in want.items() if has_var_kw or k in params}
            return MVCGANStepGraph48k(self._update, self.opt_g, self.opt_d, self.device, **kw)
        except Exception as e:
            _log(f"WARNING: MVCGANStepGraph48k construction failed ({e!r}); falling back to eager")
            return None

    def _build_slots(self) -> None:
        self.slots = [_Slot(self.B, self.T, self.cfg.in_dim, self.device) for _ in range(2)]
        self.prefetch = self.feat_stream is not None

    # ------------------------------------------------------------------ small utils
    @contextlib.contextmanager
    def _rng(self, name: str, timed: Optional[str] = None):
        """NVTX range (+ optional CUDA-event span when a PhaseTimer is attached)."""
        if self.args.nvtx:
            torch.cuda.nvtx.range_push(name)
        cm = self.timer.span(timed) if (self.timer is not None and timed) else contextlib.nullcontext()
        try:
            with cm:
                yield
        finally:
            if self.args.nvtx:
                torch.cuda.nvtx.range_pop()

    @staticmethod
    def _set_lr(opt: torch.optim.Optimizer, value: float) -> None:
        for g in opt.param_groups:
            lr = g["lr"]
            if torch.is_tensor(lr):
                lr.fill_(float(value))  # in place: captured kernels read this exact tensor
            else:
                g["lr"] = float(value)

    # ------------------------------------------------------------------ features
    def _content(self, la: int, w16: torch.Tensor) -> torch.Tensor:
        try:
            return self._cs_fns[la](w16)
        except Exception as e:
            if not self._cs_compiled:
                raise
            _log(f"WARNING: compiled ContentStudent failed ({e!r}); falling back to eager")
            self._cs_fns, self._cs_compiled = dict(self._cs_eager), False
            return self._cs_fns[la](w16)

    @torch.no_grad()
    def _fill(self, slot: _Slot, step: int, wav_cpu: torch.Tensor, spk_cpu: torch.Tensor) -> None:
        """H2D + 48->16 kHz + pitch student + (80% ContentStudent / 20% HuBERT teacher) into ``slot``."""
        a, T = self.args, self.T
        slot.wav.copy_(wav_cpu, non_blocking=True)
        slot.spk.copy_(spk_cpu, non_blocking=True)
        w16 = self.down48to16(slot.wav)
        _, hz, uv, _ = self.pitch_student.analyze(w16, lookahead_ms=20, use_uv_head=True)
        slot.hz.copy_(hz[:, :T].float())
        slot.uv.copy_((uv[:, :T] > 0.5).float())  # binary uv
        if (step % 5) != 0:  # 80% ContentStudent-v3 (rank-synchronized), 20% ContentVec teacher
            la = 20 if (step % 2 == 0) else 40
            w16_in = random_vtlp_16k(w16, prob=a.vtlp_prob)  # dynamic warp: OUTSIDE the compiled region
            ph = self._content(la, w16_in)
        else:
            ph = extract_100hz_hubert(self.hubert, w16, T)
        if ph.size(1) != T:
            ph = F.interpolate(ph.transpose(1, 2), size=T, mode="linear", align_corners=False).transpose(1, 2)
        slot.ph.copy_(ph)

    def _next_batch(self):
        try:
            return next(self._it)
        except StopIteration:
            self._it = iter(self.loader)
            return next(self._it)

    def begin(self, first_step: int, last_step: int) -> None:
        """Prime the pipeline: prepare ``first_step``'s batch (on ``feat_stream`` when prefetching)."""
        self.last_step = int(last_step)
        if self._it is None:
            self._it = iter(self.loader)
        if self.prefetch:
            with self._on_stream():
                self.feat_stream.wait_stream(torch.cuda.current_stream(self.device))
                self._launch(first_step)

    def _launch(self, step: int) -> None:
        """Enqueue batch ``step`` into slot ``step & 1`` on ``feat_stream`` (double buffering)."""
        slot = self.slots[step & 1]
        wav_cpu, spk_cpu = self._next_batch()
        slot.refs, slot.step = (wav_cpu, spk_cpu), step  # keep pinned host buffers alive until the copy ran
        fs = self.feat_stream
        if slot.done is not None:
            fs.wait_event(slot.done)  # compute of step-2 must have finished reading this slot
        with torch.cuda.stream(fs), self._rng("feature", "feature"):
            self._fill(slot, step, wav_cpu, spk_cpu)
            ev = torch.cuda.Event()
            ev.record(fs)
            slot.ready = ev

    def _acquire(self, step: int) -> _Slot:
        if self.prefetch:
            slot = self.slots[step & 1]
            assert slot.step == step, f"prefetch order broken: slot has step {slot.step}, expected {step}"
            torch.cuda.current_stream(self.device).wait_event(slot.ready)
            return slot
        slot = self.slots[0]
        wav_cpu, spk_cpu = self._next_batch()
        slot.refs, slot.step = (wav_cpu, spk_cpu), step
        with self._rng("feature", "feature"):
            self._fill(slot, step, wav_cpu, spk_cpu)
        return slot

    # ------------------------------------------------------------------ generator / critics step
    def _update(self, ph, hz, uv, spk, wav, gan_w: float = 1.0, ema_decay=None, *, comb_weight=None,
                lin_stft_loss_fn=None, lin_stft_weight=None):
        """D step + G step. Returns detached 0-D CUDA scalars ``(mel, adv, fm, d, comb, lin_stft)``; no host sync.

        Deliberately does NOT zero G gradients: the caller zeroed them (set_to_none=False) before the optional
        streaming-edge pass, and this step (eager or CUDA-graph replay) accumulates on top of the edge gradients.
        ``ema_decay`` is accepted for wrapper compatibility and ignored (EMA runs outside the graph).
        ``comb_weight`` / ``lin_stft_*`` default to ``--comb-weight`` / ``--lin-stft-weight`` (graph passes the same).
        """
        a = self.args
        cw = float(a.comb_weight if comb_weight is None else comb_weight)
        lfn = self.lin_stft_fn if lin_stft_loss_fn is None else lin_stft_loss_fn
        lw = float(a.lin_stft_weight if lin_stft_weight is None else lin_stft_weight)
        fake = self.gen_ddp(ph, hz, uv, spk)
        zero = self._zero
        d_l = adv_l = fm_l = zero
        comb_l = lin_l = zero
        wav_c = wav.unsqueeze(1)

        if gan_w > 0.0:
            if a.nvtx:
                torch.cuda.nvtx.range_push("d_step")
            self.critics_mod.requires_grad_(True)
            self.opt_d.zero_grad(set_to_none=self._grad_none)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                d_loss = self.critics_ddp(wav_c, fake.unsqueeze(1), mode="d")
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.d_params, 10.0)
            self.opt_d.step()
            d_l = d_loss.detach()
            if a.nvtx:
                torch.cuda.nvtx.range_pop()

        if a.nvtx:
            torch.cuda.nvtx.range_push("g_step")
        mel_l = self.mel_loss_fn(fake, wav)
        g_loss = a.mel_w * mel_l
        if cw > 0.0:  # raw module: DDP all-reduces these grads together with the forward-path grads
            comb = conv_transpose_phase_balance_loss(self.gen)
            g_loss = g_loss + cw * comb
            comb_l = comb.detach()
        if lfn is not None and lw > 0.0:
            lin = lfn(fake, wav)
            g_loss = g_loss + lw * lin
            lin_l = lin.detach()
        if gan_w > 0.0:
            # freeze critic params so backward skips critic grads & DDP hooks (raw module, not DDP wrapper)
            self.critics_mod.requires_grad_(False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                adv, fm = self.critics_mod.g_loss(wav_c, fake.unsqueeze(1))
            g_loss = g_loss + gan_w * (a.gan_w * adv + a.fm_w * fm)
            adv_l, fm_l = adv.detach(), fm.detach()
        g_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.g_params, 10.0)
        self.opt_g.step()
        if gan_w > 0.0:
            self.critics_mod.requires_grad_(True)  # leave the critics trainable (Python-only; not part of a graph)
        if a.nvtx:
            torch.cuda.nvtx.range_pop()
        return mel_l.detach(), adv_l, fm_l, d_l, comb_l, lin_l

    def _edge_pass(self, ph, hz, uv, spk, wav, k: int) -> torch.Tensor:
        """Streaming-edge pass: ``edge_right_frames`` of right context only, DDP ``no_sync`` (no extra peak VRAM)."""
        a, T = self.args, self.T
        cut = T - a.edge_right_frames - 4 - (k % 2) * 8
        right = cut + a.edge_right_frames
        ctx = self.gen_ddp.no_sync() if self.distributed else contextlib.nullcontext()
        with ctx:
            fake_edge = self.gen_ddp(ph[:, :right], hz[:, :right], uv[:, :right], spk)
            s0 = max(0, (cut - 16) * HOP_48K)
            s1 = cut * HOP_48K
            edge_l = self.mel_loss_fn(fake_edge[:, s0:s1], wav[:, s0:s1])
            (a.edge_w * edge_l).backward()
        return edge_l.detach()

    def prewarm_edge_shapes(self) -> None:
        """Run the 2 fixed edge lengths once (cuDNN autotune + Snake compile) on synthetic inputs, then clear grads."""
        T, B, dev = self.T, self.B, self.device
        with self._on_stream():
            ph = torch.randn(B, T, self.cfg.in_dim, device=dev)
            hz = torch.rand(B, T, device=dev) * 200.0 + 100.0
            uv = (torch.rand(B, T, device=dev) > 0.3).float()
            spk = torch.zeros(B, dtype=torch.long, device=dev)
            wav = torch.randn(B, T * HOP_48K, device=dev) * 0.1
            for k in range(2):
                self._edge_pass(ph, hz, uv, spk, wav, k)
            self.opt_g.zero_grad(set_to_none=self._grad_none)

    def _run_main(self, inputs, gan_scale: float, step: int):
        a = self.args
        if self.graph is not None and step > a.gan_start_step + a.gan_ramp_steps:
            try:
                out = self.graph(*inputs)  # eager warmup -> capture -> replay (gan_scale == 1.0 baked in)
                self.stats["graph"] += 1
                return out
            except Exception as e:  # capture failure: stay alive on the eager fused-kernel path
                _log(f"WARNING: GAN CUDA graph failed ({e!r}); falling back to eager for the rest of the run")
                self.graph = None
                self.fast_info["gan_graph"] = False
                with contextlib.suppress(Exception):
                    torch.cuda.synchronize(self.device)
        return self._update(*inputs, gan_scale, None)

    def _ema_update(self) -> None:
        if self.ema_gen is None:
            return
        d = float(self.args.ema_decay)
        with torch.no_grad():
            if self.ema_upd is not None:
                self.ema_upd.update((1.0 - d) if self._ema_arg_is_lerp_weight else d)
            else:
                for ep, p in zip(self.ema_gen.parameters(), self.gen.parameters()):
                    ep.lerp_(p, 1.0 - d)

    # ------------------------------------------------------------------ the step
    def train_step(self, step: int) -> None:
        a = self.args
        with self._on_stream():
            if self.timer is not None:
                self.timer.mark()

            # LR schedules (in-place on persistent CUDA scalars; no host sync)
            self._set_lr(self.opt_g, cosine_lr(step, a.total_steps, a.lr_g, a.min_lr_g, a.lr_warmup))
            self._set_lr(self.opt_d, cosine_lr(step, a.total_steps, a.lr_d, a.min_lr_d, a.lr_warmup))

            # 1. features for THIS step (already prefetched), and kick off step+1 on feat_stream
            slot = self._acquire(step)
            if self.prefetch and step < self.last_step:
                self._launch(step + 1)
            inputs = slot.tensors()
            self.stats["teacher" if step % 5 == 0 else "student"] += 1

            gan_scale = 0.0 if step < a.gan_start_step else min(1.0, (step - a.gan_start_step) / float(max(1, a.gan_ramp_steps)))

            # 2. zero G grads BEFORE the edge pass (static storage; the graph replay accumulates on top)
            self.opt_g.zero_grad(set_to_none=self._grad_none)
            edge_l = self._zero
            if step >= a.gan_start_step + a.gan_ramp_steps and (step % 3 == 0):
                with self._rng("edge", "edge"):
                    edge_l = self._edge_pass(*inputs, (step // 3) % 2)
                self.stats["edge"] += 1

            # 3. main GAN step (D then G); CUDA-graph replay once gan_scale == 1.0
            with self._rng("gen+critics", "gen+critics"):
                out = self._run_main(inputs, gan_scale, step)
                mel_l, adv_l, fm_l, d_l = out[:4]
                comb_l, lin_l = (out[4], out[5]) if len(out) >= 6 else (self._zero, self._zero)

            # 4. EMA
            with self._rng("ema", "ema"):
                self._ema_update()

            # 5. metrics stay on the GPU
            m = torch.stack([mel_l, adv_l, fm_l, d_l, edge_l]).float()
            self.acc += m
            self.acc_n += 1
            self.aux_acc += torch.stack([comb_l, lin_l]).float()
            self.aux_n += 1
            if a.check_finite:
                self.bad += (~torch.isfinite(m)).sum()
            if a.sync_metrics:  # legacy per-step host sync (baseline measurements only)
                m.cpu()

            # slot may be re-filled by feat_stream once this step's kernels have run
            ev = torch.cuda.Event()
            ev.record()
            slot.done = ev
            self.stats["steps"] += 1

    def end_mark(self) -> None:
        """Closing timestamp for ``PhaseTimer.step_times_ms`` (bench)."""
        if self.timer is not None:
            with self._on_stream():
                self.timer.mark()

    def pop_metrics(self) -> Tuple[Dict[str, float], int]:
        """Mean metrics since the last pop. The ONLY host sync of the training loop (every --log-every steps)."""
        with self._on_stream():
            n = max(1, self.acc_n)
            vals = (self.acc / n).tolist()
            self.acc.zero_()
            self.acc_n = 0
        return dict(zip(METRIC_NAMES, vals)), n

    def pop_aux_metrics(self) -> Tuple[Dict[str, float], int]:
        """Mean ``comb`` / ``lin_stft`` since the last pop (host sync; every ``--aux-log-every`` steps)."""
        with self._on_stream():
            n = max(1, self.aux_n)
            vals = (self.aux_acc / n).tolist()
            self.aux_acc.zero_()
            self.aux_n = 0
        return dict(zip(AUX_METRIC_NAMES, vals)), n

    def measure_comb_db(self) -> Optional[float]:
        """``measure_comb100_db(ema_gen)`` on the trainer stream (ordered after the EMA updates). Rank 0 only."""
        if self.ema_gen is None:
            return None
        with self._on_stream():
            return float(measure_comb100_db(self.ema_gen, self.device))

    def reset_metrics(self) -> None:
        with self._on_stream():
            self.acc.zero_()
            self.acc_n = 0
            self.aux_acc.zero_()
            self.aux_n = 0
            self.bad.zero_()

    # ------------------------------------------------------------------ checkpointing
    def snapshot(self, step: int) -> Tuple[dict, dict]:
        """Host copy of (full checkpoint, fp16 inference checkpoint). Rank 0 only."""
        with self._on_stream():
            ckpt = {
                "step": step,
                "config": self.cfg.to_dict(),
                "ids": self.ids,
                "gen": self.gen.state_dict(),
                "ema": self.ema_gen.state_dict(),
                "critics": self.critics.state_dict(),
                "opt_g": _portable_opt_state(self.opt_g),
                "opt_d": _portable_opt_state(self.opt_d),
            }
            infer = {
                "step": step,
                "config": self.cfg.to_dict(),
                "ids": self.ids,
                "ema": {k: (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu())
                        for k, v in self.ema_gen.state_dict().items()},
            }
            return _cpu_tree(ckpt), infer

    def save(self, step: int, blocking: bool = False) -> None:
        if self.rank != 0 or self.writer is None:
            return
        ckpt, infer = self.snapshot(step)
        self.writer.save(step, ckpt, infer, blocking=blocking)

    def finish(self) -> None:
        if self.writer is not None:
            self.writer.wait()


# ===================================================================================== main
def main() -> int:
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
        local_rank = 0
        rank, world = 0, 1
        torch.cuda.set_device(0)
    device = torch.device("cuda", local_rank)

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    if distributed:
        dist.barrier(device_ids=[local_rank])

    ds = Audio48kDataset(args.data_dir, seg_frames=args.seg_frames, real_prob=args.real_prob)
    loader = DataLoader(
        ds,
        batch_size=args.batch_per_gpu,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )
    if rank == 0:
        _log(
            f"speakers={len(ds.spk_to_id):,} game_clips={len(ds.game_rows):,} "
            f"real_clips={len(ds.real_rows):,} world={world} batch/gpu={args.batch_per_gpu}"
        )
        (args.out_dir / "speaker_ids.json").write_text(json.dumps(ds.spk_to_id))

    resume_ck = None
    init_ck = None
    start_step = 0
    if args.resume and Path(args.resume).exists():
        resume_ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        start_step = int(resume_ck.get("step", 0))
        if rank == 0:
            _log(f"resumed from {args.resume} @ step {start_step}")
            if args.init_from_v40 is not None:
                _log("NOTE: --resume found; --init-from-v40 ignored")
    elif args.init_from_v40 is not None:
        if not args.init_from_v40.exists():
            raise FileNotFoundError(f"--init-from-v40 {args.init_from_v40} not found")
        init_ck = torch.load(str(args.init_from_v40), map_location="cpu", weights_only=False)
        start_step = 0  # fresh counter: steps 1..--steps, cosine LR with --lr-warmup (300)
        if rank == 0:
            _log(f"init from v4.0 {args.init_from_v40} (step {init_ck.get('step')}) -> fresh run of {args.total_steps} steps")
            if init_ck.get("ids") and init_ck["ids"] != ds.spk_to_id:
                _log("WARNING: v4.0 speaker id map differs from this dataset's map")

    trainer = Trainer(
        args, device=device, local_rank=local_rank, rank=rank, world=world, distributed=distributed,
        num_speakers=len(ds.spk_to_id), ids=ds.spk_to_id, loader=loader, start_step=start_step, resume_ck=resume_ck,
        init_ck=init_ck,
    )
    del resume_ck, init_ck

    if rank == 0:
        n_params = sum(p.numel() for p in trainer.gen.parameters())
        _log(f"MVCBaseNet48k params={n_params / 1e6:.2f}M cfg={trainer.cfg.to_dict()}")
        flags = {k: getattr(args, k) for k in (
            "fast", "fused_aa", "compile_snake", "compile_resblocks", "fast_critics", "prefetch_stream",
            "compile_frontend", "gan_graph", "foreach_ema", "ddp_bucket_mb", "graph_warmup", "nvtx",
            "comb_weight", "lin_stft_weight", "gan_start_step", "gan_ramp_steps", "lr_warmup")}
        _log("fast-path flags " + json.dumps(flags))
        _log("fast-path active " + json.dumps({k: v for k, v in trainer.fast_info.items()}, default=str))

    end_step = args.total_steps
    if args.max_steps_override > 0:
        end_step = min(args.total_steps, start_step + args.max_steps_override)
    bw = int(args.benchmark_window)
    bench_first = start_step + int(args.benchmark_warmup) + 1
    bench_last = bench_first + bw - 1
    if bw > 0 and bench_last > end_step and rank == 0:
        _log(f"WARNING: --benchmark-window needs steps up to {bench_last} but the run ends at {end_step}")

    if args.fast and (args.compile_snake or args.fused_aa) and end_step >= args.gan_start_step + args.gan_ramp_steps:
        trainer.prewarm_edge_shapes()  # compile / autotune every edge length before it hits the training clock
    trainer.begin(start_step + 1, end_step)
    t_log = time.perf_counter()
    t_bench = 0.0
    for step in range(start_step + 1, end_step + 1):
        if bw > 0 and step == bench_first:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            t_bench = time.perf_counter()

        trainer.train_step(step)

        if bw > 0 and step == bench_last:
            torch.cuda.synchronize(device)
            ms = (time.perf_counter() - t_bench) * 1000.0 / bw
            if rank == 0:
                print(json.dumps({
                    "status": "MVC_LARGE48_BENCH", "window": bw, "mean_ms_per_it": round(ms, 2),
                    "audio_s_per_s_per_gpu": round(args.batch_per_gpu * args.seg_frames * 0.01 / (ms / 1000.0), 2),
                    "peak_alloc_gb": round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 2),
                    "peak_reserved_gb": round(torch.cuda.max_memory_reserved(device) / 2 ** 30, 2),
                    "world": world, "fast_active": trainer.fast_info,
                }, default=str), flush=True)

        if step % args.log_every == 0 or step == 1:
            met, n = trainer.pop_metrics()  # host sync happens here (and only here)
            if rank == 0:
                dt = (time.perf_counter() - t_log) * 1000.0 / max(1, n)
                lr_g = cosine_lr(step, args.total_steps, args.lr_g, args.min_lr_g, args.lr_warmup)
                print(
                    f"step={step:6d}/{args.total_steps} ms/it={dt:6.1f} lr={lr_g:.2e} "
                    f"mel={met['mel']:.4f} adv={met['adv']:.4f} fm={met['fm']:.4f} "
                    f"d={met['d']:.4f} edge={met['edge']:.4f}",
                    flush=True,
                )
            if not all(math.isfinite(v) for v in met.values()):
                _log(f"WARNING: non-finite metrics on rank {rank} at step {step}: {met}")
            t_log = time.perf_counter()

        if args.aux_log_every > 0 and step % args.aux_log_every == 0:
            aux, _ = trainer.pop_aux_metrics()
            if rank == 0:
                print(f"step={step:6d} comb_l={aux['comb']:.5f} lin_stft_l={aux['lin_stft']:.4f}", flush=True)
        if rank == 0 and (step == 1 or step == end_step or (args.comb_db_every > 0 and step % args.comb_db_every == 0)):
            db = trainer.measure_comb_db()
            if db is not None:
                print(json.dumps({"status": "MVC_LARGE48_COMB", "step": step, "uv_nosrc_comb100_db": round(db, 2)}),
                      flush=True)

        if step % args.save_every == 0 or step == end_step:
            trainer.save(step)

    trainer.finish()
    if distributed:
        dist.barrier(device_ids=[local_rank])
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
