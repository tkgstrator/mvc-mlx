"""MVC v5 ``NSF-HiFiGAN-48k`` (Arm 2) — blazing-fast Multi-GPU DDP trainer.

Trains ``NSFHiFiGAN48k`` (Resize+Conv1d zero-comb up-samplers, pure LeakyReLU MRF, RVC-style strong flat NSF source;
~19.9M params) with exactly the Large-48 trainer's data / frontend / critic / fast-path stack, so the Arm-1 vs Arm-2
showdown differs ONLY in the generator:

* ``v4_audio48`` dataset, ContentStudent-v3 (20 / 40 ms mix, 80 %) + ContentVec teacher (20 %), RMVPEStudent pitch,
  VTLP perturbation, double-buffered async CUDA-stream prefetch            (inherited from ``train_mvc_large48``)
* ``FastBalancedCritics48k``, ``MVCGANStepGraph48k`` (CUDA graph of the mature GAN step), ``ForeachEMA``,
  sync-free on-GPU metric accumulators, atomic off-thread checkpoint writer (inherited)
* Losses (identical to Arm 1): ``45 * MultiResMel48k + 8 * HighResLinearSTFTLoss48k
  + gan_scale * (2 * adv + 4 * fm) + 1 * edge_mel`` with ``gan_start_step = 1000``, ``gan_ramp_steps = 2000``,
  streaming-edge pass on 25 % of the steps (``step % 4 == 0``, cut variant ``k in {0, 1}``)
* There is no Snake / ConvTranspose to fuse and no comb regulariser: ``conv_transpose_phase_balance_loss`` is
  structurally unnecessary (``--comb-weight`` is forced to 0). ``uv_nosrc_comb100_db`` is logged at step 1, every
  ``--comb-db-every`` (5000) steps and at the end — it should read ~0 dB from step 1 on.

Outputs (``--out-dir``): ``mvc_nsfhifi48_step{N}.pt`` (full), ``mvc_nsfhifi48_step{N}_infer_fp16.pt`` (EMA fp16),
``latest.pt`` (atomic symlink), ``speaker_ids.json``.

Launch (Multi-GPU)::

    torchrun --nproc_per_node=2 scripts/train_mvc_nsfhifi48.py --data-dir <v4_audio48> --out-dir <out>
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

_CODE_ROOT = Path(__file__).resolve().parent.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))
_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import train_mvc_large48 as base  # noqa: E402  (dataset / prefetch / trainer machinery, read-only reuse)
from neon_vc.mvc_large48 import (  # noqa: E402
    BalancedCritics48k,
    HighResLinearSTFTLoss48k,
    MultiResMel48k,
    SR_48K,
)
from neon_vc.mvc_nsfhifi48 import NSFHiFi48Config, NSFHiFiGAN48k  # noqa: E402

cosine_lr = base.cosine_lr
Audio48kDataset = base.Audio48kDataset
METRIC_NAMES = base.METRIC_NAMES


def _log(msg: str) -> None:
    print(f"[mvc_nsfhifi48] {msg}", flush=True)


# ===================================================================================== CLI
def build_parser() -> argparse.ArgumentParser:
    ap = base.build_parser()
    ap.description = "MVC v5 NSF-HiFiGAN-48k DDP Trainer"
    ap.set_defaults(
        out_dir=Path("/tmp/neon.EdAPk26R/mvc_nsfhifi48"),
        batch_per_gpu=24, seg_frames=40, h=512, ctx_blocks=4,
        lr_g=2.0e-4, lr_d=2.0e-4, min_lr_g=2.0e-5, min_lr_d=2.0e-5,
        mel_w=45.0, gan_w=2.0, fm_w=4.0, gan_start_step=1000, gan_ramp_steps=2000, lr_warmup=500,
        edge_prob=0.25, edge_w=1.0, save_every=5000, comb_db_every=5000,
        nh=16, noise_v=0.002, noise_uv=0.008, comb_weight=0.0, lin_stft_weight=8.0,
    )
    g = ap.add_argument_group("NSF-HiFiGAN-48k")
    g.add_argument("--ups", type=int, nargs="+", default=[8, 6, 5, 2])
    g.add_argument("--up-kernels", type=int, nargs="+", default=[9, 9, 7, 5])
    return ap


def finalize_args(args: argparse.Namespace) -> argparse.Namespace:
    base.finalize_args(args)
    # no Snake / ConvTranspose exist in this generator: nothing to fuse / compile, no comb regulariser
    for k in ("fused_aa", "compile_snake", "compile_resblocks"):
        setattr(args, k, False)
    args.comb_weight = 0.0
    args.init_from_v40 = None
    return args


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return finalize_args(build_parser().parse_args(argv))


class NSFCheckpointWriter(base.CheckpointWriter):
    """``CheckpointWriter`` with the ``mvc_nsfhifi48_step{N}`` file names."""

    def save(self, step: int, ckpt_cpu: dict, infer_cpu: dict, blocking: bool = False) -> None:
        import threading

        self.wait()
        p_step = self.out_dir / f"mvc_nsfhifi48_step{step}.pt"
        p_inf = self.out_dir / f"mvc_nsfhifi48_step{step}_infer_fp16.pt"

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
class NSFTrainer(base.Trainer):
    """``train_mvc_large48.Trainer`` with the NSF-HiFiGAN generator and the Arm-2 step schedule."""

    EDGE_EVERY = 4  # edge_prob = 0.25 (deterministic: every 4th step, rank-synchronised for DDP)

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        if self.rank == 0:
            self.writer = NSFCheckpointWriter(self.args.out_dir)

    # ------------------------------------------------------------------ models
    def _build_models(self, num_speakers: int, resume_ck: Optional[dict], init_ck: Optional[dict] = None) -> None:
        a, dev = self.args, self.device
        if resume_ck is not None and "config" in resume_ck:
            self.cfg = NSFHiFi48Config.from_dict({**resume_ck["config"], "num_speakers": num_speakers})
        else:
            self.cfg = NSFHiFi48Config(
                num_speakers=num_speakers, h=a.h, ctx_blocks=a.ctx_blocks, ups=tuple(a.ups),
                up_kernels=tuple(a.up_kernels), nh=a.nh, noise_v=a.noise_v, noise_uv=a.noise_uv,
            )
        self.gen = NSFHiFiGAN48k(self.cfg).to(dev)
        self.critics = BalancedCritics48k().to(dev)
        self.mel_loss_fn = MultiResMel48k(sr=SR_48K, f_max=24000.0).to(dev)
        self.lin_stft_fn = HighResLinearSTFTLoss48k(sr=SR_48K).to(dev) if a.lin_stft_weight > 0.0 else None
        if resume_ck is not None:
            self.gen.load_state_dict(resume_ck["gen"])
            if "critics" in resume_ck:
                self.critics.load_state_dict(resume_ck["critics"])

        self.ema_gen = None
        if self.rank == 0:
            self.ema_gen = copy.deepcopy(self.gen).eval().requires_grad_(False)
            if resume_ck is not None:
                self.ema_gen.load_state_dict(resume_ck.get("ema", resume_ck["gen"]))
        self.fast_info["gen_opt"] = {"snake": 0, "conv_transpose": 0, "arch": "nsfhifi48"}

        self.critics_mod = self.critics
        self.fast_info["fast_critics"] = False
        if a.fast_critics:
            try:
                from neon_vc.mvc_large48_fast import FastBalancedCritics48k

                wrapped = FastBalancedCritics48k(self.critics)
                if all(p is q for p, q in zip(wrapped.parameters(), self.critics.parameters())) and \
                        sum(1 for _ in wrapped.parameters()) == sum(1 for _ in self.critics.parameters()):
                    self.critics_mod = wrapped.to(dev)
                    self.fast_info["fast_critics"] = True
                else:
                    _log("WARNING: FastBalancedCritics48k does not share parameters; ignoring")
            except Exception as e:
                _log(f"WARNING: FastBalancedCritics48k unavailable ({e!r}); using BalancedCritics48k")

        self.g_params = [p for p in self.gen.parameters()]
        self.d_params = [p for p in self.critics_mod.parameters()]

        self.ema_upd = None
        self._ema_arg_is_lerp_weight = True
        if self.ema_gen is not None and a.foreach_ema:
            try:
                from neon_vc.mvc_large48_fast import ForeachEMA

                self.ema_upd = ForeachEMA(self.ema_gen, self.gen)
                self._ema_arg_is_lerp_weight = base._probe_ema_arg_mode(ForeachEMA) != "decay"
            except Exception as e:
                _log(f"WARNING: ForeachEMA unavailable ({e!r}); using per-parameter lerp")
                self.ema_upd = None
        self.fast_info["foreach_ema"] = self.ema_upd is not None

    # ------------------------------------------------------------------ the step (edge cadence 25 %)
    def _edge_due(self, step: int) -> bool:
        a = self.args
        return step >= a.gan_start_step + a.gan_ramp_steps and (step % self.EDGE_EVERY == 0)

    def train_step(self, step: int) -> None:
        a = self.args
        with self._on_stream():
            if self.timer is not None:
                self.timer.mark()
            self._set_lr(self.opt_g, cosine_lr(step, a.total_steps, a.lr_g, a.min_lr_g, a.lr_warmup))
            self._set_lr(self.opt_d, cosine_lr(step, a.total_steps, a.lr_d, a.min_lr_d, a.lr_warmup))

            slot = self._acquire(step)
            if self.prefetch and step < self.last_step:
                self._launch(step + 1)
            inputs = slot.tensors()
            self.stats["teacher" if step % 5 == 0 else "student"] += 1
            gan_scale = 0.0 if step < a.gan_start_step else \
                min(1.0, (step - a.gan_start_step) / float(max(1, a.gan_ramp_steps)))

            self.opt_g.zero_grad(set_to_none=self._grad_none)
            edge_l = self._zero
            if self._edge_due(step):
                with self._rng("edge", "edge"):
                    edge_l = self._edge_pass(*inputs, (step // self.EDGE_EVERY) % 2)
                self.stats["edge"] += 1

            with self._rng("gen+critics", "gen+critics"):
                out = self._run_main(inputs, gan_scale, step)
                mel_l, adv_l, fm_l, d_l = out[:4]
                comb_l, lin_l = (out[4], out[5]) if len(out) >= 6 else (self._zero, self._zero)

            with self._rng("ema", "ema"):
                self._ema_update()

            m = torch.stack([mel_l, adv_l, fm_l, d_l, edge_l]).float()
            self.acc += m
            self.acc_n += 1
            self.aux_acc += torch.stack([comb_l, lin_l]).float()
            self.aux_n += 1
            if a.check_finite:
                self.bad += (~torch.isfinite(m)).sum()
            if a.sync_metrics:
                m.cpu()
            ev = torch.cuda.Event()
            ev.record()
            slot.done = ev
            self.stats["steps"] += 1


# ===================================================================================== main
def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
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
        torch.cuda.set_device(0)
    device = torch.device("cuda", local_rank)

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    if distributed:
        dist.barrier(device_ids=[local_rank])

    ds = Audio48kDataset(args.data_dir, seg_frames=args.seg_frames, real_prob=args.real_prob)
    loader = DataLoader(ds, batch_size=args.batch_per_gpu, shuffle=False, num_workers=args.num_workers,
                        pin_memory=True, drop_last=True, persistent_workers=args.num_workers > 0)
    if rank == 0:
        _log(f"speakers={len(ds.spk_to_id):,} game_clips={len(ds.game_rows):,} real_clips={len(ds.real_rows):,} "
             f"world={world} batch/gpu={args.batch_per_gpu} seg_frames={args.seg_frames}")
        (args.out_dir / "speaker_ids.json").write_text(json.dumps(ds.spk_to_id))

    resume_ck, start_step = None, 0
    if args.resume and Path(args.resume).exists():
        resume_ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        start_step = int(resume_ck.get("step", 0))
        if rank == 0:
            _log(f"resumed from {args.resume} @ step {start_step}")

    trainer = NSFTrainer(
        args, device=device, local_rank=local_rank, rank=rank, world=world, distributed=distributed,
        num_speakers=len(ds.spk_to_id), ids=ds.spk_to_id, loader=loader, start_step=start_step, resume_ck=resume_ck,
    )
    del resume_ck

    if rank == 0:
        n_params = sum(p.numel() for p in trainer.gen.parameters())
        _log(f"NSFHiFiGAN48k params={n_params / 1e6:.2f}M ({n_params:,}) cfg={trainer.cfg.to_dict()}")
        flags = {k: getattr(args, k) for k in (
            "fast", "fast_critics", "prefetch_stream", "compile_frontend", "gan_graph", "foreach_ema",
            "ddp_bucket_mb", "graph_warmup", "mel_w", "gan_w", "fm_w", "lin_stft_weight", "edge_w",
            "gan_start_step", "gan_ramp_steps", "lr_warmup")}
        _log("flags " + json.dumps(flags))
        _log("fast-path active " + json.dumps(trainer.fast_info, default=str))

    end_step = args.total_steps
    if args.max_steps_override > 0:
        end_step = min(args.total_steps, start_step + args.max_steps_override)
    bw = int(args.benchmark_window)
    bench_first = start_step + int(args.benchmark_warmup) + 1
    bench_last = bench_first + bw - 1

    if args.fast and end_step >= args.gan_start_step + args.gan_ramp_steps:
        trainer.prewarm_edge_shapes()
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
                    "status": "MVC_NSFHIFI48_BENCH", "window": bw, "mean_ms_per_it": round(ms, 2),
                    "audio_s_per_s_per_gpu": round(args.batch_per_gpu * args.seg_frames * 0.01 / (ms / 1000.0), 2),
                    "peak_alloc_gb": round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 2),
                    "world": world, "fast_active": trainer.fast_info}, default=str), flush=True)

        if step % args.log_every == 0 or step == 1:
            met, n = trainer.pop_metrics()  # the only per-interval host sync
            if rank == 0:
                dt = (time.perf_counter() - t_log) * 1000.0 / max(1, n)
                lr_g = cosine_lr(step, args.total_steps, args.lr_g, args.min_lr_g, args.lr_warmup)
                print(f"step={step:6d}/{args.total_steps} ms/it={dt:6.1f} lr={lr_g:.2e} mel={met['mel']:.4f} "
                      f"adv={met['adv']:.4f} fm={met['fm']:.4f} d={met['d']:.4f} edge={met['edge']:.4f}", flush=True)
            if not all(math.isfinite(v) for v in met.values()):
                _log(f"WARNING: non-finite metrics on rank {rank} at step {step}: {met}")
            t_log = time.perf_counter()

        if args.aux_log_every > 0 and step % args.aux_log_every == 0:
            aux, _ = trainer.pop_aux_metrics()
            if rank == 0:
                print(f"step={step:6d} lin_stft_l={aux['lin_stft']:.4f}", flush=True)
        if rank == 0 and (step == 1 or step == end_step or (args.comb_db_every > 0 and step % args.comb_db_every == 0)):
            db = trainer.measure_comb_db()
            if db is not None:
                print(json.dumps({"status": "MVC_NSFHIFI48_COMB", "step": step, "uv_nosrc_comb100_db": round(db, 2)}),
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
