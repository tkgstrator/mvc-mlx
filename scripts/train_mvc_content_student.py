"""Multi-GPU DDP trainer for the bounded-lookahead causal ContentVec student ``ContentStudent-L20``.

    torchrun --standalone --nproc-per-node=4 scripts/train_mvc_content_student.py \\
        --audio-root v3/audio \\
        --contentvec-path /tmp/neon.EdAPk26R/mvc05_rvc/Resources/embedders/contentvec \\
        --lookahead-ms 20 40 \\
        --batch-per-gpu 32 --crop-sec 2.56 --steps 15000 --val-every 1000 \\
        --eval-inputs-dir /tmp/neon.EdAPk26R/eval_inputs \\
        --out-dir /tmp/neon.EdAPk26R/stage2_content

* Teacher: frozen offline ContentVec (``HubertModel`` layer-12 ``last_hidden_state``, BF16) -> exact Stage-1 100 Hz target
  ``F.interpolate(feat50, scale_factor=2, mode="linear", align_corners=False)`` (raw scale: NO normalisation anywhere, so kNN
  bank / ``MVCBaseNet`` conditioning are unchanged). Student ``T = N // 160``; aligned to ``min(student_T, teacher_T)``.
* Data / split / speaker F0 table / ``speaker`` exclusion / augmentation primitives are shared with
  ``train_mvc_rmvpe_student.py`` (same 64 held-out speakers). 40 % of crops come from low-register (< 165 Hz) speakers.
* Student-input mix: 40 % clean / 30 % VTLP + EQ + mic (``_perturb_source_audio_16k``, i.e. the Stage-1 source perturbation)
  / 30 % noise + RIR. Perturbed items use the CLEAN teacher view 60 % of the time (invariance) and the matched teacher view
  40 % (fidelity to what Stage-1 ContentVec produced on that very input).
* Loss (mean over lookahead heads): ``L1 + 1.0 * (1 - cos) + 0.25 * L1(d/dt)``.
* BF16 autocast (+ optional ``--compile``), AdamW, warmup + cosine, clip 1.0, EMA 0.999 (EMA weights are what is saved).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import train_mvc_rmvpe_student as rt  # noqa: E402  (shared GPU augmentation / crop source / prefetcher / lr / EMA)
from neon_vc.mvc_base_pipeline import _perturb_source_audio_16k  # noqa: E402
from neon_vc.mvc_content_student import ContentStudent, content_distill_loss, count_params  # noqa: E402

EXCLUDED_SPK, MALE_NAMES, LOW_F0_HZ = rt.EXCLUDED_SPK, rt.MALE_NAMES, rt.LOW_F0_HZ
SR_IN, SR, HOP = rt.SR_IN, rt.SR, rt.HOP
DEFAULT_F0_JSON = "/tmp/neon.EdAPk26R/stage2_pitch/speaker_f0.json"
AUG_NAMES = ("clean", "vtlp_eq_mic", "noise_rir")
AUG_PROBS = (0.40, 0.30, 0.30)


# ============================================================================================ augmentation / teacher
def noise_rir_aug(x: torch.Tensor) -> torch.Tensor:
    """30 % bucket: 50 % coloured noise (5-25 dB SNR), 25 % synthetic RIR, 25 % noise + soft clip / compression."""
    B = x.size(0)
    sub = torch.multinomial(torch.tensor([0.5, 0.25, 0.25], device=x.device), B, replacement=True)
    out = x.clone()
    for k in range(3):
        sel = (sub == k).nonzero(as_tuple=True)[0]
        if not sel.numel():
            continue
        if k == 0:
            out[sel] = rt.add_noise(x[sel], 5.0, 25.0).clamp(-1.0, 1.0)
        elif k == 1:
            out[sel] = rt.synthetic_rir_conv(x[sel]).clamp(-1.0, 1.0)
        else:
            out[sel] = rt.soft_clip_or_compress(rt.add_noise(x[sel], 10.0, 25.0).clamp(-1.0, 1.0))
    return out


def augment_student_input(x: torch.Tensor, cat: torch.Tensor) -> torch.Tensor:
    """``cat`` [B] in {0 clean, 1 VTLP+EQ+mic, 2 noise+RIR} -> student input view [B, N]."""
    out = x.clone()
    sel = (cat == 1).nonzero(as_tuple=True)[0]
    if sel.numel():
        out[sel] = _perturb_source_audio_16k(x[sel]).clamp(-1.0, 1.0)
    sel = (cat == 2).nonzero(as_tuple=True)[0]
    if sel.numel():
        out[sel] = noise_rir_aug(x[sel])
    # Random mic gain invariance (-18 to +4 dB on 60% of batch) so student matches ContentVec's GroupNorm gain invariance
    B = out.size(0)
    g_mask = torch.rand(B, 1, device=out.device) < 0.6
    g_db = torch.empty(B, 1, device=out.device).uniform_(-18.0, 4.0)
    gain = torch.where(g_mask, torch.pow(10.0, g_db / 20.0), torch.ones_like(g_db))
    return (out * gain).clamp(-1.0, 1.0)


def sample_aug(B: int, device, force_aug: bool = False, probs=AUG_PROBS) -> torch.Tensor:
    p = torch.tensor(probs, device=device, dtype=torch.float32)
    if force_aug:
        p = p.clone(); p[0] = 0.0
    return torch.multinomial(p / p.sum(), B, replacement=True)


@torch.no_grad()
def teacher_features(hubert: nn.Module, w16: torch.Tensor, aux_layer: int = 0):
    """Exact Stage-1 100 Hz ContentVec target [B, 2 * Tt, 768] (float32) from 16 kHz audio [B, N].
    When ``aux_layer > 0``, returns ``(final_100hz, aux_100hz)`` from ``hidden_states[aux_layer]``."""
    L = (w16.size(1) // 320) * 320
    if aux_layer > 0:
        out = hubert(w16[:, :L].to(next(hubert.parameters()).dtype), output_hidden_states=True)
        f_fin = F.interpolate(out.last_hidden_state.float().transpose(1, 2), scale_factor=2, mode="linear", align_corners=False).transpose(1, 2)
        f_aux = F.interpolate(out.hidden_states[aux_layer].float().transpose(1, 2), scale_factor=2, mode="linear", align_corners=False).transpose(1, 2)
        return f_fin, f_aux
    feat50 = hubert(w16[:, :L].to(next(hubert.parameters()).dtype)).last_hidden_state
    return F.interpolate(feat50.float().transpose(1, 2), scale_factor=2, mode="linear", align_corners=False).transpose(1, 2)


# ============================================================================================ metrics
class ContentMetrics:
    """Mean cosine / L1 / feature-norm ratio over frames (all clips pooled)."""

    def __init__(self):
        self.n = 0
        self.cos = self.l1 = self.ratio = self.pn = self.tn = 0.0

    @torch.no_grad()
    def add(self, pred: torch.Tensor, target: torch.Tensor):
        T = min(pred.size(1), target.size(1))
        p, t = pred[:, :T].float(), target[:, :T].float()
        n = p.size(0) * T
        pn, tn = p.norm(dim=-1), t.norm(dim=-1)
        self.n += n
        self.cos += float(F.cosine_similarity(p, t, dim=-1).sum())
        self.l1 += float((p - t).abs().mean(-1).sum())
        self.ratio += float((pn / tn.clamp_min(1e-6)).sum())
        self.pn += float(pn.sum()); self.tn += float(tn.sum())

    def result(self) -> dict:
        n = max(1, self.n)
        return {"cos": round(self.cos / n, 5), "l1": round(self.l1 / n, 5), "norm_ratio": round(self.ratio / n, 5),
                "norm_ratio_of_means": round(self.pn / max(1e-9, self.tn), 5), "frames": self.n}


class AllHeads(nn.Module):
    """DDP/compile-friendly wrapper: one backbone pass, every lookahead head (+ optional aux heads)."""

    def __init__(self, m: ContentStudent):
        super().__init__()
        self.m = m

    def forward(self, w16):
        return self.m.forward_all(w16, return_aux=(self.m.aux_heads is not None))


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-root", default="v3/audio")
    ap.add_argument("--contentvec-path", default="/tmp/neon.EdAPk26R/mvc05_rvc/Resources/embedders/contentvec")
    ap.add_argument("--rmvpe-path", default="/tmp/neon.EdAPk26R/mvc05_rvc/Resources/predictors/rmvpe.pt",
                    help="only used to estimate the speaker F0 table when --speaker-f0-json does not exist")
    ap.add_argument("--applio-root", default="/tmp/neon.EdAPk26R/mvc05_rvc/Applio")
    ap.add_argument("--lookahead-ms", type=int, nargs="+", default=[20, 40])
    ap.add_argument("--dim", type=int, default=320)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--heads", type=int, default=5)
    ap.add_argument("--ffn", type=int, default=1280)
    ap.add_argument("--window-frames", type=int, default=60)
    ap.add_argument("--stem-type", default="linear", choices=("linear", "conv2d"))
    ap.add_argument("--aux-block-idx", type=int, default=0, help="if >0, attach aux distillation heads after this 1-based block")
    ap.add_argument("--aux-teacher-layer", type=int, default=6, help="HuBERT hidden_states index for aux supervision")
    ap.add_argument("--aux-weight", type=float, default=0.25)
    ap.add_argument("--delta-cos-w", type=float, default=0.0)
    ap.add_argument("--aug-probs", type=float, nargs=3, default=list(AUG_PROBS), help="clean / vtlp_eq_mic / noise_rir probs")
    ap.add_argument("--batch-per-gpu", type=int, default=32)
    ap.add_argument("--crop-sec", type=float, default=2.56)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--min-lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-speakers", type=int, default=64)
    ap.add_argument("--val-low-speakers", type=int, default=24)
    ap.add_argument("--val-crops", type=int, default=128)
    ap.add_argument("--p-low", type=float, default=0.4, help="fraction of crops drawn from low-register (<165 Hz) speakers")
    ap.add_argument("--p-matched-teacher", type=float, default=0.4,
                    help="for perturbed inputs: probability the teacher sees the SAME perturbed view (else the clean view)")
    ap.add_argument("--speaker-f0-json", default=DEFAULT_F0_JSON)
    ap.add_argument("--eval-inputs-dir", default="")
    ap.add_argument("--compile", action="store_true")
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

    from torchaudio.transforms import Resample
    from transformers import HubertModel
    hubert = HubertModel.from_pretrained(args.contentvec_path, local_files_only=True).to(device).eval().requires_grad_(False)
    hubert_val = copy.deepcopy(hubert).float() if rank == 0 else None  # fp32 teacher for validation (== Stage-1 extraction)
    hubert = hubert.to(torch.bfloat16)
    down = Resample(SR_IN, SR).to(device)
    crop24 = int(round(args.crop_sec * SR_IN))
    crop16 = int(round(args.crop_sec * SR)) // HOP * HOP

    # ------------------------------------------------------------------ speakers, F0 table, split (== RMVPE student split)
    by_spk = rt.load_manifest(Path(args.audio_root))
    f0_path = Path(args.speaker_f0_json)
    if not f0_path.exists():
        f0_path = out / "speaker_f0.json"
    if not f0_path.exists():
        from neon_vc.mvc_rmvpe import BatchedRMVPE
        teacher = BatchedRMVPE(model_path=args.rmvpe_path, applio_root=args.applio_root, device=device).eval()
        part = rt.estimate_speaker_f0(args.audio_root, by_spk, teacher, down, device, rank, world, crop24)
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
        del teacher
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
    log({"status": "CONTENT_STUDENT_DATA", "speakers": len(names), "train": len(train_all), "train_low_lt165": len(train_low),
         "val_speakers": len(val_set), "val_low": len(val_low), "speaker_excluded": True, "world": world,
         "f0_json": str(f0_path)})

    # ------------------------------------------------------------------ model
    aux_blk = args.aux_block_idx if args.aux_block_idx > 0 else None
    model = ContentStudent(dim=args.dim, blocks=args.blocks, heads=args.heads, ffn=args.ffn, window_frames=args.window_frames,
                           lookaheads_ms=tuple(args.lookahead_ms), stem_type=args.stem_type, aux_block_idx=aux_blk).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    cfg = dict(model.cfg)
    wrapped = AllHeads(model)
    if args.compile:
        wrapped = torch.compile(wrapped)
    net = DDP(wrapped, device_ids=[local_rank]) if distributed else wrapped
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98), fused=True)
    start_step, best = 0, float("inf")
    latest = out / "latest.pt"
    if args.resume and latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["raw"]); ema.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start_step, best = int(ck["step"]), float(ck.get("best", best))
    log({"status": "CONTENT_STUDENT_START", "params": count_params(model), "lookahead_ms": list(args.lookahead_ms),
         "start_step": start_step, "steps": args.steps, "global_batch": args.batch_per_gpu * world, "compile": bool(args.compile)})

    # ------------------------------------------------------------------ data
    src = rt.CropSource(Path(args.audio_root), by_spk, crop24, args.seed * 131 + rank * 17 + start_step)
    pre = rt.Prefetcher(src, train_low, train_all, args.batch_per_gpu, args.p_low)

    # ------------------------------------------------------------------ validation material (rank 0)
    val_sets: dict = {}
    eval_clips: list = []
    if rank == 0:
        vsrc = rt.CropSource(Path(args.audio_root), by_spk, crop24, 999)

        def mk(pool, n):
            return down(torch.from_numpy(vsrc.batch([], pool, n, 0.0)).to(device))[:, :crop16]
        w_clean = mk(sorted(val_set), args.val_crops)
        w_low = mk(sorted(val_low), args.val_crops) if val_low else None
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(1234)
            w_noisy = augment_student_input(w_clean, sample_aug(w_clean.size(0), device, force_aug=True))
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
        log({"status": "CONTENT_STUDENT_VAL_READY", "sets": {k: int(v[0].size(0)) for k, v in val_sets.items()},
             "eval_inputs": len(eval_clips)})

    @torch.no_grad()
    def validate(step):
        res = {}
        for name, (w_in, w_t) in val_sets.items():
            accs = {ms: ContentMetrics() for ms in args.lookahead_ms}
            for i in range(0, w_in.size(0), 32):
                tgt = teacher_features(hubert_val, w_t[i:i + 32])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = ema.forward_all(w_in[i:i + 32])
                for ms, pred in o.items():
                    accs[ms].add(pred, tgt)
            res[name] = {str(ms): a.result() for ms, a in accs.items()}
        if eval_clips:
            for grp, pick in (("eval_all8", lambda n: True), ("eval_male3", lambda n: n in MALE_NAMES)):
                accs = {ms: ContentMetrics() for ms in args.lookahead_ms}
                for nm, w in eval_clips:
                    if not pick(nm):
                        continue
                    tgt = teacher_features(hubert_val, w[None])
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        o = ema.forward_all(w[None])
                    for ms, pred in o.items():
                        accs[ms].add(pred, tgt)
                res[grp] = {str(ms): a.result() for ms, a in accs.items()}
        # model selection: mean (1 - cos) over heads on synthetic sets + real eval clips (lower is better)
        keys = [k for k in res if k in ("clean", "noisy_vs_clean_teacher", "male_low_lt165", "eval_all8")]
        vals = [1.0 - res[k][str(ms)]["cos"] for k in keys for ms in args.lookahead_ms]
        score = float(np.mean(vals)) if vals else float("inf")
        log({"val_step": step, "score_1_minus_cos": round(score, 5), **res})
        return score

    def save(path, step, extra=None):
        torch.save({"step": step, "config": cfg, "model": ema.state_dict(), "raw": model.state_dict(),
                    "opt": opt.state_dict(), "best": best, **(extra or {})}, path)

    # ------------------------------------------------------------------ train
    t_win, n_win = time.monotonic(), 0
    net.train()
    for step in range(start_step + 1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = rt.lr_at(step, args.lr, args.min_lr, args.warmup, args.steps)
        w24 = pre.next(device)
        with torch.no_grad():
            x16 = down(w24)[:, :crop16]
            cat = sample_aug(x16.size(0), device, probs=tuple(args.aug_probs))
            x_aug = augment_student_input(x16, cat)
            matched = (torch.rand(x16.size(0), device=device) < args.p_matched_teacher) & (cat != 0)
            tin = torch.where(matched.unsqueeze(1), x_aug, x16)
            if aux_blk is not None:
                target, target_aux = teacher_features(hubert, tin, aux_layer=args.aux_teacher_layer)
            else:
                target, target_aux = teacher_features(hubert, tin), None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            net_out = net(x_aug)
        if aux_blk is not None:
            outputs, aux_outputs = net_out
            loss, parts = content_distill_loss(outputs, target, delta_cos_w=args.delta_cos_w)
            loss_aux, _ = content_distill_loss(aux_outputs, target_aux, delta_cos_w=0.0)
            loss = loss + args.aux_weight * loss_aux
            parts["aux"] = loss_aux.detach()
        else:
            loss, parts = content_distill_loss(net_out, target, delta_cos_w=args.delta_cos_w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        rt.ema_update(ema, model, args.ema)
        n_win += 1
        if step % args.log_every == 0 or step == args.steps:
            torch.cuda.synchronize(device)
            dt = time.monotonic() - t_win
            log({"step": step, "loss": round(float(loss), 4), "lr": round(opt.param_groups[0]["lr"], 7),
                 "ms_per_step": round(1000 * dt / n_win, 1),
                 "crops_per_sec": round(n_win * args.batch_per_gpu * world / dt, 1),
                 **{k: round(float(v_), 4) for k, v_ in parts.items()}})
            t_win, n_win = time.monotonic(), 0
        if step % args.val_every == 0 or step == args.steps:
            if rank == 0:
                score = validate(step)
                if score < best:
                    best = score
                    save(out / "content_student_best.pt", step, {"val_score": score})
                save(out / f"content_student_step{step}.pt", step, {"val_score": score})
                save(latest, step)
            barrier()

    pre.close()
    if rank == 0:
        log({"status": "CONTENT_STUDENT_DONE", "best_score_1_minus_cos": round(best, 5), "out_dir": str(out)})
    barrier()
    if distributed:
        dist.destroy_process_group()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)  # daemon prefetch thread / NCCL teardown must never hang the launcher


if __name__ == "__main__":
    main()
