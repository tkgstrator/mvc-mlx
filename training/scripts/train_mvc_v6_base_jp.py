"""Multi-speaker continual pretraining of ``mvc_v6_base_jp_48k`` from RVC v2 ``f0G48k`` / ``f0D48k`` (design v2 §2-4).

Phase 0 (``--phase0-steps``, default 1000): ``emb_g`` (lr 1e-3) + ``enc_p`` / ``enc_q`` / ``flow`` / ``dec.cond`` (lr 1e-4),
``45 * mel + kl``, decoder body and ``net_d`` frozen. Phase 1 (``--phase1-steps``, default 40000): everything unfrozen,
fresh DDP + ``opt_g`` + ``opt_d``, 500-step linear warmup then cosine, LSGAN (``45 mel + kl + fm + gen``), FP32 EMA.

Sampling is counter-based (``(seed, global draw, rank)``), so ``--resume-from`` reproduces the uninterrupted trajectory;
the speaker table must match the checkpoint and dataset / world-size / batch changes need ``--allow-new-trajectory``.
Checkpoints run rank-0 EMA evaluation on ``val_seen`` AND ``val_dev_unseen`` (sentinel conversion, clean + synthetic mic,
source-leakage / target-sim with ``--eval-embedder``); live-G transition diagnostics are logged separately.

Single process:   python scripts/train_mvc_v6_base_jp.py --applio-root ... --data-dir ... --out-dir ...
4x A100:          torchrun --standalone --nproc_per_node=4 scripts/train_mvc_v6_base_jp.py ...
Local smoke test: python scripts/train_mvc_v6_base_jp.py --smoke-test --applio-root /path/to/Applio --out-dir /tmp/x
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neon_vc import base48k_train_utils as U  # noqa: E402
from neon_vc import base48k_trainer_state as TS  # noqa: E402
from neon_vc.base48k_augment import AugConfig, add_aug_args, aug_config_from_args, augment_w16  # noqa: E402
from neon_vc.base48k_data import (SegmentSampler, ShardStore, dataset_fingerprint, load_speakers,  # noqa: E402
                                  make_synthetic_dataset, make_train_loader, read_index, speaker_table)
from neon_vc.base48k_frontend import (HOP48, SEG_FRAMES, check_frontend_parity, content_full_utterance,  # noqa: E402
                                      content_segment_batch, f0_from_cache, sinc_48k_to_16k)
from neon_vc.mvc_content_student import ContentStudent  # noqa: E402

FIXED_MILESTONES = (0, 100, 500, 1000, 1010, 1050, 1100, 1250, 1500, 2000, 2500)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("applio-root", "data-dir", "out-dir", "pretrained-g", "pretrained-d", "content-ckpt", "resume-from"):
        ap.add_argument(f"--{k}", type=Path, default=None)
    ap.add_argument("--phase0-steps", type=int, default=1000)
    ap.add_argument("--phase1-steps", type=int, default=40000)
    ap.add_argument("--batch-size", type=int, default=16, help="per-rank batch (B_local)")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--lr-g", type=float, default=1e-4)
    ap.add_argument("--lr-emb-p0", type=float, default=1e-3)
    ap.add_argument("--lr-emb-p1", type=float, default=2e-4)
    ap.add_argument("--lr-d", type=float, default=1e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.15)
    ap.add_argument("--warmup-p1", type=int, default=500)
    ap.add_argument("--adv-ramp-steps", type=int, default=0)
    ap.add_argument("--p-head-40", type=float, default=0.8)
    ap.add_argument("--grad-clip", type=float, default=10.0)
    ap.add_argument("--val-z-scale", type=float, default=0.35)
    ap.add_argument("--val-clips", type=int, default=128)
    ap.add_argument("--val-max-frames", type=int, default=400)
    ap.add_argument("--dev-clips", type=int, default=16, help="val_dev_unseen source clips for EMA evaluation")
    ap.add_argument("--dev-sentinels-per-side", type=int, default=1)
    ap.add_argument("--eval-embedder", default=None, help="curation embedder spec for dev source-leakage / target-sim")
    ap.add_argument("--allow-new-trajectory", action="store_true",
                    help="resume despite dataset / world-size / batch / seed changes (non-reproducible trajectory)")
    ap.add_argument("--log-interval", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=5000, help="Phase-1 steps between checkpoints")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--no-tf32", action="store_true")
    ap.add_argument("--no-bf16-frontend", action="store_true")
    ap.add_argument("--check-frontend-parity", action="store_true")
    ap.add_argument("--parity-clips", type=int, default=4)
    ap.add_argument("--skip-emb-audit", action="store_true", help="only for random-init smoke tests")
    ap.add_argument("--sfm-old", type=float, default=float("nan"), help="B_old 3-10 kHz SFM for the D-blindness rule")
    ap.add_argument("--pilot", action="store_true", help="2500 global steps, transition milestones, eval every 500")
    ap.add_argument("--smoke-test", action="store_true", help="synthetic data, random weights, a few steps on CPU/MPS")
    ap.add_argument("--device", default=None)
    add_aug_args(ap)
    args = ap.parse_args(argv)
    if args.pilot:
        args.phase1_steps = max(1, 2500 - args.phase0_steps)
        args.log_interval, args.ckpt_every = min(args.log_interval, 50), 500
        args.check_frontend_parity = True
    if args.smoke_test:
        args.phase0_steps, args.phase1_steps, args.batch_size, args.num_workers = 2, 3, 2, 0
        args.log_interval, args.ckpt_every, args.val_clips, args.val_max_frames = 1, 2, 2, 160
        args.dev_clips = 2
        args.check_frontend_parity, args.skip_emb_audit, args.warmup_p1 = True, True, 2
    if args.applio_root is None or args.out_dir is None:
        ap.error("--applio-root and --out-dir are required")
    if not args.smoke_test and None in (args.data_dir, args.pretrained_g, args.pretrained_d, args.content_ckpt):
        ap.error("--data-dir, --pretrained-g, --pretrained-d and --content-ckpt are required (or --smoke-test)")
    return args


# --------------------------------------------------------------------------------------------- setup


def setup_dist(args):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank, local = int(os.environ.get("RANK", "0")), int(os.environ.get("LOCAL_RANK", "0"))
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda", local)
    else:
        device = torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    torch.backends.cuda.matmul.allow_tf32 = not args.no_tf32
    torch.backends.cudnn.allow_tf32 = not args.no_tf32
    return rank, world, device


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def all_finite(*xs: float, device) -> bool:
    ok = torch.tensor([1.0 if all(np.isfinite(x) for x in xs) else 0.0], device=device)
    if is_dist():
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    return bool(ok.item() > 0.5)


def broadcast(obj, src: int = 0):
    if not is_dist():
        return obj
    box = [obj]
    dist.broadcast_object_list(box, src=src)
    dist.barrier()
    return box[0]


def load_content(args, device) -> ContentStudent:
    if args.content_ckpt is not None:
        return ContentStudent.from_checkpoint(str(args.content_ckpt), device=device).eval()
    torch.manual_seed(0)  # smoke: random v3-geometry (conv2d stem, window 20, pos_kernel 7) small-width student
    m = ContentStudent(dim=64, blocks=10, heads=2, ffn=128, window_frames=20, stem_type="conv2d")
    return m.to(device).eval().requires_grad_(False)


def build_models(args, ap, n_spk: int, device, rank: int):
    net_g = U.build_synthesizer(ap, n_spk)
    if args.pretrained_g is not None:
        sd = U.strip_prefixes(torch.load(args.pretrained_g, map_location="cpu", weights_only=True)["model"])
        w_pre = sd.pop("emb_g.weight")
        missing, unexpected = net_g.load_state_dict(sd, strict=False)
        if set(missing) != {"emb_g.weight"} or unexpected:
            raise RuntimeError(f"f0G48k mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    else:
        w_pre = torch.randn(109, 256) * 0.27  # smoke only: ~4.3-norm rows
    gen = torch.Generator().manual_seed(args.seed)
    init = U.shell_init_emb_g(w_pre, n_spk, gen)
    with torch.no_grad():
        net_g.emb_g.weight.copy_(init["weight"])
    audit = U.audit_emb_g(net_g, init)
    if rank == 0:
        print("[emb_g audit]", json.dumps(audit), flush=True)
    if not audit["ok"] and not args.skip_emb_audit:
        raise RuntimeError(f"Step-0 emb_g audit failed: {audit}")
    d_state = None
    if args.pretrained_d is not None:
        d_state = U.strip_prefixes(torch.load(args.pretrained_d, map_location="cpu", weights_only=True)["model"])
    net_d = U.load_discriminator(ap, d_state)
    return net_g.to(device), net_d.to(device), audit


# --------------------------------------------------------------------------------------------- batches


def prepare_val(rows, store: ShardStore, c_stu, ap, device, n: int, max_frames: int) -> List[Dict]:
    out = []
    with torch.no_grad():
        for r in rows[:n]:
            T = min(int(r["n_frames"]), max_frames)
            w48 = torch.from_numpy(store.pcm(r, 0, T)).to(device)
            phone = content_full_utterance(c_stu, sinc_48k_to_16k(w48), 40)[None, :T]
            f0 = f0_from_cache(torch.from_numpy(store.feat(r, 0, T)).to(device))[None]
            spec = ap.spec(w48[None], 2048, HOP48, 2048, center=False)[:, :, :T]
            out.append({"phone": phone.cpu(), "f0": f0.cpu(), "spec": spec.cpu(), "wav": w48[None].cpu(),
                        "sid": int(r["spk_idx"])})
    return out


def make_batch(b: Dict, c_stu, ap, aug_cfg, aug_gen, np_rng, args, device, aug_log: Dict) -> Dict:
    w48 = b["w48"].to(device, non_blocking=True)
    B = w48.shape[0]
    with torch.no_grad():  # NEVER inference_mode: phone must enter enc_p.emb_phone's autograd graph
        wins = [w48[i, : int(b["n48"][i])] for i in range(B)]
        w16 = [augment_w16(w, aug_cfg, aug_gen, aug_log) for w in wins]
        heads = [40 if np_rng.random() < args.p_head_40 else 20 for _ in range(B)]
        phone = content_segment_batch(c_stu, w16, b["L"].tolist(), heads, bf16=not args.no_bf16_frontend)
        L = b["L"].tolist()
        spec = torch.stack([ap.spec(w[None], 2048, HOP48, 2048, center=False)[0, :, L[i]:L[i] + SEG_FRAMES]
                            for i, w in enumerate(wins)])
        wav = torch.stack([w[L[i] * HOP48:(L[i] + SEG_FRAMES) * HOP48] for i, w in enumerate(wins)])
        pitchf = f0_from_cache(b["feat"].to(device))
    return {"phone": phone, "spec": spec.float().contiguous(), "wav": wav, "pitchf": pitchf,
            "pitch": U.f0_to_coarse(pitchf), "sid": b["sid"].to(device), "clip_id": b["clip_id"]}


# --------------------------------------------------------------------------------------------- trainer


MIC_AUG = AugConfig(p_clean=0.0, p_linear=1.0, p_vtlp=0.0, p_eq=1.0, p_gain=1.0, p_noise=1.0, p_reverb=1.0)


class Trainer:
    def __init__(self, args, rank, world, device):
        self.a, self.rank, self.world, self.dev = args, rank, world, device
        self.out = Path(args.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.ap = U.import_applio(str(args.applio_root))
        self.spk = load_speakers(args.data_dir)
        self.n_spk = int(self.spk["n_train_speakers"])
        self.meta = TS.resume_meta(speaker_table(self.spk), dataset_fingerprint(args.data_dir), world,
                                   args.batch_size, args.seed)
        self.c_stu = load_content(args, device)
        self.net_g, self.net_d, self.emb_audit = build_models(args, self.ap, self.n_spk, device, rank)
        self.store = ShardStore(args.data_dir)
        self.train_rows = read_index(Path(args.data_dir) / "train_index.jsonl")
        self.val_rows = read_index(Path(args.data_dir) / "val_seen_index.jsonl")
        dev_index = Path(args.data_dir) / "val_dev_unseen_index.jsonl"
        if not dev_index.is_file() and not args.smoke_test:
            raise FileNotFoundError(f"{dev_index} is required for dev-unseen EMA evaluation")
        self.dev_rows = read_index(dev_index) if dev_index.is_file() else []
        self.sentinels = TS.pick_sentinels(self.spk, args.dev_sentinels_per_side)
        self.aug_cfg = aug_config_from_args(args)
        self.aug_gen = torch.Generator().manual_seed(args.seed + rank * 10000 + 17)
        self.np_rng = np.random.default_rng(args.seed + rank * 10000)
        self.global_step, self.phase1_step, self.phase = 0, 0, 0
        self.nonfinite, self.aug_log = TS.NonFiniteTracker(3), {}
        self.abort_counters = {"d_over": 0, "d_blind": 0}
        self.phase0_end_val: Optional[float] = None
        self.last_val: Optional[Dict] = None  # EMA checkpoint metrics (val_seen + dev_unseen)
        self.last_live_val: Optional[Dict] = None  # live-G transition diagnostics (milestones / checkpoints)
        self.pending_abort: Optional[str] = None
        self.resume_notes: List[str] = []
        self.g_ddp = self.d_ddp = self.opt_d = self.sch_g = self.sch_d = self.ema = None
        self.enter_phase0()

    # ---------------------------------------------------------------- phases
    def _wrap(self, m):
        if self.world > 1:
            return DDP(m, device_ids=[self.dev.index] if self.dev.type == "cuda" else None,
                       find_unused_parameters=False)
        return m

    def enter_phase0(self):
        U.set_phase0_trainable(self.net_g)
        self.net_d.requires_grad_(False)
        self.g_ddp = self._wrap(self.net_g)
        self.opt_g = torch.optim.AdamW(U.g_param_groups(self.net_g, self.a.lr_g, self.a.lr_emb_p0),
                                       betas=(0.8, 0.99), eps=1e-9)

    def enter_phase1(self):
        self.g_ddp = None  # drop the Phase-0 reducer before rebuilding
        self.net_g.requires_grad_(True)
        self.g_ddp = self._wrap(self.net_g)
        groups = U.g_param_groups(self.net_g, self.a.lr_g, self.a.lr_emb_p1)
        n_opt = sum(len(g["params"]) for g in groups)
        if n_opt != len(list(self.net_g.parameters())):
            raise RuntimeError(f"Phase-1 opt_g covers {n_opt} != {len(list(self.net_g.parameters()))} params")
        self.opt_g = torch.optim.AdamW(groups, betas=(0.8, 0.99), eps=1e-9)
        self.net_d.requires_grad_(True)
        self.d_ddp = self._wrap(self.net_d)
        self.opt_d = torch.optim.AdamW(self.net_d.parameters(), lr=self.a.lr_d, betas=(0.8, 0.99), eps=1e-9,
                                       weight_decay=0.0)
        lam = U.phase1_lambda(self.a.warmup_p1, self.a.phase1_steps, self.a.min_lr_ratio)
        self.sch_g = torch.optim.lr_scheduler.LambdaLR(self.opt_g, [lam, lam])
        self.sch_d = torch.optim.lr_scheduler.LambdaLR(self.opt_d, lam)
        self.ema = U.make_ema(self.net_g, factory=lambda: U.build_synthesizer(self.ap, self.n_spk))
        self.phase = 1

    # ---------------------------------------------------------------- loader
    def loader(self):
        """Batch ``k`` of this rank is a pure function of ``(seed, rank, k)``; ``start_batch = global_step`` on resume.
        A private DataLoader generator keeps worker setup from consuming the (restored) global Torch RNG."""
        ds = SegmentSampler(self.a.data_dir, self.train_rows, self.n_spk, base_seed=self.a.seed, rank=self.rank,
                            batch_size=self.a.batch_size, start_batch=self.global_step)
        return iter(make_train_loader(ds, self.a.batch_size, self.a.num_workers, self.a.seed, self.rank,
                                      pin_memory=self.dev.type == "cuda"))

    # ---------------------------------------------------------------- one step
    def step(self, batch: Dict, diag: bool) -> Dict[str, float]:
        a, ap = self.a, self.ap
        d_ok = True
        B = batch["phone"].shape[0]
        lens = torch.full((B,), SEG_FRAMES, dtype=torch.long, device=self.dev)
        y_hat, ids, _, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = self.g_ddp(
            batch["phone"], lens, batch["pitch"], batch["pitchf"], batch["spec"], lens, batch["sid"])
        y = ap.slice_segments(batch["wav"].unsqueeze(1), ids * HOP48, U.SEG_SLICE * HOP48, dim=3)
        m: Dict[str, float] = {"logs_p_min": float(logs_p.detach().min()), "logs_p_max": float(logs_p.detach().max()),
                               "logs_q_min": float(logs_q.detach().min()), "logs_q_max": float(logs_q.detach().max()),
                               "gen_rms": float(y_hat.detach().pow(2).mean().sqrt()),
                               "real_rms": float(y.pow(2).mean().sqrt())}
        if self.phase == 1:  # ---- D step (DDP-wrapped)
            self.net_d.requires_grad_(True)
            self.opt_d.zero_grad(set_to_none=True)
            d_r, d_g, _, _ = self.d_ddp(y, y_hat.detach())
            loss_d, _, _ = ap.discriminator_loss(d_r, d_g)
            loss_d.backward()
            gn_d = float(torch.nn.utils.clip_grad_norm_(self.net_d.parameters(), a.grad_clip))
            d_ok = all_finite(loss_d.item(), gn_d, device=self.dev)
            if d_ok:  # schedulers advance only with a successful optimizer update
                self.opt_d.step()
                self.sch_d.step()
            m.update(d_loss=loss_d.item(), grad_norm_d=gn_d)
            m["d_branch_real"] = U.d_branch_means(d_r).tolist()
            m["d_branch_fake"] = U.d_branch_means(d_g).tolist()
        y_mel = ap.mel(y.squeeze(1), 2048, 128, U.SR48, HOP48, 2048, 0.0, None, center=False)
        yh_mel = ap.mel(y_hat.squeeze(1), 2048, 128, U.SR48, HOP48, 2048, 0.0, None, center=False)
        l_mel = F.l1_loss(y_mel, yh_mel) * 45.0
        l_kl = ap.kl_loss(z_p, logs_q, m_p, logs_p, z_mask)
        loss_g, parts = l_mel + l_kl, {"mel": l_mel, "kl": l_kl}
        if self.phase == 1:  # ---- G step: unwrapped D, D params frozen, grads flow into y_hat only
            self.net_d.requires_grad_(False)
            _, d_g, fm_r, fm_g = U.unwrap(self.d_ddp)(y, y_hat)
            l_fm, (l_gen, _) = ap.feature_loss(fm_r, fm_g), ap.generator_loss(d_g)
            w = U.adv_weight(self.phase1_step, a.adv_ramp_steps)
            loss_g = loss_g + w * (l_fm + l_gen)
            parts.update(fm=l_fm, gen=l_gen)
            m.update(fm=l_fm.item(), gen=l_gen.item(), adv_w=w)
        if diag and self.rank == 0:
            groups = {"dec": [p for n, p in self.net_g.named_parameters() if n.startswith("dec.")],
                      "enc_p": list(self.net_g.enc_p.parameters())}
            m.update(U.component_grad_norms(parts, groups))
        self.opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        trainable = [p for p in self.net_g.parameters() if p.requires_grad]
        gn_g = float(torch.nn.utils.clip_grad_norm_(trainable, a.grad_clip))
        g_ok = all_finite(loss_g.item(), gn_g, device=self.dev)
        if g_ok:
            self.opt_g.step()
            if self.phase == 1:
                self.sch_g.step()
                m["ema_beta"] = U.update_ema(self.ema, self.net_g, self.phase1_step)
        self.nonfinite.record(d_ok, g_ok)  # one count per failed global iteration (rank-consistent: all_finite syncs)
        m.update(mel45=l_mel.item(), kl=l_kl.item(), loss_g=loss_g.item(), grad_norm_g=gn_g,
                 lr_g=self.opt_g.param_groups[0]["lr"], lr_emb=self.opt_g.param_groups[1]["lr"],
                 **U.emb_norm_stats(self.net_g.emb_g.weight), **self.nonfinite.state_dict())
        if self.nonfinite.exhausted:
            self.save_state()
            raise RuntimeError(f"aborting: non-finite iterations {self.nonfinite.state_dict()}")
        return m

    # ---------------------------------------------------------------- bookkeeping
    def milestones(self) -> set:
        p0 = self.a.phase0_steps
        return set(FIXED_MILESTONES) | {p0, p0 + 10, p0 + 50, p0 + 100, p0 + 250, p0 + 500}

    def log(self, name: str, rec: Dict) -> None:
        if self.rank == 0:
            with open(self.out / name, "a") as f:
                f.write(json.dumps(rec, default=float) + "\n")

    def check_abort(self, m: Dict, val: Optional[Dict]) -> Optional[str]:
        """``val`` = latest LIVE-G diagnostics (same model family as ``phase0_end_val``)."""
        if self.phase != 1 or "d_branch_fake" not in m:
            return None
        fake, real = np.array(m["d_branch_fake"]), np.array(m["d_branch_real"])
        need = int(np.ceil(len(fake) * 2 / 3))
        c = self.abort_counters
        c["d_over"] = c["d_over"] + 1 if (fake < 0.05).sum() >= need else 0
        c["d_blind"] = c["d_blind"] + 1 if (np.abs(real - fake) < 0.05).sum() >= need else 0
        prior = (val or {}).get("val_seen_prior_mel_l1")  # latest rank-0 validation (milestone / checkpoint)
        regress = prior is not None and self.phase0_end_val and prior > 1.15 * self.phase0_end_val
        if c["d_over"] >= 500 and (m.get("fm", 0) > 25.0 or regress):
            return "D-overpower / G-starvation"
        sfm = (val or {}).get("val_seen_prior_sfm_3_10k")
        if c["d_blind"] > 1000 and sfm is not None and np.isfinite(self.a.sfm_old) and sfm > 1.35 * self.a.sfm_old:
            return "D-blindness / vocoder blur"
        return None

    def save(self, terminal: bool = False) -> None:
        if self.rank == 0 and self.ema is not None:
            spk = {"n_train_speakers": self.n_spk}
            snap = U.inference_payload(self.ema, fp16=True, global_step=self.global_step, speakers=spk)
            snap["model"] = {k: v for k, v in snap["model"].items() if not k.startswith("enc_q.")}
            torch.save(snap, self.out / f"ckpt_ema_step{self.global_step:06d}.pt")
            if terminal:
                torch.save(U.inference_payload(self.ema, fp16=False, global_step=self.global_step, speakers=spk),
                           self.out / "mvc_v6_base_jp_48k_multispeaker_ema.pt")
        self.save_state()

    def save_state(self) -> None:
        rngs = U.rng_state(self.aug_gen, self.np_rng)
        if is_dist():
            gathered = [None] * self.world
            dist.all_gather_object(gathered, rngs)
        else:
            gathered = [rngs]
        if self.rank == 0:
            st = {"net_g": self.net_g.state_dict(), "net_d": self.net_d.state_dict(), "opt_g": self.opt_g.state_dict(),
                  "global_step": self.global_step, "phase": self.phase, "phase1_step": self.phase1_step,
                  "speakers": self.spk, "meta": self.meta, "rng": gathered, "nonfinite": self.nonfinite.state_dict(),
                  "phase0_end_val": self.phase0_end_val, "abort_counters": dict(self.abort_counters),
                  "last_val": self.last_val, "last_live_val": self.last_live_val, "aug_log": dict(self.aug_log)}
            if self.phase == 1:
                st.update(net_g_ema=self.ema.state_dict(), opt_d=self.opt_d.state_dict(),
                          sch_g=self.sch_g.state_dict(), sch_d=self.sch_d.state_dict())
            latest, prev = self.out / "train_state_latest.pt", self.out / "train_state_prev.pt"
            tmp = self.out / "train_state_tmp.pt"
            torch.save(st, tmp)
            if latest.exists():
                latest.replace(prev)
            tmp.replace(latest)
        if is_dist():
            dist.barrier()

    def resume(self, path: Path) -> None:
        st = torch.load(path, map_location="cpu", weights_only=False)
        self.resume_notes = TS.check_resume(st.get("meta"), self.meta, self.a.allow_new_trajectory)
        self.net_g.load_state_dict(st["net_g"])
        self.net_d.load_state_dict(st["net_d"])
        self.global_step, self.phase1_step = int(st["global_step"]), int(st["phase1_step"])
        self.phase0_end_val = st.get("phase0_end_val")
        self.nonfinite.load_state_dict(st.get("nonfinite", {}))
        self.abort_counters.update(st.get("abort_counters", {}))
        self.last_val, self.last_live_val = st.get("last_val"), st.get("last_live_val")
        self.aug_log = dict(st.get("aug_log", {}))
        if int(st["phase"]) == 1:
            self.enter_phase1()
            self.ema.load_state_dict(st["net_g_ema"])
            self.opt_d.load_state_dict(st["opt_d"])
            self.sch_g.load_state_dict(st["sch_g"])
            self.sch_d.load_state_dict(st["sch_d"])
        self.opt_g.load_state_dict(st["opt_g"])
        rngs = st["rng"]
        if len(rngs) == self.world:
            U.restore_rng(rngs[self.rank], self.aug_gen, self.np_rng)
        else:  # only reachable with --allow-new-trajectory (world-size change rejected otherwise)
            self.resume_notes.append(f"rng not restored: {len(rngs)} saved ranks != world {self.world}")
        if self.rank == 0 and self.resume_notes:
            print("[resume] new trajectory:", "; ".join(self.resume_notes), flush=True)

    # ---------------------------------------------------------------- evaluation
    def isolated_rng(self):
        """Evaluation must never advance the training RNG streams (bit-exact resume)."""
        return torch.random.fork_rng(devices=[self.dev] if self.dev.type == "cuda" else [])

    def prepare_eval(self):
        a = self.a
        if self.rank != 0:
            return [], [], None, None
        val = prepare_val(self.val_rows, self.store, self.c_stu, self.ap, self.dev, a.val_clips, a.val_max_frames)
        dev = TS.prepare_dev(self.dev_rows, self.store, self.c_stu, self.dev, a.dev_clips, a.val_max_frames, MIC_AUG,
                             a.seed, content_full_utterance, sinc_48k_to_16k, augment_w16, f0_from_cache)
        embed, refs = None, None
        if a.eval_embedder:
            from neon_vc.base48k_speaker import load_embedder

            embed, _ = load_embedder(a.eval_embedder, str(self.dev))
            refs = {}
            for sen in self.sentinels:
                rows = [r for r in self.train_rows if int(r["spk_idx"]) == sen["sid"]][:4]
                es = [embed(sinc_48k_to_16k(torch.from_numpy(self.store.pcm(r)).to(self.dev)).cpu().numpy())
                      for r in rows]
                if es:
                    refs[sen["sid"]] = np.mean(es, 0)
        return val, dev, embed, refs

    def ema_eval(self, val, dev, embed, refs) -> Dict:
        ev = U.validate_seen(self.ema, self.ap, val, self.a.val_z_scale)
        if dev and self.sentinels:
            ev.update(TS.evaluate_dev(self.ema, self.ap, dev, self.sentinels, self.a.val_z_scale, U.sfm_3_10k,
                                      U.f0_to_coarse, embed, refs))
        return ev

    # ---------------------------------------------------------------- main loop
    def run(self) -> Dict:
        a = self.a
        if a.resume_from is not None:
            self.resume(a.resume_from)
        with self.isolated_rng():
            val, dev, embed, refs = self.prepare_eval()
        total = a.phase0_steps + a.phase1_steps
        it = self.loader()
        t_last, ms_set = time.time(), self.milestones()
        if self.global_step == 0 and self.rank == 0:
            with self.isolated_rng():
                v0 = U.validate_seen(self.net_g, self.ap, val, a.val_z_scale)
            self.log("milestones.jsonl", {"global_step": 0, "phase": 0, "emb_audit": self.emb_audit, **v0})
        while self.global_step < total:
            if self.phase == 0 and self.global_step >= a.phase0_steps:
                if self.rank == 0:
                    with self.isolated_rng():
                        v_end = U.validate_seen(self.net_g, self.ap, val, a.val_z_scale)
                    self.phase0_end_val = v_end["val_seen_prior_mel_l1"]
                self.phase0_end_val = broadcast(self.phase0_end_val)
                self.enter_phase1()
            raw = next(it)
            batch = make_batch(raw, self.c_stu, self.ap, self.aug_cfg, self.aug_gen, self.np_rng, a, self.dev,
                               self.aug_log)
            if self.global_step == 0 and is_dist():
                ids = [None] * self.world
                dist.all_gather_object(ids, batch["clip_id"])
                if self.rank == 0 and len({tuple(x) for x in ids}) != self.world:
                    raise RuntimeError("ranks sampled identical clip batches (RNG not rank-unique)")
            self.global_step += 1
            if self.phase == 1:
                self.phase1_step += 1
            is_ms = self.global_step in ms_set
            m = self.step(batch, diag=is_ms)
            m["first_draw"] = int(raw["draw"][0])
            if is_ms and self.rank == 0:  # live-G transition diagnostics (NOT checkpoint metrics)
                with self.isolated_rng():
                    self.last_live_val = U.validate_seen(self.net_g, self.ap, val, a.val_z_scale)
                self.log("milestones.jsonl", {"global_step": self.global_step, "phase": self.phase, "model": "live_g",
                                              **m, **self.last_live_val})
            if self.global_step % a.log_interval == 0 or is_ms:
                dt = (time.time() - t_last) * 1000.0 / max(1, a.log_interval)
                t_last = time.time()
                rec = {"global_step": self.global_step, "phase": self.phase, "phase1_step": self.phase1_step, **m,
                       "step_ms": dt, "eta_min": dt * (total - self.global_step) / 60000.0, "aug": dict(self.aug_log)}
                self.log("metrics.jsonl", rec)
                if self.rank == 0:
                    print(json.dumps({k: rec[k] for k in ("global_step", "phase", "mel45", "kl", "loss_g")}), flush=True)
            if self.rank == 0:  # rank-0 decision, acted on by ALL ranks only at broadcast points (no lone exits)
                self.pending_abort = self.pending_abort or self.check_abort(m, self.last_live_val)
            if self.global_step % a.log_interval == 0 or is_ms:
                shared = broadcast({"abort": self.pending_abort, "live": self.last_live_val} if self.rank == 0 else None)
                self.pending_abort, self.last_live_val = shared["abort"], shared["live"]
                if self.pending_abort:
                    self.save_state()
                    raise RuntimeError(f"early abort at step {self.global_step}: {self.pending_abort}")
            if self.phase == 1 and (self.phase1_step % a.ckpt_every == 0 or self.global_step == total):
                if self.rank == 0:
                    with self.isolated_rng():
                        self.last_live_val = U.validate_seen(self.net_g, self.ap, val, a.val_z_scale)
                        self.last_val = self.ema_eval(val, dev, embed, refs)
                    self.log("milestones.jsonl", {"global_step": self.global_step, "phase": 1, "model": "live_g",
                                                  **self.last_live_val})
                    self.log("checkpoints.jsonl", {"global_step": self.global_step, "model": "ema", **self.last_val})
                shared = broadcast({"ema": self.last_val, "live": self.last_live_val} if self.rank == 0 else None)
                self.last_val, self.last_live_val = shared["ema"], shared["live"]
                self.save(terminal=self.global_step == total)
        return {"global_step": self.global_step, "phase": self.phase, **self.nonfinite.state_dict()}


def main(argv=None) -> int:
    args = parse_args(argv)
    rank, world, device = setup_dist(args)
    tmp = None
    if args.smoke_test and args.data_dir is None:
        tmp = tempfile.TemporaryDirectory()
        args.data_dir = make_synthetic_dataset(Path(tmp.name), n_spk=4, clips_per_spk=3, seed=args.seed)
    torch.manual_seed(args.seed + rank)
    trainer = Trainer(args, rank, world, device)
    if args.check_frontend_parity and rank == 0:
        for r in trainer.val_rows[: args.parity_clips] or trainer.train_rows[: args.parity_clips]:
            w48 = torch.from_numpy(trainer.store.pcm(r)).to(device)
            res = check_frontend_parity(trainer.c_stu, w48)
            print(f"[frontend parity] {r['clip_id']}: max MAE {max(res.values()):.2e}", flush=True)
    if is_dist():
        dist.barrier()
    summary = trainer.run()
    if rank == 0:
        print("[done]", json.dumps(summary), flush=True)
    if is_dist():
        dist.destroy_process_group()
    if tmp is not None:
        tmp.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
