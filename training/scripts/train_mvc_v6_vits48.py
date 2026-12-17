"""MVC v6: Causal Distilled Frontends + MIT Pretrained RVC v2 48 kHz (VITS Flow + 512ch NSF-HiFiGAN).

Adapts MIT-licensed pretrained ``f0G48k.pth`` / ``f0D48k.pth`` directly on native 48 kHz target voice
audio using our causal low-latency frontends (``ContentStudent-v3`` + ``RMVPEStudent``) optionally mixed
with non-causal Teacher (``ContentVec`` + ``BatchedRMVPE``) so a single 28.7M-param 48 kHz VITS Flow +
512ch NSF-HiFiGAN model excels at BOTH 120 ms real-time streaming AND offline full-utterance conversion.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F
from torchaudio.functional import resample as resample_wav
from transformers import HubertModel

APPLIO_ROOT = "/tmp/neon.EdAPk26R/mvc05_rvc/Applio"
if APPLIO_ROOT not in sys.path:
    sys.path.insert(0, APPLIO_ROOT)
if "/tmp/neon.EdAPk26R" not in sys.path:
    sys.path.insert(0, "/tmp/neon.EdAPk26R")

from neon_vc.mvc_content_student import ContentStudent
from neon_vc.mvc_rmvpe import BatchedRMVPE, _ensure_librosa_mel_shim
from neon_vc.mvc_rmvpe_student import RMVPEStudent

_ensure_librosa_mel_shim()
from rvc.lib.algorithm.commons import slice_segments
from rvc.lib.algorithm.discriminators import MultiPeriodDiscriminator
from rvc.lib.algorithm.synthesizers import Synthesizer
from rvc.train.losses import discriminator_loss, feature_loss, generator_loss, kl_loss
from rvc.train.mel_processing import mel_spectrogram_torch, spectrogram_torch

SR_48K = 48000
HOP_48K = 480
SEG_SLICE = 36  # 36 * 480 = 17280 (exact 48000.json segment_size)


def f0_to_coarse(f0: torch.Tensor) -> torch.Tensor:
    f0_mel = 1127.0 * torch.log1p(f0 / 700.0)
    f0_mel_min = 1127.0 * math.log1p(50.0 / 700.0)
    f0_mel_max = 1127.0 * math.log1p(1100.0 / 700.0)
    f0_mel = torch.where(f0_mel > 0, (f0_mel - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0, f0_mel)
    return f0_mel.clamp(1.0, 255.0).round().long()


def formant_jitter_16k(w16: torch.Tensor, alpha: float) -> torch.Tensor:
    n = w16.numel()
    n_warp = max(320, int(round(n / alpha)))
    warped = F.interpolate(w16.view(1, 1, -1), size=n_warp, mode="linear", align_corners=False)
    return F.interpolate(warped, size=n, mode="linear", align_corners=False).view(-1)


class CausalOnlinePitchTracker:
    """Strictly causal online P2 pitch tracker (identical semantics to mvc_streaming_mlx.py)."""

    def __init__(self, target_hz: float = 285.0, cap: float = 12.0):
        self.target_hz = target_hz
        self.cap = cap
        self.hist: deque[tuple[int, float]] = deque()
        self.t = 0
        self.median_hz: Optional[float] = None
        self.s_target = float(np.clip(round(12.0 * math.log2(target_hz / 180.0)), -cap, cap))
        self.s_app = self.s_target
        self.alpha = 1.0 - math.exp(-10.0 / 100.0)

    def step(self, hz: np.ndarray, uv: np.ndarray) -> np.ndarray:
        out = np.zeros(len(hz), dtype=np.float32)
        for i in range(len(hz)):
            h_t, u_t = float(hz[i]), float(uv[i])
            voiced = u_t > 0.5 and math.isfinite(h_t) and h_t > 50.0
            while self.hist and self.hist[0][0] <= self.t - 300:
                self.hist.popleft()
            reliable = voiced
            if reliable and self.median_hz is not None and abs(math.log2(h_t / self.median_hz)) >= 0.75:
                reliable = False
            if reliable:
                self.hist.append((self.t, math.log2(h_t)))
                if self.median_hz is None:
                    self.median_hz = h_t
                    self.s_target = float(np.clip(round(12.0 * math.log2(self.target_hz / max(h_t, 50.0))), -self.cap, self.cap))
                    self.s_app = self.s_target
            if self.hist and (self.t % 10 == 0):
                self.median_hz = float(2.0 ** np.median([v for _, v in self.hist]))
                self.s_target = float(np.clip(round(12.0 * math.log2(self.target_hz / max(self.median_hz, 50.0))), -self.cap, self.cap))
            if voiced:
                if self.t < 20:
                    self.s_app = self.s_target
                else:
                    self.s_app += self.alpha * (self.s_target - self.s_app)
                out[i] = float(np.clip(h_t * (2.0 ** (self.s_app / 12.0)), 50.0, 1100.0))
            else:
                out[i] = 0.0
            self.t += 1
        return out


def sola_micro_blend(prev_tail: Optional[np.ndarray], cand: np.ndarray, sola_n: int, search_n: int) -> np.ndarray:
    """Micro-SOLA phase alignment (±search_n samples) so NSF sine phase is 100% seamless across chunks."""
    if prev_tail is None or len(prev_tail) < sola_n or len(cand) < sola_n + search_n:
        return cand
    ref = prev_tail[:sola_n]
    ref_norm = float(np.linalg.norm(ref)) + 1e-8
    best_off, best_corr = 0, -1e18
    for off in range(0, search_n + 1):
        seg = cand[off : off + sola_n]
        c = float(np.dot(ref, seg)) / (ref_norm * (float(np.linalg.norm(seg)) + 1e-8))
        if c > best_corr:
            best_corr, best_off = c, off
    aligned = cand[best_off:]
    fade = np.linspace(0.0, 1.0, sola_n, dtype=np.float32)
    out = aligned.copy()
    out[:sola_n] = ref * (1.0 - fade) + aligned[:sola_n] * fade
    return out


@torch.no_grad()
def infer_vits_deterministic(
    net_g: Synthesizer,
    phone: torch.Tensor,
    pitch: torch.Tensor,
    nsff0: torch.Tensor,
    sid: torch.Tensor,
    frame_noise: torch.Tensor,
    skip_head: int = 0,
) -> torch.Tensor:
    """Deterministic frame-indexed noise VITS inference so overlapping chunks share identical z_p!"""
    lens = torch.tensor([phone.size(1)], dtype=torch.long, device=phone.device)
    g = net_g.emb_g(sid).unsqueeze(-1)
    m_p, logs_p, x_mask = net_g.enc_p(phone, pitch, lens)
    z_p = (m_p + torch.exp(logs_p) * frame_noise * 0.66666) * x_mask
    z = net_g.flow(z_p, x_mask, g=g, reverse=True)
    if skip_head > 0:
        z = z[:, :, skip_head:]
        nsff0 = nsff0[:, skip_head:]
    o = net_g.dec(z, nsff0, g=g)
    return o[0, 0]


@torch.no_grad()
def extract_student(c_stu: ContentStudent, p_stu: RMVPEStudent, w16: torch.Tensor, T: int):
    ph = c_stu(w16[None], lookahead_ms=40)[0].float()
    _, hz, uv, _ = p_stu.analyze(w16[None], lookahead_ms=20, use_uv_head=True)
    hz = hz[0].float()
    uv = (uv[0].float() > 0.5).float()
    ph = F.interpolate(ph.T.unsqueeze(0), size=T, mode="linear", align_corners=False)[0].T if ph.size(0) != T else ph
    hz = F.interpolate(hz.view(1, 1, -1), size=T, mode="linear", align_corners=False)[0, 0] if hz.numel() != T else hz
    uv = (F.interpolate(uv.view(1, 1, -1), size=T, mode="nearest")[0, 0] > 0.5).float() if uv.numel() != T else uv
    f0 = torch.where(uv > 0.5, hz.clamp(50.0, 1100.0), torch.zeros_like(hz))
    return ph, f0, hz, uv


@torch.no_grad()
def extract_teacher(hubert: HubertModel, rmvpe: BatchedRMVPE, w16: torch.Tensor, T: int):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = hubert(w16[None]).last_hidden_state.float()
    ph = F.interpolate(out.transpose(1, 2), size=T, mode="linear", align_corners=False).transpose(1, 2)[0]
    _, hz_b, uv_b, _ = rmvpe(w16[None])
    hz = F.interpolate(hz_b.float().unsqueeze(1), size=T, mode="linear", align_corners=False)[0, 0]
    uv = (F.interpolate(uv_b.float().unsqueeze(1), size=T, mode="nearest")[0, 0] > 0.5).float()
    f0 = torch.where(uv > 0.5, hz.clamp(50.0, 1100.0), torch.zeros_like(hz))
    return ph, f0, hz, uv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--student-prob", type=float, default=0.70, help="Fraction of batches using causal Student features (0.70=Hybrid, 1.0=Pure-Online)")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seg-frames", type=int, default=52)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--voice-dir", type=Path, default=Path("/tmp/neon.EdAPk26R/v4_audio48/speaker_48k"))
    ap.add_argument("--content-ckpt", type=Path, default=Path("/tmp/neon.EdAPk26R/stage3_content_v3/content_student_best.pt"))
    ap.add_argument("--rmvpe-ckpt", type=Path, default=Path("/tmp/neon.EdAPk26R/stage2_pitch/rmvpe_student_best.pt"))
    args = ap.parse_args()

    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rvc_root = Path("/tmp/neon.EdAPk26R/mvc05_rvc")

    c_stu = ContentStudent.from_checkpoint(str(args.content_ckpt), device=device).eval()
    p_stu = RMVPEStudent.from_checkpoint(str(args.rmvpe_ckpt), device=device).eval()
    hubert = HubertModel.from_pretrained(str(rvc_root / "Resources/embedders/contentvec"), local_files_only=True).to(device).eval().requires_grad_(False)
    rmvpe = BatchedRMVPE(model_path=str(rvc_root / "Resources/predictors/rmvpe.pt"), device=device).eval()

    # 1. Cache all clean native 48 kHz speaker clips with BOTH Student and Teacher features
    t0 = time.monotonic()
    dataset = []
    bank_stu_list, bank_tea_list = [], []
    for p in sorted(args.voice_dir.glob("*.wav")):
        x, sr = sf.read(str(p), dtype="float32")
        if x.ndim == 2:
            x = x.mean(1)
        if sr != SR_48K:
            x = resample_wav(torch.from_numpy(x)[None], sr, SR_48K)[0].numpy()
        x = x - float(x.mean())
        pk = float(np.max(np.abs(x)))
        if pk < 1e-3:
            continue
        x = (x * (0.9 / pk)).astype(np.float32)
        T = len(x) // HOP_48K
        if T < args.seg_frames + 4:
            continue
        w48 = torch.from_numpy(x[: T * HOP_48K]).to(device)
        w16 = resample_wav(w48[None], SR_48K, 16000)[0][: T * 160]
        if w16.numel() < T * 160:
            w16 = F.pad(w16, (0, T * 160 - w16.numel()))

        spec = spectrogram_torch(w48[None], 2048, HOP_48K, 2048, center=False)[0, :, :T]
        ph_s, f0_s, _, _ = extract_student(c_stu, p_stu, w16, T)
        ph_s1, _, _, _ = extract_student(c_stu, p_stu, formant_jitter_16k(w16, 0.90), T)
        ph_s2, _, _, _ = extract_student(c_stu, p_stu, formant_jitter_16k(w16, 1.12), T)
        if args.student_prob < 0.999:
            ph_t, f0_t, _, _ = extract_teacher(hubert, rmvpe, w16, T)
            bank_tea_list.append(ph_t[::4].cpu())
        else:
            ph_t, f0_t = ph_s, f0_s
        bank_stu_list.append(ph_s[::4].cpu())
        dataset.append((
            w48.cpu(), spec.cpu(),
            ph_s.cpu(), ph_s1.cpu(), ph_s2.cpu(), f0_s.cpu(),
            ph_t.cpu(), f0_t.cpu(),
        ))

    bank_stu = torch.cat(bank_stu_list, dim=0).to(device)
    bank_stu_n = F.normalize(bank_stu, dim=-1)
    bank_tea = torch.cat(bank_tea_list, dim=0).to(device) if bank_tea_list else bank_stu
    bank_tea_n = F.normalize(bank_tea, dim=-1)
    print(f"[MVC-v6:sp={args.student_prob:.2f}] cached {len(dataset)} native 48kHz clips in {time.monotonic()-t0:.1f}s (bank_stu={bank_stu.shape})", flush=True)

    # 2. Load MIT Pretrained f0G48k + f0D48k (strict=True!)
    gck = torch.load(rvc_root / "Resources/pretrained_v2/f0G48k.pth", map_location="cpu", weights_only=True)
    dck = torch.load(rvc_root / "Resources/pretrained_v2/f0D48k.pth", map_location="cpu", weights_only=True)
    net_g = Synthesizer(
        1025, SEG_SLICE, 192, 192, 768, 2, 6, 3, 0, "1",
        [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        [12, 10, 2, 2], 512, [24, 20, 4, 4], 109, 256,
        sr=SR_48K, use_f0=True, text_enc_hidden_dim=768, vocoder="HiFi-GAN",
    ).to(device)
    net_g.load_state_dict(gck["model"], strict=True)
    net_d = MultiPeriodDiscriminator(use_spectral_norm=False).to(device)
    net_d.load_state_dict(dck["model"], strict=True)

    opt_g = torch.optim.AdamW(net_g.parameters(), lr=args.lr, betas=(0.8, 0.99), eps=1e-9)
    opt_d = torch.optim.AdamW(net_d.parameters(), lr=args.lr, betas=(0.8, 0.99), eps=1e-9)
    sch_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, args.steps, eta_min=args.lr * 0.2)
    sch_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, args.steps, eta_min=args.lr * 0.2)

    # 3. Pure FP32 official VITS/NSF-HiFiGAN 48kHz training loop
    rng = np.random.default_rng(42)
    B, seg = args.batch_size, args.seg_frames
    t1 = time.monotonic()
    for step in range(1, args.steps + 1):
        net_g.train()
        net_d.train()
        w_b, s_b, p_b, f_b = [], [], [], []
        use_stu = rng.random() < args.student_prob
        for _ in range(B):
            w48, sp, ph_s, ph_s1, ph_s2, f0_s, ph_t, f0_t = dataset[rng.integers(len(dataset))]
            T = ph_s.size(0)
            st = rng.integers(0, T - seg + 1)
            w_b.append(w48[st * HOP_48K : (st + seg) * HOP_48K])
            s_b.append(sp[:, st : st + seg])
            if use_stu:
                r = rng.random()
                ph_pick = ph_s if r < 0.65 else (ph_s1 if r < 0.825 else ph_s2)
                p_b.append(ph_pick[st : st + seg])
                f_b.append(f0_s[st : st + seg])
            else:
                p_b.append(ph_t[st : st + seg])
                f_b.append(f0_t[st : st + seg])

        wav = torch.stack(w_b).to(device)
        spec = torch.stack(s_b).to(device)
        phone = torch.stack(p_b).to(device)
        pitchf = torch.stack(f_b).to(device)
        pitch = f0_to_coarse(pitchf)
        lens = torch.full((B,), seg, dtype=torch.long, device=device)
        sid = torch.zeros(B, dtype=torch.long, device=device)

        y_hat, ids_slice, x_mask, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = net_g(phone, lens, pitch, pitchf, spec, lens, sid)
        y = slice_segments(wav.unsqueeze(1), ids_slice * HOP_48K, SEG_SLICE * HOP_48K, dim=3)

        # D step
        net_d.requires_grad_(True)
        opt_d.zero_grad(set_to_none=True)
        y_d_r, y_d_g, _, _ = net_d(y, y_hat.detach())
        loss_d, _, _ = discriminator_loss(y_d_r, y_d_g)
        loss_d.backward()
        torch.nn.utils.clip_grad_norm_(net_d.parameters(), 10.0)
        opt_d.step()
        sch_d.step()

        # G step
        net_d.requires_grad_(False)
        opt_g.zero_grad(set_to_none=True)
        _, y_d_g, fmap_r, fmap_g = net_d(y, y_hat)
        y_mel = mel_spectrogram_torch(y.squeeze(1), 2048, 128, SR_48K, HOP_48K, 2048, 0.0, None, center=False)
        y_hat_mel = mel_spectrogram_torch(y_hat.squeeze(1), 2048, 128, SR_48K, HOP_48K, 2048, 0.0, None, center=False)
        l_mel = F.l1_loss(y_mel, y_hat_mel) * 45.0
        l_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask)
        l_fm = feature_loss(fmap_r, fmap_g)
        l_gen, _ = generator_loss(y_d_g)
        loss_g = l_mel + l_kl + l_fm + l_gen
        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(net_g.parameters(), 10.0)
        opt_g.step()
        sch_g.step()

        if step % 250 == 0 or step == 1:
            print(
                f"[MVC-v6:sp={args.student_prob:.2f}] step={step:4d}/{args.steps} "
                f"mel45={l_mel.item():.2f} kl={l_kl.item():.3f} fm={l_fm.item():.2f} gen={l_gen.item():.2f} "
                f"d={loss_d.item():.3f} sec={time.monotonic()-t1:.1f}",
                flush=True,
            )

    # 4. Save clean inference-only FP16 checkpoint (no enc_q!)
    infer_sd = {
        k: v.detach().half().cpu() if v.is_floating_point() else v.cpu()
        for k, v in net_g.state_dict().items()
        if not k.startswith("enc_q.")
    }
    ckpt_path = args.out_dir / "mvc_v6_speaker_48k_infer_fp16.pt"
    torch.save({
        "arch": "mvc_v6_vits48",
        "sr": SR_48K,
        "hop": HOP_48K,
        "student_prob": args.student_prob,
        "steps": args.steps,
        "model": infer_sd,
    }, ckpt_path)
    print(f"[MVC-v6:sp={args.student_prob:.2f}] saved {ckpt_path} ({ckpt_path.stat().st_size/1e6:.1f} MB)", flush=True)

    # 5. Render BOTH Online (120 ms true streaming!) AND Offline evaluation sets
    net_g.eval()
    inputs = sorted(Path("/tmp/neon.EdAPk26R/eval_v5_showdown/quality/input").glob("common_voice_*.wav"))

    def apply_knn(ph: torch.Tensor, uv: torch.Tensor, bank: torch.Tensor, bank_n: torch.Tensor, ratio: float):
        if ratio <= 0.0:
            return ph
        qn = F.normalize(ph, dim=-1)
        sims = qn @ bank_n.T
        topv, idx = torch.topk(sims, 6, dim=-1)
        w = F.softmax(topv * 15.0, dim=-1).unsqueeze(-1)
        rep = (bank[idx] * w).sum(dim=-2)
        r = (ratio * uv).unsqueeze(-1)
        out = (1.0 - r) * ph + r * rep
        return out * (ph.norm(dim=-1, keepdim=True).clamp_min(1e-6) / out.norm(dim=-1, keepdim=True).clamp_min(1e-6))

    # 5A. Online 120 ms Streaming (ContentStudent 40ms LA + RMVPEStudent 20ms LA + causal pitch + 60ms gen LA + micro-SOLA!)
    # Chunk = 40 ms (4 frames), past = 100 ms (10 frames), gen lookahead = 60 ms (6 frames) -> 20-frame sliding window!
    for knn_r, tag in [(0.0, "online_120ms_knn0"), (0.20, "online_120ms_knn20")]:
        od = args.out_dir / tag
        od.mkdir(exist_ok=True)
        past_f, chunk_f, look_f = 10, 4, 6
        sola_n = 240    # 5 ms @ 48 kHz
        search_n = 120  # 2.5 ms search
        sid = torch.zeros(1, dtype=torch.long, device=device)
        with torch.inference_mode():
            for p in inputs:
                x, sr = sf.read(str(p), dtype="float32")
                if x.ndim > 1:
                    x = x.mean(1)
                T = len(x) // 160
                w16 = torch.from_numpy(x[: T * 160]).to(device)
                # Causal Student features (verified bit-identical to streaming step()!)
                ph_all, _, hz_all, uv_all = extract_student(c_stu, p_stu, w16, T)
                tracker = CausalOnlinePitchTracker(target_hz=285.0)
                f0_sh_np = tracker.step(hz_all.cpu().numpy(), uv_all.cpu().numpy())
                ph_all = apply_knn(ph_all, uv_all, bank_stu, bank_stu_n, knn_r)
                f0_all = torch.from_numpy(f0_sh_np).to(device)

                # Deterministic per-frame latent noise (identical across overlapping chunk windows!)
                g_rng = torch.Generator(device=device).manual_seed(1234)
                noise_all = torch.randn((1, 192, T + look_f + 4), generator=g_rng, device=device)

                outs = []
                prev_tail = None
                for pos in range(0, T, chunk_f):
                    s0 = max(0, pos - past_f)
                    e0 = min(T, pos + chunk_f + look_f)
                    pad_r = max(0, (pos + chunk_f + look_f) - T)
                    ph_w = ph_all[s0:e0]
                    f0_w = f0_all[s0:e0]
                    nz_w = noise_all[:, :, s0:e0]
                    if pad_r > 0:
                        ph_w = torch.cat([ph_w, ph_w[-1:].expand(pad_r, -1)], dim=0)
                        f0_w = torch.cat([f0_w, f0_w[-1:].expand(pad_r)], dim=0)
                        nz_w = torch.cat([nz_w, noise_all[:, :, e0 : e0 + pad_r]], dim=2)
                    pitch_w = f0_to_coarse(f0_w)[None]
                    # Keep 4 frames of left context inside dec, emit exact [pos - s0 .. pos - s0 + chunk_f]
                    fresh_offset = pos - s0
                    skip_h = max(0, fresh_offset - 4)
                    y_win = infer_vits_deterministic(
                        net_g, ph_w[None], pitch_w, f0_w[None], sid, nz_w, skip_head=skip_h
                    ).float().cpu().numpy()
                    rel_start = (fresh_offset - skip_h) * HOP_48K
                    emit_n = min(chunk_f, T - pos) * HOP_48K
                    cand_s = max(0, rel_start - search_n // 2)
                    cand_e = min(len(y_win), rel_start + emit_n + sola_n + search_n)
                    cand = y_win[cand_s:cand_e]
                    blended = sola_micro_blend(prev_tail, cand, sola_n, min(search_n, max(0, len(cand) - sola_n)))
                    # Align start offset when prev_tail is None
                    if prev_tail is None:
                        off0 = rel_start - cand_s
                        emit = blended[off0 : off0 + emit_n]
                        prev_tail = blended[off0 + emit_n : off0 + emit_n + sola_n] if len(blended) >= off0 + emit_n + sola_n else None
                    else:
                        emit = blended[:emit_n]
                        prev_tail = blended[emit_n : emit_n + sola_n] if len(blended) >= emit_n + sola_n else None
                    outs.append(emit)
                y_out = np.concatenate(outs)[: T * HOP_48K]
                sf.write(od / p.name, np.clip(y_out, -1.0, 1.0), SR_48K, subtype="PCM_16")

    # 5B. Offline Full-Utterance (Teacher ContentVec + BatchedRMVPE)
    if args.student_prob < 0.999:
        for knn_r, tag in [(0.0, "offline_knn0"), (0.35, "offline_knn35")]:
            od = args.out_dir / tag
            od.mkdir(exist_ok=True)
            sid = torch.zeros(1, dtype=torch.long, device=device)
            with torch.inference_mode():
                for p in inputs:
                    x, sr = sf.read(str(p), dtype="float32")
                    if x.ndim > 1:
                        x = x.mean(1)
                    T = len(x) // 160
                    w16 = torch.from_numpy(x[: T * 160]).to(device)
                    ph, f0, hz, uv = extract_teacher(hubert, rmvpe, w16, T)
                    ph = apply_knn(ph, uv, bank_tea, bank_tea_n, knn_r)
                    f0_np = f0.cpu().numpy()
                    v = f0_np > 50.0
                    med = float(np.median(f0_np[v])) if v.any() else 180.0
                    st = float(np.clip(round(12.0 * math.log2(285.0 / max(med, 50.0))), -12.0, 12.0))
                    f0_sh = torch.from_numpy(np.where(v, np.clip(f0_np * (2.0 ** (st / 12.0)), 50.0, 1100.0), 0.0).astype(np.float32)).to(device)
                    pitch = f0_to_coarse(f0_sh)[None]
                    g_rng = torch.Generator(device=device).manual_seed(1234)
                    nz = torch.randn((1, 192, T), generator=g_rng, device=device)
                    y = infer_vits_deterministic(net_g, ph[None], pitch, f0_sh[None], sid, nz, skip_head=0).float().cpu().numpy()
                    sf.write(od / p.name, np.clip(y, -1.0, 1.0), SR_48K, subtype="PCM_16")

    print(f"[MVC-v6:sp={args.student_prob:.2f}] ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
