"""Apple Silicon benchmark: FP32 vs FP16 vs Naive-Q4 vs oQe-Q4 vs oQ4e for the Stage-2 MVC MLX models.

Frontends (real trained weights, streaming ``step_from_mel`` latency + held-out accuracy):

* ``ContentStudentMLX``  ``content_student_v2_best.pt`` (10.43 M, ``window_frames=16``, 20 ms head)
* ``RMVPEStudentMLX``    ``rmvpe_student_best.pt``      (3.16 M, 20 ms head, 9-bin decode)

Variants: ``fp32`` / ``fp16`` (dense), ``naive_q4`` (``mx.quantize`` uniform 4 bit), ``oqe_q4`` (imatrix LSQ refit,
uniform 4 bit - isolates the refit), ``oq4e`` (LSQ + sensitivity-driven 4/6/8 mix at 4.8 nominal bits). All quantized
variants keep the protected tensors (stem, norms, depthwise/pos convs, gammas, biases, output heads) in FP16 and run
the quantized linears as ``mx.quantized_matmul`` with FP16 compute.

Latency: per chunk size (1 frame = 10 ms, 2 frames = 20 ms), ``--warmup`` (50) + ``--iters`` (500) fully synchronised
calls (``mx.eval`` of the outputs and the whole streaming state), fresh mel chunks every call.

Accuracy (held-out Common Voice files 6-7, never used for calibration): Content = mean frame cosine vs FP32;
RMVPE = median / mean |cents| on frames voiced in both + UV agreement vs FP32.

``--mvc`` also reports MVCBaseNet 54k + speaker LoRA32 (size + held-out waveform SNR / MAE vs FP32; the fused Metal
vocoder graph dequantizes at load, so its latency equals the FP graph and is not re-measured here).

Example::

    /opt/homebrew/bin/uv run --no-project --with mlx --with torch --with torchaudio --with numpy --with soundfile \\
        python tools/voice-training/scripts/bench_mvc_oq4e_mlx.py
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neon_vc import mvc_frontends_mlx as FE  # noqa: E402
from neon_vc import mvc_oq4e_mlx as Q  # noqa: E402

mx = Q.mx
REPO = ROOT.parents[1]
WEIGHTS = REPO / ".build" / "mvc-stage2-weights"
CALIB = REPO / ".build" / "voice-comparison" / "quality" / "input"
OUT = REPO / ".build" / "mvc-stage2-bench" / "bench_oq4e.json"
VARIANTS = ("fp32", "fp16", "naive_q4", "oqe_q4", "oq4e")


def chip_name() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:  # noqa: BLE001
        return platform.processor() or "unknown"


def timed(fn, warmup: int, iters: int) -> dict:
    for i in range(warmup):
        fn(i)
    ts = np.empty(iters, np.float64)
    for i in range(iters):
        t0 = time.perf_counter()
        fn(warmup + i)
        ts[i] = (time.perf_counter() - t0) * 1e3
    return {"p50": float(np.percentile(ts, 50)), "p95": float(np.percentile(ts, 95)),
            "p99": float(np.percentile(ts, 99)), "mean": float(ts.mean())}


def _cos(a, b) -> float:
    a = np.array(a.astype(mx.float32), np.float64).reshape(-1, a.shape[-1])
    b = np.array(b.astype(mx.float32), np.float64).reshape(-1, b.shape[-1])
    return float(np.mean(np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)))


def _pitch(out, ref) -> dict:
    cents, uvm = [], []
    for (h, u, _), (h0, u0, _) in zip(out, ref):
        h, u, h0, u0 = (np.array(z).ravel() for z in (h, u, h0, u0))
        v = (u > 0.5) & (u0 > 0.5)
        cents.append(np.abs(1200 * np.log2(h[v] / h0[v])))
        uvm.append(np.mean(u == u0))
    c = np.concatenate(cents)
    return {"median_cents": float(np.median(c)), "mean_cents": float(np.mean(c)),
            "gross_50c": float(np.mean(c > 50)), "uv_match": float(np.mean(uvm))}


def build_variants(cls, ckpt: Path, cal_m, mel, target_bits: float, group_size: int):
    m32 = cls.from_checkpoint(str(ckpt), dtype="float32", compile_model=False, mel=mel)
    t0 = time.perf_counter()
    im = Q.collect_frontend_imatrix(m32, cal_m)
    sens = Q.frontend_sensitivity_fn(m32, cal_m[:4])
    out = {"fp32": (cls.from_checkpoint(str(ckpt), dtype="float32", compile_model=True, mel=mel), None),
           "fp16": (cls.from_checkpoint(str(ckpt), dtype="float16", compile_model=True, mel=mel), None)}
    out["naive_q4"] = Q.quantize_frontend(m32, im, "naive", bits=4, group_size=group_size, dtype="float16")
    out["oqe_q4"] = Q.quantize_frontend(m32, im, "oq", bits=4, group_size=group_size, dtype="float16")
    out["oq4e"] = Q.quantize_frontend(m32, im, "oq4e", target_bits=target_bits, group_size=group_size,
                                      dtype="float16", sensitivity_fn=sens)
    return m32, out, time.perf_counter() - t0


def bench_frontend(name, cls, ckpt, audio, args) -> dict:
    mel = audio["mel"]
    m32, variants, qtime = build_variants(cls, ckpt, audio["cal_m"], mel, args.target_bits, args.group_size)
    n_params = sum(v.size for v in m32.p.values())
    is_content = name == "content"
    ref = [m32.forward_from_mel(m, args.lookahead_ms) if is_content
           else m32.forward_from_mel(m, args.lookahead_ms, decode=True) for m in audio["ev_m"]]
    mx.eval(ref)
    # fresh streaming mel chunks
    stream = np.concatenate(audio["ev"] + audio["cal"])
    res = {"params": int(n_params), "quantize_seconds": round(qtime, 2), "variants": {}}
    for vname in VARIANTS:
        model, rep = variants[vname]
        nbytes = model.model_bytes()
        r = {"size_mb": nbytes / 1e6, "bpw_all": 8.0 * nbytes / n_params,
             "bits_nominal_q": None if rep is None else rep.avg_bits,
             "bits_histogram": None if rep is None else rep.to_json()["bits_histogram"]}
        if is_content:
            r["cos_vs_fp32"] = float(np.mean([_cos(model.forward_from_mel(m, args.lookahead_ms), rr)
                                              for m, rr in zip(audio["ev_m"], ref)]))
        else:
            r.update(_pitch([model.forward_from_mel(m, args.lookahead_ms, decode=True) for m in audio["ev_m"]], ref))
        r["latency"] = {}
        for frames in args.chunks:
            n = frames * FE.HOP
            n_chunks = 256
            pcm = mel.init_state(1)
            mels = []
            for i in range(n_chunks):
                m, pcm = mel.step(mx.array(stream[i * n:(i + 1) * n][None]), pcm)
                mels.append(m)
            mx.eval(mels)
            st = [model.init_state(1)]
            if is_content:
                def f(i, st=st, mels=mels, model=model):
                    o = model.step_from_mel(mels[i % n_chunks], st[0], args.lookahead_ms)
                    c = st[0]["core"]
                    mx.eval(o, c["conv"], c["k"], c["v"], c["nv"])
            else:
                def f(i, st=st, mels=mels, model=model):
                    o = model.step_from_mel(mels[i % n_chunks], st[0], args.lookahead_ms, decode=True)
                    mx.eval(o, st[0]["conv"])
            r["latency"][f"{frames * 10}ms"] = timed(f, args.warmup, args.iters)
        res["variants"][vname] = r
        lat = "  ".join(f"{k} p50 {v['p50']:.3f} / p95 {v['p95']:.3f} ms" for k, v in r["latency"].items())
        acc = (f"cos {r['cos_vs_fp32']:.5f}" if is_content else
               f"cents med {r['median_cents']:.3f} mean {r['mean_cents']:.3f} UV {r['uv_match']:.4f}")
        print(f"  [{name}] {vname:8s} {r['size_mb']:7.2f} MB  bpw {r['bpw_all']:5.2f}  {acc}  {lat}", flush=True)
    return res


def bench_mvc(audio, args) -> dict:
    from neon_vc import mvc_base_mlx as MB  # noqa: PLC0415

    mel = audio["mel"]
    ct = FE.ContentStudentMLX.from_checkpoint(str(WEIGHTS / "content_student_v2_best.pt"), compile_model=False, mel=mel)
    rm = FE.RMVPEStudentMLX.from_checkpoint(str(WEIGHTS / "rmvpe_student_best.pt"), compile_model=False, mel=mel)

    def feats(x, sec):
        m = mel(mx.array(x[: int(sec * 16000)]))
        hz, uv, _ = rm.forward_from_mel(m, 20, decode=True)
        return np.array(ct.forward_from_mel(m, 20)[0]), np.array(hz[0]), np.array(uv[0])

    calf = [feats(x, 4.0) for x in audio["cal"][:7]]
    evf = [feats(x, 5.0) for x in audio["ev"]]
    raw, ids = MB.load_base_state(WEIGHTS / "mvc_base_54k_infer_fp16.pt")
    voice = MB.load_voice_pack(WEIGHTS / "rv54k_lora32" / "voice_best_lora.pt", raw)
    dense, _ = MB.apply_voice(raw, voice)
    im = Q.mvc_collect_imatrix(MB.MVCBaseMLX(raw, ids, compile_model=False, fused_kernels=False), dense, voice.emb, calf)
    mf = MB.MVCBaseMLX(raw, ids, dtype="float32", compile_model=True, fused_kernels=True)
    base_layers = Q.mvc_apply_dense(mf, dense, voice.emb)

    def run(fs):
        return [np.array(mf.forward(p[None], f[None], u[None]))[0] for p, f, u in fs]

    probe = calf[:3]
    ref_p, ref_e = run(probe), run(evf)

    def sens(ov):
        d2 = dict(dense)
        d2.update(ov)
        keys = {mf.graph.layer_of(k) for k in ov}
        Q.mvc_apply_dense(mf, d2, voice.emb, base_layers, keys)
        out = run(probe)
        Q.mvc_apply_dense(mf, dense, voice.emb, base_layers, keys)
        return sum(float(np.sum((a - b) ** 2)) for a, b in zip(out, ref_p)) / sum(float(np.sum(b ** 2)) for b in ref_p)

    def metr(out):
        snr = 10 * np.log10(sum(np.sum(b ** 2) for b in ref_e) / max(sum(np.sum((a - b) ** 2) for a, b in zip(out, ref_e)), 1e-30))
        return float(snr), float(np.mean(np.concatenate([np.abs(a - b) for a, b in zip(out, ref_e)])))

    n = sum(v.size for v in dense.values())
    n_voice = n - dense["spk_emb.weight"].size + dense["spk_emb.weight"].shape[1]   # voice-merged: 1 embedding row
    res = {"params": int(n), "params_voice_merged": int(n_voice), "variants": {}}
    res["variants"]["fp32"] = {"size_mb": n_voice * 4 / 1e6, "bpw_all": 32.0, "snr_db": None, "mae": 0.0}
    d16 = {k: v.astype(np.float16).astype(np.float64) for k, v in dense.items()}
    Q.mvc_apply_dense(mf, d16, voice.emb)
    s, m = metr(run(evf))
    res["variants"]["fp16"] = {"size_mb": n_voice * 2 / 1e6, "bpw_all": 16.0, "snr_db": s, "mae": m}
    for vname, meth, kw in (("naive_q4", "naive", {}), ("oqe_q4", "oq", {}), ("oq4e", "oq4e", {"sensitivity_fn": sens})):
        dq, q, rep = Q.quantize_mvc_dense(dense, im, meth, bits=4, target_bits=args.target_bits,
                                          group_size=args.group_size, **kw)
        Q.mvc_apply_dense(mf, dq, voice.emb)
        s, m = metr(run(evf))
        path = OUT.parent / f"mvc_base_54k_speaker_{vname}.safetensors"
        size = Q.save_mvc_bundle(path, dq, q, voice.emb, {"report": rep.to_json()})
        res["variants"][vname] = {"size_mb": size / 1e6, "bpw_all": 8.0 * size / n_voice, "snr_db": s, "mae": m,
                                  "bits_nominal_q": rep.avg_bits, "bits_histogram": rep.to_json()["bits_histogram"],
                                  "bundle": str(path.relative_to(REPO))}
    for k, v in res["variants"].items():
        print(f"  [mvc-base] {k:8s} {v['size_mb']:7.2f} MB  bpw {v['bpw_all']:5.2f}  SNR {(v['snr_db'] if v['snr_db'] is not None else float('inf')):6.2f} dB  "
              f"MAE {v['mae']:.2e}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--chunks", default="1,2", help="chunk sizes in 10 ms frames")
    ap.add_argument("--lookahead-ms", type=int, default=20)
    ap.add_argument("--target-bits", type=float, default=4.8)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--no-mvc", action="store_true")
    ap.add_argument("--content-ckpt", default=str(WEIGHTS / "content_student_v2_best.pt"))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    args.chunks = [int(c) for c in args.chunks.split(",")]
    if mx is None:
        raise SystemExit("mlx is not installed")
    wavs = sorted(CALIB.glob("*.wav"))
    if len(wavs) < 8:
        raise SystemExit(f"need 8 calibration wavs in {CALIB}")
    mel = FE.CausalLogMelMLX(compile_model=True)
    cal = Q.load_calibration_audio(wavs[:6], n_synthetic=2)
    ev = Q.load_calibration_audio(wavs[6:8])
    audio = {"mel": mel, "cal": cal, "ev": ev, "cal_m": [mel(mx.array(x)) for x in cal],
             "ev_m": [mel(mx.array(x)) for x in ev]}
    result = {"chip": chip_name(), "mlx": mx.__version__, "warmup": args.warmup, "iters": args.iters,
              "lookahead_ms": args.lookahead_ms, "target_bits": args.target_bits, "group_size": args.group_size,
              "calibration": [w.name for w in wavs[:6]] + ["synthetic x2"], "held_out": [w.name for w in wavs[6:8]]}
    print(f"{result['chip']}  mlx {result['mlx']}  warmup {args.warmup}  iters {args.iters}", flush=True)
    ck_path = Path(args.content_ckpt)
    key_name = "content_student_v3" if "v3" in ck_path.name else "content_student_v2"
    result[key_name] = bench_frontend("content", Q.OQContentStudentMLX, ck_path, audio, args)
    result["rmvpe_student"] = bench_frontend("rmvpe", Q.OQRMVPEStudentMLX, WEIGHTS / "rmvpe_student_best.pt", audio, args)
    if not args.no_mvc:
        result["mvc_base_54k_speaker"] = bench_mvc(audio, args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
