"""Export trained MVC PyTorch checkpoints (.pt / .pth) into standalone MLX-Swift .safetensors bundles.

End-users of the native macOS SwiftUI app (MVCStudio) need ZERO Python / PyTorch — they only
download the resulting `.safetensors` files directly via `models.json` and load them with
`MLX.loadArrays(url:)` in Pure Swift.

All weight-norm parametrizations, speaker embeddings (`emb_g[sid]`), Flow channel flips,
Polyphase ConvTranspose rearrangements, and MRF branch layouts are pre-folded in float64 here
so Swift runtime loading is instant (<50 ms) and bit-exact with Python MLX.

Usage:
  uv run --extra mlx python scripts/export_safetensors.py \
    --content .build/mvc-stage2-weights/content_student_v3_best.pt \
    --rmvpe   .build/mvc-stage2-weights/rmvpe_student_best.pt \
    --v6      .build/mvc-stage2-weights/mvc_v6_pureon_voice_48k_infer_fp16.pt \
    --out-dir /tmp/mvc-swift-weights
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlx.core as mx  # noqa: E402
from neon_vc import mvc_frontends_mlx as FE  # noqa: E402
from neon_vc import mvc_v6_vits48_mlx as V6  # noqa: E402


def export_content_student(ckpt_path: Path, out_path: Path, dtype: str = "float16") -> None:
    model = FE.ContentStudentMLX.from_checkpoint(str(ckpt_path), dtype=dtype, compile_model=False)
    tensors: Dict[str, mx.array] = dict(model.p)
    tensors["meta.dim"] = mx.array([model.dim], dtype=mx.int32)
    tensors["meta.blocks"] = mx.array([model.blocks], dtype=mx.int32)
    tensors["meta.heads"] = mx.array([model.heads_n], dtype=mx.int32)
    tensors["meta.window"] = mx.array([model.window], dtype=mx.int32)
    tensors["meta.pos_kernel"] = mx.array([model.pos_kernel], dtype=mx.int32)
    tensors["meta.n_mels"] = mx.array([model.n_mels], dtype=mx.int32)
    tensors["meta.stem_conv2d"] = mx.array([1 if model.stem_type == "conv2d" else 0], dtype=mx.int32)
    tensors["meta.lookaheads_ms"] = mx.array(list(model.lookaheads_ms), dtype=mx.int32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_path), tensors)
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[export] ContentStudent ({model.stem_type}, {model.blocks} blk, {dtype}) -> {out_path} ({mb:.2f} MB, {len(tensors)} tensors)")


def export_rmvpe_student(ckpt_path: Path, out_path: Path, dtype: str = "float16") -> None:
    model = FE.RMVPEStudentMLX.from_checkpoint(str(ckpt_path), dtype=dtype, compile_model=False)
    tensors: Dict[str, mx.array] = dict(model.p)
    tensors["meta.width"] = mx.array([model.width], dtype=mx.int32)
    tensors["meta.blocks"] = mx.array([model.blocks], dtype=mx.int32)
    tensors["meta.kernel"] = mx.array([model.kernel], dtype=mx.int32)
    tensors["meta.dilations"] = mx.array(list(model.dilations), dtype=mx.int32)
    tensors["meta.lookaheads_ms"] = mx.array(list(model.lookaheads_ms), dtype=mx.int32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_path), tensors)
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[export] RMVPEStudent ({model.blocks} blk, {dtype}) -> {out_path} ({mb:.2f} MB, {len(tensors)} tensors)")


def export_v6_vits48(
    ckpt_path: Path,
    out_path: Path,
    *,
    sid: int = 0,
    front_dtype: str = "float32",
    dec_dtype: str = "float16",
) -> None:
    raw_sd = V6.MVCV6Vits48MLX.load_state(ckpt_path)
    # Use clean per-branch standard conv1d ("sep") across all 4 stages for universal mlx-swift compatibility & parity,
    # while keeping exact polyphase ConvTranspose1d and exact noise_convs matmuls!
    params, (src_w, src_b), info = V6.extract_params(
        raw_sd,
        sid=sid,
        front_dtype=front_dtype,
        dec_dtype=dec_dtype,
        mrf_modes=("i2c", "grouped", "sep", "sep"),
    )
    t: Dict[str, mx.array] = {}
    front: Dict[str, Any] = params["front"]
    t["front.emb_w"] = front["emb_w"]
    t["front.emb_b"] = front["emb_b"]
    t["front.pitch_emb"] = front["pitch_emb"]
    t["front.proj_w"] = front["proj_w"]
    t["front.proj_b"] = front["proj_b"]
    for i, ly in enumerate(front["layers"]):
        for k, v in ly.items():
            t[f"front.l{i}.{k}"] = v
    for fi, fl in enumerate(front["flows"]):
        t[f"flow.f{fi}.pre_w"] = fl["pre_w"]
        t[f"flow.f{fi}.pre_b"] = fl["pre_b"]
        t[f"flow.f{fi}.post_w"] = fl["post_w"]
        t[f"flow.f{fi}.post_b"] = fl["post_b"]
        for li in range(V6.FLOW_LAYERS):
            t[f"flow.f{fi}.in_w.{li}"] = fl["in_w"][li]
            t[f"flow.f{fi}.in_b.{li}"] = fl["in_b"][li]
            t[f"flow.f{fi}.rs_w.{li}"] = fl["rs_w"][li]
            t[f"flow.f{fi}.rs_b.{li}"] = fl["rs_b"][li]

    dec: Dict[str, Any] = params["dec"]
    t["dec.pre_w"] = dec["pre_w"]
    t["dec.pre_b"] = dec["pre_b"]
    t["dec.post_w"] = dec["post_w"]
    t["dec.src_lin"] = mx.array([src_w, src_b], dtype=mx.float32)

    mrf_mode_codes = []
    for si, st in enumerate(dec["stages"]):
        t[f"dec.s{si}.up_w"] = st["up_w"]
        t[f"dec.s{si}.up_b"] = st["up_b"]
        t[f"dec.s{si}.nz_w"] = st["nz_w"]
        t[f"dec.s{si}.nz_b"] = st["nz_b"]
        if "mrf" in st:
            mrf_mode_codes.append(1)  # grouped
            for di, ly in enumerate(st["mrf"]):
                t[f"dec.s{si}.mrf.d{di}.c1_w"] = ly["c1_w"]
                t[f"dec.s{si}.mrf.d{di}.c1_b"] = ly["c1_b"]
                t[f"dec.s{si}.mrf.d{di}.c2_w"] = ly["c2_w"]
                t[f"dec.s{si}.mrf.d{di}.c2_b"] = ly["c2_b"]
        else:
            is_i2c = st["rb"][0]["c1_w"][0].ndim == 2
            mrf_mode_codes.append(2 if is_i2c else 0)  # 2=i2c, 0=sep
            for bi, rb in enumerate(st["rb"]):
                for di in range(len(V6.RB_DILATIONS)):
                    t[f"dec.s{si}.rb{bi}.d{di}.c1_w"] = rb["c1_w"][di]
                    t[f"dec.s{si}.rb{bi}.d{di}.c1_b"] = rb["c1_b"][di]
                    t[f"dec.s{si}.rb{bi}.d{di}.c2_w"] = rb["c2_w"][di]
                    t[f"dec.s{si}.rb{bi}.d{di}.c2_b"] = rb["c2_b"][di]

    t["meta.mrf_modes"] = mx.array(mrf_mode_codes, dtype=mx.int32)
    t["meta.sr"] = mx.array([V6.SR_48K], dtype=mx.int32)
    t["meta.hop"] = mx.array([V6.HOP_48K], dtype=mx.int32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_path), t)
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[export] MVCV6Vits48 (consumed={info['consumed']}, front={front_dtype}, dec={dec_dtype}) -> {out_path} ({mb:.2f} MB, {len(t)} tensors)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Export MVC checkpoints to Pure Swift mlx-swift .safetensors")
    ap.add_argument("--content", type=Path, default=None)
    ap.add_argument("--rmvpe", type=Path, default=None)
    ap.add_argument("--v6", type=Path, action="append", default=[])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    ap.add_argument("--front-dtype", choices=("float16", "float32"), default="float32")
    ap.add_argument("--sid", type=int, default=0)
    args = ap.parse_args()

    if args.content:
        export_content_student(args.content, args.out_dir / "content_student_v3.safetensors", dtype=args.dtype)
    if args.rmvpe:
        export_rmvpe_student(args.rmvpe, args.out_dir / "rmvpe_student.safetensors", dtype=args.dtype)
    for v6p in args.v6:
        name = v6p.stem.replace("_infer_fp16", "") + ".safetensors"
        export_v6_vits48(v6p, args.out_dir / name, sid=args.sid, front_dtype=args.front_dtype, dec_dtype=args.dtype)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
