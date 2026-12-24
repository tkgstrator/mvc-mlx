"""Export trained MVC PyTorch checkpoints (.pt / .pth) into standalone MLX-Swift .safetensors bundles.

End-users of the native macOS SwiftUI app (MVCStudio) need ZERO Python / PyTorch — they only
download the resulting `.safetensors` files directly via `models.json` and load them with
`MLX.loadArrays(url:)` in Pure Swift.

All weight-norm parametrizations, speaker embeddings (`emb_g[sid]`, `--g-vec-npy` override or `--emb-mode mean`),
Flow channel flips,
Polyphase ConvTranspose rearrangements, and MRF branch layouts are pre-folded in float64 here
so Swift runtime loading is instant (<50 ms) and bit-exact with Python MLX.

Usage:
  uv run --extra mlx python scripts/export_safetensors.py \
    --content .build/mvc-stage2-weights/content_student_v3_best.pt \
    --rmvpe   .build/mvc-stage2-weights/rmvpe_student_best.pt \
    --v6      .build/mvc-stage2-weights/mvc_v6_pureon_voice_48k_infer_fp16.pt \
    --out-dir /tmp/mvc-swift-weights

Every v6 tensor is validated (exact key set, shape, dtype, finiteness) against the f0G48k topology before saving;
``module.`` (DDP) and ``_orig_mod.`` (torch.compile) key prefixes are stripped when reading checkpoints.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from neon_vc import mvc_frontends_mlx as FE  # noqa: E402
from neon_vc import mvc_v6_safetensors as VS  # noqa: E402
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


def load_g_vector(path: Optional[Path]) -> Optional[np.ndarray]:
    """Load a ``[256]`` speaker vector override (``.npy``) as float64, validating shape and finiteness."""
    if path is None:
        return None
    g = np.load(str(path), allow_pickle=False)
    g = np.asarray(g, dtype=np.float64).reshape(-1) if np.asarray(g).size == V6.GIN else np.asarray(g)
    if g.shape != (V6.GIN,):
        raise ValueError(f"--g-vec-npy must hold exactly {V6.GIN} values, got shape {np.shape(g)}")
    if not np.all(np.isfinite(g)):
        raise ValueError("--g-vec-npy contains non-finite values")
    return g


def resolve_g_override(raw_sd: Dict[str, Any], *, emb_mode: str = "sid",
                       g_vec: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """``g_vec`` wins; ``emb_mode='mean'`` folds ``mean_g`` (mean of all ``emb_g`` rows); ``'sid'`` -> ``None``."""
    if g_vec is not None:
        return g_vec
    if emb_mode == "mean":
        emb = np.asarray(V6._to_np(raw_sd["emb_g.weight"]), np.float64)
        return emb.mean(axis=0)
    if emb_mode != "sid":
        raise ValueError(f"unknown emb_mode {emb_mode!r}")
    return None


def export_v6_vits48(
    ckpt_path: Path,
    out_path: Path,
    *,
    sid: int = 0,
    g_override: Optional[np.ndarray] = None,
    emb_mode: str = "sid",
    front_dtype: str = "float32",
    dec_dtype: str = "float16",
) -> Dict[str, Any]:
    """Fold ``emb_g[sid]`` (or ``g_override`` / ``mean_g``) and write a validated pre-folded ``.safetensors``."""
    raw_sd = V6.normalize_state_keys(V6.MVCV6Vits48MLX.load_state(ckpt_path))
    g = resolve_g_override(raw_sd, emb_mode=emb_mode, g_vec=g_override)
    # Stage-1 grouped conv + per-branch "sep" conv1d on the long stages keeps universal mlx-swift compatibility &
    # parity, while keeping exact polyphase ConvTranspose1d and exact noise_convs matmuls.
    params, src, info = V6.extract_params(raw_sd, sid=sid, g_override=g, front_dtype=front_dtype,
                                          dec_dtype=dec_dtype, mrf_modes=VS.EXPORT_MRF_MODES)
    info = {**info, "g_norm": float(np.linalg.norm(V6.resolve_speaker_vector(V6._to_np(raw_sd["emb_g.weight"]), sid, g))),
            "g_source": "override" if g is not None else f"sid={int(sid)}"}
    t = VS.flatten_v6_params(params, src)
    VS.validate_v6_tensors(t, VS.EXPORT_MRF_MODES, front_dtype=front_dtype, dec_dtype=dec_dtype)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_path), t)
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[export] MVCV6Vits48 (consumed={info['consumed']}, g={info['g_source']} |g|={info['g_norm']:.3f}, "
          f"front={front_dtype}, dec={dec_dtype}) -> {out_path} ({mb:.2f} MB, {len(t)} tensors)")
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description="Export MVC checkpoints to Pure Swift mlx-swift .safetensors")
    ap.add_argument("--content", type=Path, default=None)
    ap.add_argument("--rmvpe", type=Path, default=None)
    ap.add_argument("--v6", type=Path, action="append", default=[])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    ap.add_argument("--front-dtype", choices=("float16", "float32"), default="float32")
    ap.add_argument("--sid", type=int, default=0, help="emb_g row folded into the speaker biases (default 0)")
    ap.add_argument("--g-vec-npy", type=Path, default=None,
                    help="optional .npy with a 256-dim speaker vector (mean_g / medoid / anchor) overriding --sid")
    ap.add_argument("--emb-mode", choices=("sid", "mean"), default="sid",
                    help="'mean' folds mean_g = mean(emb_g rows); ignored when --g-vec-npy is given")
    ap.add_argument("--out-name", default=None, help="output filename for a single --v6 checkpoint")
    args = ap.parse_args()
    if args.out_name and len(args.v6) != 1:
        ap.error("--out-name requires exactly one --v6 checkpoint")
    g_vec = load_g_vector(args.g_vec_npy)

    if args.content:
        export_content_student(args.content, args.out_dir / "content_student_v3.safetensors", dtype=args.dtype)
    if args.rmvpe:
        export_rmvpe_student(args.rmvpe, args.out_dir / "rmvpe_student.safetensors", dtype=args.dtype)
    for v6p in args.v6:
        name = args.out_name or (v6p.stem.replace("_infer_fp16", "") + ".safetensors")
        export_v6_vits48(v6p, args.out_dir / name, sid=args.sid, g_override=g_vec, emb_mode=args.emb_mode,
                         front_dtype=args.front_dtype, dec_dtype=args.dtype)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
