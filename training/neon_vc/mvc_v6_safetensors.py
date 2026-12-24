"""Pre-folded MVC v6 ``.safetensors`` schema: flatten / validate / parse back.

The exported tensor schema (consumed by Pure Swift ``MVCV6Vits48MLX``) is::

    front.{emb_w, emb_b, pitch_emb, proj_w, proj_b}, front.l{i}.{qkv_w, ..., ln2_b}
    flow.f{fi}.{pre_w, pre_b, post_w, post_b, in_w.{li}, in_b.{li}, rs_w.{li}, rs_b.{li}}
    dec.{pre_w, pre_b, post_w, src_lin}, dec.s{si}.{up_w, up_b, nz_w, nz_b}
    dec.s{si}.mrf.d{di}.{c1_w, c1_b, c2_w, c2_b}            (grouped stages, meta code 1)
    dec.s{si}.rb{bi}.d{di}.{c1_w, c1_b, c2_w, c2_b}         (i2c = code 2, sep = code 0)
    meta.{mrf_modes, sr, hop}

:func:`expected_v6_specs` derives every key's exact shape and dtype from the ``f0G48k`` topology so the exporter can
fail loudly before writing anything; :func:`prefolded_from_tensors` inverts :func:`flatten_v6_params` so evaluation can
run exported files through the Python MLX runtime.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np

from neon_vc import mvc_v6_vits48_mlx as V6

MRF_CODES = {"sep": 0, "grouped": 1, "i2c": 2}
MRF_NAMES = {v: k for k, v in MRF_CODES.items()}
EXPORT_MRF_MODES: Tuple[str, ...] = ("i2c", "grouped", "sep", "sep")


def flatten_v6_params(params: Mapping[str, Any], src_lin: Tuple[float, float]) -> Dict[str, Any]:
    """``extract_params`` output -> flat ``{key: mx.array}`` dict in the exported schema."""
    mx = V6.mx
    t: Dict[str, Any] = {}
    front = params["front"]
    for k in ("emb_w", "emb_b", "pitch_emb", "proj_w", "proj_b"):
        t[f"front.{k}"] = front[k]
    for i, ly in enumerate(front["layers"]):
        for k, v in ly.items():
            t[f"front.l{i}.{k}"] = v
    for fi, fl in enumerate(front["flows"]):
        for k in ("pre_w", "pre_b", "post_w", "post_b"):
            t[f"flow.f{fi}.{k}"] = fl[k]
        for li in range(V6.FLOW_LAYERS):
            for k in ("in_w", "in_b", "rs_w", "rs_b"):
                t[f"flow.f{fi}.{k}.{li}"] = fl[k][li]
    dec = params["dec"]
    t["dec.pre_w"], t["dec.pre_b"], t["dec.post_w"] = dec["pre_w"], dec["pre_b"], dec["post_w"]
    t["dec.src_lin"] = mx.array([float(src_lin[0]), float(src_lin[1])], dtype=mx.float32)
    codes = []
    for si, st in enumerate(dec["stages"]):
        for k in ("up_w", "up_b", "nz_w", "nz_b"):
            t[f"dec.s{si}.{k}"] = st[k]
        if "mrf" in st:
            codes.append(MRF_CODES["grouped"])
            for di, ly in enumerate(st["mrf"]):
                for k in ("c1_w", "c1_b", "c2_w", "c2_b"):
                    t[f"dec.s{si}.mrf.d{di}.{k}"] = ly[k]
        else:
            codes.append(MRF_CODES["i2c"] if st["rb"][0]["c1_w"][0].ndim == 2 else MRF_CODES["sep"])
            for bi, rb in enumerate(st["rb"]):
                for di in range(len(V6.RB_DILATIONS)):
                    for k in ("c1_w", "c1_b", "c2_w", "c2_b"):
                        t[f"dec.s{si}.rb{bi}.d{di}.{k}"] = rb[k][di]
    t["meta.mrf_modes"] = mx.array(codes, dtype=mx.int32)
    t["meta.sr"] = mx.array([V6.SR_48K], dtype=mx.int32)
    t["meta.hop"] = mx.array([V6.HOP_48K], dtype=mx.int32)
    return t


def expected_v6_specs(mrf_modes: Sequence[str] = EXPORT_MRF_MODES, front_dtype: str = "float32",
                      dec_dtype: str = "float16") -> Dict[str, Tuple[Tuple[int, ...], str]]:
    """``{key: (shape, dtype_name)}`` for every tensor of an exported v6 file (and nothing else)."""
    H, F, E, K = V6.HIDDEN, V6.FILTER, V6.EMB_DIM, V6.ENC_KERNEL
    rel = 2 * V6.WINDOW + 1
    kc = H // V6.N_HEADS
    fd, dd = front_dtype, dec_dtype
    s: Dict[str, Tuple[Tuple[int, ...], str]] = {
        "front.emb_w": ((E, H), fd), "front.emb_b": ((H,), fd), "front.pitch_emb": ((256, H), fd),
        "front.proj_w": ((H, 2 * V6.INTER), fd), "front.proj_b": ((2 * V6.INTER,), fd),
    }
    for i in range(V6.N_LAYERS):
        p = f"front.l{i}."
        s.update({p + "qkv_w": ((H, 3 * H), fd), p + "qkv_b": ((3 * H,), fd), p + "o_w": ((H, H), fd),
                  p + "o_b": ((H,), fd), p + "rel_k": ((rel, kc), fd), p + "rel_v": ((rel, kc), fd),
                  p + "ln1_g": ((H,), fd), p + "ln1_b": ((H,), fd), p + "f1_w": ((K * H, F), fd),
                  p + "f1_b": ((F,), fd), p + "f2_w": ((K * F, H), fd), p + "f2_b": ((H,), fd),
                  p + "ln2_g": ((H,), fd), p + "ln2_b": ((H,), fd)})
    half = V6.INTER // 2
    for fi in range(V6.N_FLOWS):
        p = f"flow.f{fi}."
        s.update({p + "pre_w": ((half, H), fd), p + "pre_b": ((H,), fd), p + "post_w": ((H, half), fd),
                  p + "post_b": ((half,), fd)})
        for li in range(V6.FLOW_LAYERS):
            rs = 2 * H if li < V6.FLOW_LAYERS - 1 else H
            s.update({f"{p}in_w.{li}": ((V6.FLOW_KERNEL * H, 2 * H), fd), f"{p}in_b.{li}": ((2 * H,), fd),
                      f"{p}rs_w.{li}": ((H, rs), fd), f"{p}rs_b.{li}": ((rs,), fd)})
    c0 = V6.UP_INIT
    s.update({"dec.pre_w": ((7 * V6.INTER, c0), dd), "dec.pre_b": ((c0,), dd), "dec.src_lin": ((2,), "float32")})
    kmax, nb = max(V6.RB_KERNELS), len(V6.RB_KERNELS)
    for si, (u, k) in enumerate(zip(V6.UPS, V6.UP_KERNELS)):
        cin, cout = c0 // (2 ** si), c0 // (2 ** (si + 1))
        ns = V6.NOISE_STRIDES[si]
        p = f"dec.s{si}."
        s.update({p + "up_w": ((cin, k * cout), dd), p + "up_b": ((cout,), dd),
                  p + "nz_w": ((2 * ns, cout) if ns > 1 else (cout,), dd), p + "nz_b": ((cout,), dd)})
        mode = mrf_modes[si]
        for di in range(len(V6.RB_DILATIONS)):
            if mode == "grouped":
                q = f"{p}mrf.d{di}."
                for c in ("c1", "c2"):
                    s.update({q + f"{c}_w": ((nb * cout, kmax, cout), dd), q + f"{c}_b": ((nb * cout,), dd)})
                continue
            for bi, rk in enumerate(V6.RB_KERNELS):
                q = f"{p}rb{bi}.d{di}."
                shape = (rk * cout, cout) if mode == "i2c" else (cout, rk, cout)
                for c in ("c1", "c2"):
                    s.update({q + f"{c}_w": (shape, dd), q + f"{c}_b": ((cout,), dd)})
    c_last = c0 // (2 ** len(V6.UPS))
    s["dec.post_w"] = ((1, 7, c_last), "float32")
    s["meta.mrf_modes"] = ((len(V6.UPS),), "int32")
    s["meta.sr"] = ((1,), "int32")
    s["meta.hop"] = ((1,), "int32")
    return s


def _dtype_name(a: Any) -> str:
    return str(a.dtype).replace("mlx.core.", "")


def validate_v6_tensors(t: Mapping[str, Any], mrf_modes: Sequence[str] = EXPORT_MRF_MODES,
                        front_dtype: str = "float32", dec_dtype: str = "float16") -> None:
    """Raise ``ValueError`` listing every missing / extra / mis-shaped / mis-typed / non-finite tensor."""
    spec = expected_v6_specs(mrf_modes, front_dtype, dec_dtype)
    errs = [f"missing {k}" for k in sorted(set(spec) - set(t))]
    errs += [f"unexpected {k}" for k in sorted(set(t) - set(spec))]
    for k in sorted(set(spec) & set(t)):
        shape, dt = spec[k]
        a = t[k]
        if tuple(a.shape) != shape:
            errs.append(f"{k}: shape {tuple(a.shape)} != {shape}")
        if _dtype_name(a) != dt:
            errs.append(f"{k}: dtype {_dtype_name(a)} != {dt}")
        elif dt.startswith(("float", "bfloat")) and not bool(np.all(np.isfinite(np.asarray(a.astype(V6.mx.float32))))):
            errs.append(f"{k}: non-finite values")
    if "meta.mrf_modes" in t:
        codes = [int(c) for c in np.asarray(t["meta.mrf_modes"]).reshape(-1)]
        want = [MRF_CODES[m] for m in mrf_modes]
        if codes != want:
            errs.append(f"meta.mrf_modes {codes} != {want}")
    if errs:
        raise ValueError(f"{len(errs)} v6 safetensors schema violations: " + "; ".join(errs[:12])
                         + (" ..." if len(errs) > 12 else ""))


def prefolded_from_tensors(t: Mapping[str, Any]) -> Tuple[dict, Tuple[float, float], Tuple[str, ...]]:
    """Inverse of :func:`flatten_v6_params` -> ``(params, src_lin, mrf_modes)`` for ``MVCV6Vits48MLX(prefolded=...)``."""
    if "meta.lora_rank" in t:
        raise ValueError("LoRA adapter files must be merged onto their base before evaluation")
    modes = tuple(MRF_NAMES[int(c)] for c in np.asarray(t["meta.mrf_modes"]).reshape(-1))
    front: Dict[str, Any] = {k: t[f"front.{k}"] for k in ("emb_w", "emb_b", "pitch_emb", "proj_w", "proj_b")}
    layer_keys = ("qkv_w", "qkv_b", "o_w", "o_b", "rel_k", "rel_v", "ln1_g", "ln1_b", "f1_w", "f1_b", "f2_w", "f2_b",
                  "ln2_g", "ln2_b")
    front["layers"] = [{k: t[f"front.l{i}.{k}"] for k in layer_keys} for i in range(V6.N_LAYERS)]
    flows = []
    for fi in range(V6.N_FLOWS):
        fl = {k: t[f"flow.f{fi}.{k}"] for k in ("pre_w", "pre_b", "post_w", "post_b")}
        for k in ("in_w", "in_b", "rs_w", "rs_b"):
            fl[k] = [t[f"flow.f{fi}.{k}.{li}"] for li in range(V6.FLOW_LAYERS)]
        flows.append(fl)
    front["flows"] = flows
    dec: Dict[str, Any] = {"pre_w": t["dec.pre_w"], "pre_b": t["dec.pre_b"], "post_w": t["dec.post_w"]}
    stages = []
    nd = len(V6.RB_DILATIONS)
    for si, mode in enumerate(modes):
        st = {k: t[f"dec.s{si}.{k}"] for k in ("up_w", "up_b", "nz_w", "nz_b")}
        if mode == "grouped":
            st["mrf"] = [{k: t[f"dec.s{si}.mrf.d{di}.{k}"] for k in ("c1_w", "c1_b", "c2_w", "c2_b")}
                         for di in range(nd)]
        else:
            st["rb"] = [{k: [t[f"dec.s{si}.rb{bi}.d{di}.{k}"] for di in range(nd)]
                         for k in ("c1_w", "c1_b", "c2_w", "c2_b")} for bi in range(len(V6.RB_KERNELS))]
        stages.append(st)
    dec["stages"] = stages
    src = np.asarray(t["dec.src_lin"].astype(V6.mx.float32)).reshape(-1)
    return {"front": front, "dec": dec}, (float(src[0]), float(src[1])), modes


def load_v6_safetensors(path: str, **kwargs) -> "V6.MVCV6Vits48MLX":
    """Build an ``MVCV6Vits48MLX`` runtime from an exported pre-folded ``.safetensors`` file."""
    t = V6.mx.load(str(path))
    params, src, modes = prefolded_from_tensors(t)
    front_dt = str(params["front"]["emb_w"].dtype).replace("mlx.core.", "")
    dec_dt = str(params["dec"]["pre_w"].dtype).replace("mlx.core.", "")
    kwargs.setdefault("dtype", dec_dt)
    kwargs.setdefault("front_dtype", front_dt)
    return V6.MVCV6Vits48MLX(None, prefolded=(params, src), mrf_modes=modes, **kwargs)
