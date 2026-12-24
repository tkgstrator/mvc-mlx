"""Unified same-condition evaluator for MVC v6 48 kHz base models (design v2 §5): old vs new base, any z_scale / mode.

Synthesis always runs through the Python MLX runtime (``neon_vc.mvc_v6_vits48_mlx``), from either a PyTorch checkpoint
(``.pt`` / ``.pth``, folded with ``--sid`` / ``--g-vec-npy``) or an exported pre-folded ``.safetensors``. Frontends are the
causal PyTorch students (full-utterance causal == Swift streaming, see the student parity tests) + an exact port of the
Swift ``OnlinePitchTracker``.

Modes: ``offline`` (Swift ``convertOfflineLocked``: content 40 ms head, pitch 20 ms head, exact ``3 * N16`` output) and
the Swift presets ``ms80`` / ``ms100`` / ``ms120`` / ``ms200`` / ``ms300`` run through an engine-equivalent streaming
harness (``neon_vc.base48k_stream``: F*160-sample chunks, delay-compensated noise gate (``--gate-db``, ``--no-gate``),
frontend ``step`` / ``flush``, pending-frame drain, ``MVCV6Vits48MLX.step`` ContPhase, exact final length). 48 kHz
inputs are evaluated with sinc AND exact Swift linear 48k->16k decimation (``--resamplers``).

Gate mode (default): UTMOS, ContentVec and WavLM-SV must all be requested and initialise, ``--target-ref-dir`` must hold
WAVs, and every clip must produce every required metric -- otherwise the run fails. ``--allow-missing-scorers`` (synthetic
smoke tests only) downgrades this to warnings. Results / listening files are keyed by a unique sanitised relative path.

  uv run --extra mlx --extra train python scripts/eval_base48k.py \\
    --model old=/w/mvc_v6_base_48k.safetensors --model new=/w/mvc_v6_base_jp_48k.safetensors \\
    --content-ckpt content_student_v3_best.pt --rmvpe-ckpt rmvpe_student_best.pt \\
    --inputs eval_inputs/ --z-scales 0.35 0.66666 --modes offline ms200 ms120 ms80 --out-dir /tmp/eval
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neon_vc import base48k_metrics as M  # noqa: E402
from neon_vc import base48k_stream as ST  # noqa: E402

PRESETS: Dict[str, Tuple[int, int, int]] = {n: (f, la, lg) for n, f, la, lg in ST.preset_table()}
REQUIRED_SCORERS = ("utmos", "wavlm_emb", "contentvec")
GATE_METRICS = ("utmos", "content_cos_contentvec", "sim_source", "sim_target", "sfm_3_10k", "comb50_db")


class GateError(RuntimeError):
    pass


# --------------------------------------------------------------------------------------------- loading


def load_synth(path: Path, sid: int = 0, g_vec: Optional[np.ndarray] = None, **kw):
    from neon_vc import mvc_v6_safetensors as VS
    from neon_vc import mvc_v6_vits48_mlx as V6

    if path.suffix == ".safetensors":
        if g_vec is not None:
            raise ValueError("--g-vec-npy cannot re-fold an already pre-folded .safetensors")
        return VS.load_v6_safetensors(str(path), **kw)
    return V6.MVCV6Vits48MLX.from_checkpoint(path, sid=sid, g_override=g_vec, **kw)


class Frontends:
    def __init__(self, content_ckpt: Path, rmvpe_ckpt: Path, device: str = "cpu"):
        import torch

        from neon_vc.mvc_content_student import ContentStudent
        from neon_vc.mvc_rmvpe_student import RMVPEStudent

        self.torch, self.dev = torch, device
        self.c = ContentStudent.from_checkpoint(str(content_ckpt), device=device).eval()
        self.p = RMVPEStudent.from_checkpoint(str(rmvpe_ckpt), device=device).eval()

    def __call__(self, w16: np.ndarray) -> Dict[str, np.ndarray]:
        t = self.torch
        with t.no_grad():
            x = t.from_numpy(np.asarray(w16, np.float32))[None].to(self.dev)
            feats = {ms: v[0].float().cpu().numpy() for ms, v in self.c.forward_all(x).items()}
            _, hz, uv, conf = self.p.analyze(x, lookahead_ms=20, use_uv_head=True, fill_unvoiced=False)
        T = min(len(hz[0]), *(len(v) for v in feats.values()))
        return {"ph": {ms: v[:T] for ms, v in feats.items()}, "hz": hz[0, :T].cpu().numpy(),
                "uv": uv[0, :T].cpu().numpy(), "conf": conf[0, :T].cpu().numpy()}

    def stream(self, content_la_ms: int, pitch_la_ms: int = 20) -> ST.TorchStreamFrontends:
        return ST.TorchStreamFrontends(self.c, self.p, content_la_ms, pitch_la_ms, self.dev)

    def offline(self, w16: np.ndarray):
        fe = self(w16)
        return fe["hz"], fe["uv"], fe["conf"], fe["ph"][40]


def to16(x: np.ndarray, sr: int, mode: str) -> np.ndarray:
    from neon_vc.base48k_audio import resample_linear_swift

    if sr == 16000:
        return np.asarray(x, np.float32)
    if mode == "linear":
        return resample_linear_swift(x, sr, 16000)
    from scipy.signal import resample_poly

    g = math.gcd(int(sr), 16000)
    return resample_poly(np.asarray(x, np.float64), 16000 // g, int(sr) // g).astype(np.float32)


# --------------------------------------------------------------------------------------------- synthesis


def synthesize(v6, fe: "Frontends", w16: np.ndarray, mode: str, z_scale: float, target_hz: float,
               gate: Optional[ST.GateConfig]) -> np.ndarray:
    """Engine-equivalent conversion of one 16 kHz input -> exactly ``3 * len(w16)`` 48 kHz samples."""
    tracker = M.OnlinePitchTracker(target_hz)
    if mode == "offline":
        return ST.engine_offline(v6, fe.offline, tracker, w16, z_scale)
    F_, la, L = PRESETS[mode]
    return ST.engine_stream(v6, fe.stream(la), tracker, w16, F_, L, z_scale, gate)


# --------------------------------------------------------------------------------------------- optional scorers


def make_scorers(args, strict: bool) -> Dict[str, Callable]:
    """Requested scorers; ``strict`` (gate mode) raises :class:`GateError` on any initialisation failure."""
    sc: Dict[str, Callable] = {}
    errors = []
    import torch

    if args.utmos:
        try:
            mdl = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval()
            sc["utmos"] = lambda w16: float(mdl(torch.from_numpy(w16)[None], 16000).item())
        except Exception as e:  # noqa: BLE001
            errors.append(f"UTMOS unavailable: {e}")
    if args.wavlm_sv:
        try:
            from transformers import AutoFeatureExtractor, WavLMForXVector

            fx = AutoFeatureExtractor.from_pretrained(args.wavlm_sv)
            sv = WavLMForXVector.from_pretrained(args.wavlm_sv).eval()

            def emb(w16):
                with torch.no_grad():
                    e = sv(**fx(w16, sampling_rate=16000, return_tensors="pt")).embeddings[0]
                return (e / e.norm()).numpy()
            sc["wavlm_emb"] = emb
        except Exception as e:  # noqa: BLE001
            errors.append(f"WavLM-SV unavailable: {e}")
    if args.contentvec_path:
        try:
            from transformers import HubertModel

            hb = HubertModel.from_pretrained(str(args.contentvec_path), local_files_only=True).eval()

            def cv(w16):
                with torch.no_grad():
                    return hb(torch.from_numpy(w16)[None]).last_hidden_state[0].numpy()
            sc["contentvec"] = cv
        except Exception as e:  # noqa: BLE001
            errors.append(f"ContentVec unavailable: {e}")
    if strict and not errors and sorted(sc) != sorted(REQUIRED_SCORERS):
        errors.append(f"scorers {sorted(set(REQUIRED_SCORERS) - set(sc))} not initialised")
    for e in errors:
        if strict:
            raise GateError(f"gate mode: {e}")
        print(f"[warn] {e}")
    return sc


def clip_inventory(inputs: Sequence[Path]) -> List[Tuple[Path, str]]:
    """``[(path, key)]`` with a unique key = relative path without suffix (``spkA/001``); collisions across input roots
    are prefixed with the input index. Never the bare stem (``001.wav`` exists in many speaker dirs)."""
    out, seen = [], set()
    for i, d in enumerate(inputs):
        paths = [d] if d.is_file() else sorted(d.rglob("*.wav"))
        for p in paths:
            rel = Path(p.name) if d.is_file() else p.relative_to(d)
            key = rel.with_suffix("").as_posix()
            if key in seen:
                key = f"in{i}/{key}"
            if key in seen:
                raise GateError(f"non-unique clip key {key!r}")
            seen.add(key)
            out.append((p, key))
    return out


def safe_name(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", key.replace("/", "__"))


def natural_metrics(x48: np.ndarray, voiced: Optional[np.ndarray] = None) -> Dict[str, float]:
    return {"sfm_3_10k": M.sfm_3_10k(x48, voiced), "comb50_db": M.comb50_db(x48, voiced=voiced), **M.hf_metrics(x48)}


def score(y48: np.ndarray, src16: np.ndarray, src_fe: Dict, uv: np.ndarray, fe_fn: Frontends, sc: Dict,
          tgt_emb: Optional[np.ndarray]) -> Dict[str, float]:
    y16 = to16(y48, 48000, "sinc")
    m: Dict[str, float] = {"sfm_3_10k": M.sfm_3_10k(y48, uv), "comb50_db": M.comb50_db(y48, voiced=uv),
                           **M.hf_metrics(y48)}
    m["content_cos_student"] = M.lag_aligned_cos(fe_fn(y16)["ph"][40], src_fe["ph"][40])
    if "contentvec" in sc:
        m["content_cos_contentvec"] = M.lag_aligned_cos(sc["contentvec"](y16), sc["contentvec"](src16))
    if "utmos" in sc:
        m["utmos"] = sc["utmos"](y16)
    if "wavlm_emb" in sc:
        e = sc["wavlm_emb"](y16)
        m["sim_source"] = float(e @ sc["wavlm_emb"](src16))
        if tgt_emb is not None:
            m["sim_target"] = float(e @ tgt_emb)
            m["sim_target_minus_source"] = m["sim_target"] - m["sim_source"]
    return m


# --------------------------------------------------------------------------------------------- main


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="NAME=PATH (.pt/.pth/.safetensors); first = baseline")
    ap.add_argument("--sid", type=int, default=0)
    ap.add_argument("--g-vec-npy", type=Path, default=None)
    ap.add_argument("--content-ckpt", type=Path, required=True)
    ap.add_argument("--rmvpe-ckpt", type=Path, required=True)
    ap.add_argument("--inputs", nargs="+", type=Path, required=True)
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--target-ref-dir", type=Path, default=None, help="target-speaker reference clips (Sim_target)")
    ap.add_argument("--modes", nargs="+", default=["offline", "ms200", "ms120", "ms80"])
    ap.add_argument("--z-scales", "--z-scale", dest="z_scales", nargs="+", type=float, default=[0.35, 0.66666],
                    help="latent noise scale(s); 0.35 = shipped Swift default, 0.66666 = training / legacy parity")
    ap.add_argument("--resamplers", nargs="+", default=["sinc", "linear"], choices=("sinc", "linear"))
    ap.add_argument("--target-hz", type=float, default=285.0)
    ap.add_argument("--gate-db", type=float, default=-60.0, help="streaming noise gate threshold (MVCEngine default)")
    ap.add_argument("--gate-hangover-ms", type=int, default=240)
    ap.add_argument("--no-gate", action="store_true", help="disable the streaming noise gate")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--noise-seed", type=int, default=1234)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--utmos", action="store_true")
    ap.add_argument("--wavlm-sv", default=None, help="e.g. microsoft/wavlm-base-plus-sv (evaluation only)")
    ap.add_argument("--contentvec-path", type=Path, default=None)
    ap.add_argument("--gate-mode", dest="gate_mode", action="store_true", default=True,
                    help="fail-closed ship-gate evaluation (default)")
    ap.add_argument("--allow-missing-scorers", action="store_true",
                    help="SYNTHETIC SMOKE TESTS ONLY: missing scorers / target refs / metrics become warnings")
    ap.add_argument("--no-wavs", action="store_true")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.allow_missing_scorers:
        args.gate_mode = False
    return args


def check_gate_preconditions(args) -> List[Path]:
    """Gate mode: every scorer requested and a non-empty target-reference dir. Returns the reference inventory."""
    if args.gate_mode:
        missing = [flag for flag, v in (("--utmos", args.utmos), ("--wavlm-sv", args.wavlm_sv),
                                        ("--contentvec-path", args.contentvec_path)) if not v]
        if missing:
            raise GateError(f"gate mode requires {missing} (or --allow-missing-scorers for smoke tests)")
    refs = sorted(args.target_ref_dir.rglob("*.wav")) if args.target_ref_dir and args.target_ref_dir.is_dir() else []
    if args.gate_mode and not refs:
        raise GateError(f"gate mode: --target-ref-dir {args.target_ref_dir} is missing or holds no .wav files")
    return refs


def check_gate_results(per: Mapping, models: Sequence[str], keys: Sequence[str]) -> None:
    """Every condition x model has every clip, and every required metric is finite."""
    for cond, by_model in per.items():
        for name in models:
            got = by_model.get(name, {})
            if sorted(got) != sorted(keys):
                raise GateError(f"gate mode: {cond}/{name} has {len(got)} clips, expected {len(keys)}")
            for k, met in got.items():
                bad = [m for m in GATE_METRICS if not np.isfinite(met.get(m, np.nan))]
                if bad:
                    raise GateError(f"gate mode: {cond}/{name}/{k} missing metrics {bad}")


def main(argv=None) -> int:
    import soundfile as sf

    args = parse_args(argv)
    for m in args.modes:
        if m != "offline" and m not in PRESETS:
            raise SystemExit(f"unknown mode {m!r}")
    try:
        refs = check_gate_preconditions(args)
        inventory = clip_inventory(args.inputs)
    except GateError as e:
        raise SystemExit(str(e)) from e
    inventory = inventory[: args.max_clips] if args.max_clips else inventory
    if not inventory:
        raise SystemExit("no input clips")
    try:
        sc = make_scorers(args, strict=args.gate_mode)
    except GateError as e:
        raise SystemExit(str(e)) from e
    g_vec = np.load(args.g_vec_npy).astype(np.float64).reshape(-1) if args.g_vec_npy else None
    models = {}
    for spec in args.model:
        name, path = spec.split("=", 1)
        models[name] = load_synth(Path(path), args.sid, g_vec, dtype=args.dtype, noise_seed=args.noise_seed)
    fe = Frontends(args.content_ckpt, args.rmvpe_ckpt, args.device)
    gate = None if args.no_gate else ST.GateConfig(args.gate_db, args.gate_hangover_ms)
    tgt_emb, target_ref = None, {}
    if refs:
        nat = []
        es = []
        for p in refs:
            x, sr = sf.read(str(p), dtype="float32", always_2d=True)
            x = x.mean(1)
            nat.append(natural_metrics(x if sr == 48000 else _to48(x, sr)))
            if "wavlm_emb" in sc:
                es.append(sc["wavlm_emb"](to16(x, sr, "sinc")))
        target_ref = {k: _nanmean([d[k] for d in nat]) for k in nat[0]}
        target_ref["n"] = len(refs)
        if es:
            tgt_emb = np.mean(es, 0) / np.linalg.norm(np.mean(es, 0))
    per: Dict[str, Dict[str, Dict[str, Dict]]] = {}
    natural: Dict[str, Dict[str, float]] = {}
    for clip, key in inventory:
        x, sr = sf.read(str(clip), dtype="float32", always_2d=True)
        x = x.mean(1)
        for rs in (args.resamplers if sr == 48000 else ["native16" if sr == 16000 else "sinc"]):
            w16 = to16(x, sr, rs)
            src = fe(w16)
            uv = (src["uv"] > 0.5).astype(np.float32)
            if key not in natural:
                natural[key] = natural_metrics(x if sr == 48000 else _to48(x, sr), uv)
            for zs in args.z_scales:
                for mode in args.modes:
                    cond = f"{mode}_z{zs:g}_{rs}"
                    for name, v6 in models.items():
                        y = synthesize(v6, fe, w16, mode, zs, args.target_hz, gate)
                        met = score(y, w16, src, uv, fe, sc, tgt_emb)
                        per.setdefault(cond, {}).setdefault(name, {})[key] = met
                        if not args.no_wavs:
                            od = args.out_dir / "listening" / cond / name
                            od.mkdir(parents=True, exist_ok=True)
                            sf.write(od / f"{safe_name(key)}.wav", np.clip(y, -1, 1), 48000, subtype="PCM_16")
                    print(f"[eval] {key} {cond} done", flush=True)
    if args.gate_mode:
        try:
            check_gate_results(per, list(models), [k for _, k in inventory])
        except GateError as e:
            raise SystemExit(str(e)) from e
    report = {"args": {k: str(v) for k, v in vars(args).items()}, "gate_mode": bool(args.gate_mode),
              "scorers": sorted(sc), "reference": {"source_natural": natural,
                                                    "source_natural_mean": _mean_dict(natural.values()),
                                                    "target_ref": target_ref},
              "conditions": {}}
    base = next(iter(models))
    for cond, by_model in per.items():
        agg = {name: _mean_dict(clips_m.values()) for name, clips_m in by_model.items()}
        deltas = {}
        for name in by_model:
            if name == base:
                continue
            common = sorted(set(by_model[name]) & set(by_model[base]))
            keys = sorted({k for c in common for k in by_model[name][c]})
            deltas[f"{name}-vs-{base}"] = {k: M.paired_delta([by_model[name][c].get(k, np.nan) for c in common],
                                                             [by_model[base][c].get(k, np.nan) for c in common],
                                                             metric=k)
                                           for k in keys}
        report["conditions"][cond] = {"mean": agg, "paired": deltas, "per_clip": by_model}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"[eval] wrote {args.out_dir / 'report.json'}")
    return 0


def _mean_dict(ds) -> Dict[str, float]:
    ds = list(ds)
    keys = sorted({k for d in ds for k in d})
    return {k: _nanmean([d.get(k, np.nan) for d in ds]) for k in keys}


def _nanmean(v) -> float:
    a = np.asarray(v, np.float64)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else float("nan")


def _to48(x: np.ndarray, sr: int) -> np.ndarray:
    from scipy.signal import resample_poly

    g = math.gcd(int(sr), 48000)
    return resample_poly(np.asarray(x, np.float64), 48000 // g, int(sr) // g).astype(np.float32)


if __name__ == "__main__":
    raise SystemExit(main())
