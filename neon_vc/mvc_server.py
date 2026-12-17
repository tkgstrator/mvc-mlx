"""Low-overhead local HTTP/1.1 keep-alive server for MVC Stage 3.5 Apple Silicon MLX.

Designed to be called directly by a macOS AVAudioEngine client at 20 ms chunk cadence:
  GET  /health               -> JSON status (JSON status)
  GET  /status               -> JSON status (latency mode, active voice, compute ms, voices)
  POST /config               -> JSON patch (latency_mode_ms, pitch_semitones, bypass, noise_gate_db, knn_ratio, voice)
  POST /switch_voice         -> JSON {"voice": "<name>"} (3 us zero-copy LoRA swap)
  POST /reset                -> resets streaming FIFOs and pitch tracker
  POST /convert_chunk        -> raw 16 kHz mono PCM (format=f32|pcm16) -> raw 24 kHz mono PCM + X-Compute-Ms
  POST /convert_wav          -> WAV file bytes -> 24 kHz PCM16 WAV bytes (chunked true streaming)

Usage:
  /opt/homebrew/bin/uv run --no-project --with mlx --with torch --with numpy --with soundfile \
    python -m neon_vc.mvc_server --port 18892
"""
from __future__ import annotations

import argparse
import io
import json
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import numpy as np

from neon_vc.mvc_streaming_mlx import (
    IN_SR,
    LATENCY_PRESETS,
    MVCRealtimePipelineMLX,
    MVCStreamingConfig,
    OUT_SR,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_WEIGHTS_DIR = REPO_ROOT / ".build" / "mvc-stage2-weights"


def discover_default_weights(weights_dir: str | Path = DEFAULT_WEIGHTS_DIR, tier: str = "small") -> Dict[str, Any]:
    """Locate Small (24 kHz Stage 3.5) or Large (48 kHz v4) checkpoints and voice adapters in ``weights_dir``."""
    wdir = Path(weights_dir)
    if not wdir.exists():
        raise FileNotFoundError(f"MVC weights directory not found: {wdir}")

    base = None
    large_family = None
    if tier == "large":
        for family, patterns in (
            ("mvc_v6", ("mvc_v6_pureon*_infer_fp16.pt", "mvc_v6_hybrid*_infer_fp16.pt", "mvc_v6*_infer_fp16.pt", "mvc_v6*.pt", "f0G48k.pth")),
            ("nsfhifi48", ("mvc_nsfhifi48*_infer_fp16.pt", "mvc_nsfhifi48*.pt")),
            ("wavehax48", ("mvc_wavehax48*_infer_fp16.pt", "mvc_wavehax48*.pt")),
            ("large48", ("mvc_large48*_infer_fp16.pt", "mvc_large48*.pt")),
        ):
            cands = []
            for pat in patterns:
                for p in sorted(wdir.glob(pat), reverse=True):
                    if p not in cands:
                        cands.append(p)
            if cands:
                base = cands[0]
                large_family = family
                break
    if base is None:
        for name in ("mvc_base_60k_infer_fp16.pt", "mvc_base_54k_infer_fp16.pt"):
            cand = wdir / name
            if cand.exists():
                base = cand
                break
    if base is None:
        raise FileNotFoundError(f"No MVCBaseNet checkpoint found in {wdir} for tier={tier!r}")

    content = None
    for name in ("content_student_v3_best.pt", "content_student_v2_best.pt"):
        cand = wdir / name
        if cand.exists():
            content = cand
            break
    if content is None:
        raise FileNotFoundError(f"No ContentStudent checkpoint found in {wdir}")

    rmvpe = wdir / "rmvpe_student_best.pt"
    if not rmvpe.exists():
        raise FileNotFoundError(f"RMVPEStudent checkpoint not found: {rmvpe}")

    voices: Dict[str, Path] = {}
    default_voice: Optional[str] = None
    if tier == "large" and large_family == "mvc_v6":
        for p in sorted(wdir.glob("mvc_v6*_infer_fp16.pt")):
            stem = p.stem.replace("mvc_v6_", "").replace("_48k_infer_fp16", "").replace("_infer_fp16", "")
            voices[stem] = p
            if p == base:
                default_voice = stem
        if default_voice is None and voices:
            default_voice = next(iter(voices))
    elif tier == "large" and large_family is not None:
        fam_tag = large_family
        for p in sorted(wdir.glob(f"*{fam_tag}*.pt")):
            if p == base or "step" in p.stem or p.stem.startswith("mvc_"):
                continue
            stem = p.stem.replace(f"_{fam_tag}_lora", "").replace(f"_{fam_tag}_full", "_full")
            voices[stem] = p
            if default_voice is None or p.stem.endswith("_full"):
                default_voice = stem
    else:
        s35_voice = wdir / "voice_s35_l40_sv24_lora.pt"
        if s35_voice.exists():
            voices["speaker"] = s35_voice
            default_voice = "speaker"
        for p in sorted(wdir.glob("*lora*.pt")):
            if p == s35_voice or any(tag in p.stem for tag in ("large48", "nsfhifi48", "wavehax48")):
                continue
            stem = p.stem.replace("_lora", "").replace("lora_", "")
            if stem and stem not in voices:
                voices[stem] = p
                if default_voice is None:
                    default_voice = stem

    knn_bank = None
    for cand in sorted(wdir.glob("*knn*.npz")):
        knn_bank = cand
        break

    return {
        "base_ckpt": base,
        "content_ckpt": content,
        "rmvpe_ckpt": rmvpe,
        "voices": voices,
        "default_voice": default_voice,
        "knn_bank": knn_bank,
    }


def _decode_wav_bytes(data: bytes) -> Tuple[np.ndarray, int]:
    """Decode WAV bytes into mono float32 numpy array + sample rate (stdlib wave + soundfile fallback)."""
    try:
        import soundfile as sf  # type: ignore

        audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        return np.asarray(audio, dtype=np.float32), int(sr)
    except Exception:
        with wave.open(io.BytesIO(data), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif sw == 4:
            pcm = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sw}")
        if ch > 1:
            pcm = pcm.reshape(-1, ch).mean(axis=1)
        return pcm.astype(np.float32), int(sr)


def _encode_wav_pcm16(audio: np.ndarray, sr: int = OUT_SR) -> bytes:
    x = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm16 = (x * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(audio) == 0:
        return audio.astype(np.float32)
    n_out = max(1, int(round(len(audio) * dst_sr / float(src_sr))))
    xp = np.linspace(0.0, len(audio) - 1, n_out, dtype=np.float64)
    return np.interp(xp, np.arange(len(audio), dtype=np.float64), audio.astype(np.float64)).astype(np.float32)


def make_handler_class(pipeline: MVCRealtimePipelineMLX):
    class MVCRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def handle(self) -> None:
            try:
                super().handle()
            except (ConnectionResetError, BrokenPipeError):
                return

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Suppress per-chunk access log spam (50 req/s during live VC)
            return

        def _send_bytes(
            self,
            status: int,
            payload: bytes,
            content_type: str,
            extra_headers: Optional[Dict[str, str]] = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "keep-alive")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(payload)

        def _send_json(self, status: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, raw, "application/json; charset=utf-8")

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return b""
            return self.rfile.read(length)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/health", "/status", "/"):
                self._send_json(200, pipeline.status_dict())
            else:
                self._send_json(404, {"error": f"Unknown endpoint: {parsed.path}"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            try:
                body = self._read_body()
                if parsed.path == "/reset":
                    pipeline.reset()
                    self._send_json(200, {"status": "ok"})
                    return

                if parsed.path == "/config":
                    patch = json.loads(body.decode("utf-8")) if body else {}
                    status = pipeline.update_config(patch)
                    self._send_json(200, status)
                    return

                if parsed.path == "/switch_voice":
                    payload = json.loads(body.decode("utf-8")) if body else {}
                    voice = str(payload.get("voice", "")).strip()
                    active = pipeline.switch_voice(voice)
                    self._send_json(
                        200,
                        {"status": "ok", "active_voice": active, "voices": sorted(pipeline.voices)},
                    )
                    return

                if parsed.path == "/load_voice":
                    payload = json.loads(body.decode("utf-8")) if body else {}
                    name = str(payload.get("name", "")).strip()
                    path = str(payload.get("path", "")).strip()
                    activate = bool(payload.get("activate", True))
                    if not name or not path:
                        self._send_json(400, {"error": "Both 'name' and 'path' are required"})
                        return
                    loaded = pipeline.preload_voice(name, path, activate=activate)
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "loaded_voice": loaded,
                            "active_voice": pipeline.active_voice,
                            "voices": sorted(pipeline.voices),
                        },
                    )
                    return

                if parsed.path == "/convert_chunk":
                    fmt = (qs.get("format", ["f32"])[0] or "f32").lower()
                    if fmt == "pcm16":
                        pcm = np.frombuffer(body, dtype="<i2").astype(np.float32) / 32768.0
                    elif fmt == "f32":
                        pcm = np.frombuffer(body, dtype="<f4").copy()
                    else:
                        self._send_json(400, {"error": f"Unsupported format={fmt!r}"})
                        return

                    out, compute_ms = pipeline.step(pcm, pad_initial=True)
                    if fmt == "pcm16":
                        out_bytes = (np.clip(out, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
                    else:
                        out_bytes = np.asarray(out, dtype="<f4").tobytes()
                    self._send_bytes(
                        200,
                        out_bytes,
                        "application/octet-stream",
                        extra_headers={
                            "X-Sample-Rate": str(pipeline.out_sr),
                            "X-Compute-Ms": f"{compute_ms:.3f}",
                            "X-Latency-Mode-Ms": str(pipeline.cfg.latency_mode_ms),
                            "X-Model-Tier": pipeline.model_tier,
                        },
                    )
                    return

                if parsed.path == "/convert_wav":
                    if not body:
                        self._send_json(400, {"error": "Empty WAV body"})
                        return
                    mode = (qs.get("mode", ["stream"])[0] or "stream").lower()
                    if mode not in ("stream", "offline"):
                        self._send_json(400, {"error": f"Unsupported mode={mode!r} (expected 'stream' or 'offline')"})
                        return
                    audio, sr = _decode_wav_bytes(body)
                    audio16 = _resample_linear(audio, sr, IN_SR)
                    out_wav, total_ms = pipeline.convert_utterance(
                        audio16,
                        chunk_ms=pipeline.chunk_frames_default * 10,
                        mode=mode,
                    )
                    wav_bytes = _encode_wav_pcm16(out_wav, pipeline.out_sr)
                    dur_ms = max(1e-3, len(audio16) * 1000.0 / IN_SR)
                    self._send_bytes(
                        200,
                        wav_bytes,
                        "audio/wav",
                        extra_headers={
                            "X-Sample-Rate": str(pipeline.out_sr),
                            "X-Compute-Ms": f"{total_ms:.2f}",
                            "X-RTF": f"{total_ms / dur_ms:.4f}",
                            "X-Mode": mode,
                            "X-Latency-Mode-Ms": str(pipeline.cfg.latency_mode_ms),
                            "X-Model-Tier": pipeline.model_tier,
                        },
                    )
                    return

                self._send_json(404, {"error": f"Unknown endpoint: {parsed.path}"})
            except KeyError as exc:
                self._send_json(404, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    return MVCRequestHandler


def create_server(
    pipeline: MVCRealtimePipelineMLX,
    host: str = "127.0.0.1",
    port: int = 18892,
) -> ThreadingHTTPServer:
    handler_cls = make_handler_class(pipeline)
    server = ThreadingHTTPServer((host, port), handler_cls)
    server.daemon_threads = True
    return server


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="MVC Stage 3.5 Apple Silicon MLX Realtime Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18892)
    ap.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    ap.add_argument("--base-ckpt", type=Path, default=None)
    ap.add_argument("--content-ckpt", type=Path, default=None)
    ap.add_argument("--rmvpe-ckpt", type=Path, default=None)
    ap.add_argument("--voice", action="append", default=[], help="Extra voice as name=/path/to/lora.pt")
    ap.add_argument("--default-voice", default=None)
    ap.add_argument("--knn-bank", type=Path, default=None)
    ap.add_argument("--dtype", choices=("float16", "float32", "bfloat16"), default="float16")
    ap.add_argument("--tier", choices=("small", "large"), default="small",
                    help="Model tier: small (24 kHz low-latency) or large (48 kHz high-fidelity)")
    ap.add_argument("--latency-mode", type=int, choices=sorted(LATENCY_PRESETS), default=100)
    ap.add_argument("--pitch-semitones", type=float, default=0.0)
    ap.add_argument("--noise-gate-db", type=float, default=-60.0)
    ap.add_argument("--no-warmup", action="store_true")
    return ap.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    discovered = discover_default_weights(args.weights_dir, tier=args.tier)
    voices: Dict[str, str | Path] = dict(discovered["voices"])
    for item in args.voice:
        if "=" not in item:
            raise ValueError(f"--voice must be name=path, got {item!r}")
        k, v = item.split("=", 1)
        voices[k.strip()] = Path(v.strip())

    cfg = MVCStreamingConfig(
        latency_mode_ms=args.latency_mode,
        pitch_semitones=args.pitch_semitones,
        noise_gate_db=args.noise_gate_db,
    )
    print(f"[mvc_server] Loading MVC Stage 3.5 MLX pipeline ({args.dtype}, {args.latency_mode}ms)...", flush=True)
    pipeline = MVCRealtimePipelineMLX(
        base_ckpt=args.base_ckpt or discovered["base_ckpt"],
        content_ckpt=args.content_ckpt or discovered["content_ckpt"],
        rmvpe_ckpt=args.rmvpe_ckpt or discovered["rmvpe_ckpt"],
        voices=voices,
        default_voice=args.default_voice or discovered["default_voice"],
        dtype=args.dtype,
        config=cfg,
        knn_bank_path=args.knn_bank or discovered["knn_bank"],
        warmup=not args.no_warmup,
    )
    server = create_server(pipeline, host=args.host, port=args.port)
    print(
        f"[mvc_server] Ready on http://{args.host}:{args.port} "
        f"(voice={pipeline.active_voice}, latency={pipeline.cfg.latency_mode_ms}ms, voices={sorted(pipeline.voices)})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[mvc_server] Shutting down.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
