"""Unit & M1 Ultra integration tests for MVC Stage 3.5 MLX streaming pipeline & HTTP server."""
from __future__ import annotations

import http.client
import io
import json
import sys
import threading
import wave
from pathlib import Path

import numpy as np
import pytest

VOICE_TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = VOICE_TRAINING_DIR.parent.parent
if str(VOICE_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(VOICE_TRAINING_DIR))

from neon_vc.mvc_streaming_mlx import (  # noqa: E402
    IN_HOP,
    IN_SR,
    LATENCY_PRESETS,
    MVCRealtimePipelineMLX,
    MVCStreamingConfig,
    DEFAULT_KNN_RATIO_LARGE,
    DEFAULT_KNN_RATIO_SMALL,
    OUT_HOP,
    OUT_SR,
    OnlinePitchTracker,
)
from neon_vc.mvc_server import (  # noqa: E402
    DEFAULT_WEIGHTS_DIR,
    _encode_wav_pcm16,
    create_server,
    discover_default_weights,
)

SAMPLE_WAV = REPO_ROOT / ".build" / "voice-comparison" / "quality" / "input" / "common_voice_ja_38853932_16k.wav"


def _has_local_weights() -> bool:
    try:
        discover_default_weights(DEFAULT_WEIGHTS_DIR)
        return True
    except FileNotFoundError:
        return False


def test_online_pitch_tracker_causal_and_offset() -> None:
    tr1 = OnlinePitchTracker(policy="P2", target_hz=285.0, pitch_offset_semitones=0.0)
    tr2 = OnlinePitchTracker(policy="P2", target_hz=285.0, pitch_offset_semitones=0.0)
    rng = np.random.default_rng(0)
    hz_a = rng.uniform(110.0, 140.0, size=60).astype(np.float32)
    uv_a = np.ones(60, dtype=np.float32)
    cf_a = np.full(60, 0.9, dtype=np.float32)
    hz_b = hz_a.copy()
    hz_b[40:] = 260.0  # future perturbation must not alter frames 0..39

    out_a = tr1.step(hz_a, uv_a, cf_a)
    out_b = tr2.step(hz_b, uv_a, cf_a)
    assert np.allclose(out_a[:40], out_b[:40], atol=0.0), "OnlinePitchTracker leaked future frames"
    # Male ~125 Hz -> target 285 Hz capped at +12 st (2x) -> ~250 Hz
    assert 200.0 <= float(np.median(out_a[10:40])) <= 310.0

    # Live user pitch_offset_semitones shifts output upward cleanly
    tr_up = OnlinePitchTracker(policy="P2", target_hz=285.0, pitch_offset_semitones=2.0)
    out_up = tr_up.step(hz_a, uv_a, cf_a)
    assert float(np.median(out_up[10:40])) > float(np.median(out_a[10:40])) * 1.1


def test_knn_ratio_tier_defaults_and_explicit_override() -> None:
    assert (DEFAULT_KNN_RATIO_SMALL, DEFAULT_KNN_RATIO_LARGE) == (0.35, 0.20)
    # Unset -> resolved per tier at pipeline init; explicit values are never overwritten.
    assert MVCStreamingConfig().knn_ratio is None
    assert MVCStreamingConfig(knn_ratio=0.5).knn_ratio == 0.5
    assert MVCStreamingConfig(knn_ratio=0.0).knn_ratio == 0.0


def test_pipeline_knn_ratio_default_matches_tier(real_pipeline: MVCRealtimePipelineMLX) -> None:
    expect = DEFAULT_KNN_RATIO_LARGE if real_pipeline.model_tier == "large" else DEFAULT_KNN_RATIO_SMALL
    assert real_pipeline.cfg.knn_ratio == expect
    real_pipeline.update_config({"knn_ratio": 0.5})
    assert real_pipeline.cfg.knn_ratio == 0.5
    real_pipeline.update_config({"knn_ratio": expect})


@pytest.fixture(scope="module")
def real_pipeline() -> MVCRealtimePipelineMLX:
    if not _has_local_weights():
        pytest.skip("Local MVC Stage 3.5 weights not present in .build/mvc-stage2-weights")
    w = discover_default_weights(DEFAULT_WEIGHTS_DIR)
    # Register two voice aliases to test instant 3 us switching
    voices = dict(w["voices"])
    if "speaker" in voices and len(voices) == 1:
        voices["voice_alt"] = voices["speaker"]
    return MVCRealtimePipelineMLX(
        base_ckpt=w["base_ckpt"],
        content_ckpt=w["content_ckpt"],
        rmvpe_ckpt=w["rmvpe_ckpt"],
        voices=voices,
        default_voice=w["default_voice"],
        dtype="float16",
        config=MVCStreamingConfig(latency_mode_ms=100, noise_gate_db=-60.0),
        warmup=True,
    )


def test_pipeline_step_shapes_presets_and_bypass(real_pipeline: MVCRealtimePipelineMLX) -> None:
    rng = np.random.default_rng(42)
    chunk = (rng.standard_normal(IN_HOP * 2) * 0.1).astype(np.float32)  # 20 ms = 320 samples

    for mode in sorted(LATENCY_PRESETS):
        real_pipeline.update_config({"latency_mode_ms": mode, "bypass": False})
        times = []
        for _ in range(15):
            y, ms = real_pipeline.step(chunk, pad_initial=True)
            assert y.dtype == np.float32
            assert len(y) == OUT_HOP * 2  # 480 samples @ 24 kHz
            assert np.all(np.isfinite(y))
            times.append(ms)
        p50 = float(np.median(times[5:]))
        print(f"  [M1 Ultra] preset={mode}ms chunk=20ms steady p50={p50:.2f} ms")
        assert p50 < 20.0, f"Exceeded 20 ms realtime budget at {mode}ms preset: {p50:.2f} ms"

    # Bypass mode returns exact 3/2 upsampled length and ultra-low compute time
    real_pipeline.update_config({"bypass": True})
    y_byp, ms_byp = real_pipeline.step(chunk, pad_initial=True)
    assert len(y_byp) == OUT_HOP * 2
    assert ms_byp < 2.0
    real_pipeline.update_config({"bypass": False})


def test_pipeline_voice_switch_and_utterance_conversion(real_pipeline: MVCRealtimePipelineMLX) -> None:
    voices = sorted(real_pipeline.voices)
    assert len(voices) >= 1
    switched = real_pipeline.switch_voice(voices[-1])
    assert switched == voices[-1]
    real_pipeline.switch_voice(voices[0])

    if SAMPLE_WAV.exists():
        import soundfile as sf

        audio, sr = sf.read(str(SAMPLE_WAV), dtype="float32")
        assert sr == IN_SR
    else:
        t = np.arange(IN_SR, dtype=np.float32) / IN_SR
        audio = 0.2 * np.sin(2.0 * np.pi * 140.0 * t)

    real_pipeline.update_config({"latency_mode_ms": 100, "pitch_semitones": 0.0, "bypass": False})
    out, total_ms = real_pipeline.convert_utterance(audio, chunk_ms=20)
    expected_len = (len(audio) * OUT_SR) // IN_SR
    assert len(out) == expected_len
    assert np.all(np.isfinite(out))
    rms = float(np.sqrt(np.mean(out * out)))
    dur_ms = len(audio) * 1000.0 / IN_SR
    rtf = total_ms / dur_ms
    print(f"  [M1 Ultra] convert_utterance len={dur_ms:.0f}ms total={total_ms:.1f}ms RTF={rtf:.3f} rms={rms:.4f}")
    assert rms > 0.01, "Converted audio is unexpectedly silent"
    assert rtf < 0.95, f"Streaming RTF too slow: {rtf:.3f}"


def test_http_server_keepalive_endpoints(real_pipeline: MVCRealtimePipelineMLX) -> None:
    server = create_server(real_pipeline, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)

        # 1. GET /health
        conn.request("GET", "/health")
        resp = conn.getresponse()
        assert resp.status == 200
        health = json.loads(resp.read().decode("utf-8"))
        assert health["engine"] == "mvc_mlx"
        assert health["sample_rate_in"] == IN_SR
        assert health["sample_rate_out"] == OUT_SR
        assert health["has_vocoder"] is True

        # 2. POST /config
        patch = json.dumps({"latency_mode_ms": 80, "pitch_semitones": 1.0, "bypass": False}).encode("utf-8")
        conn.request("POST", "/config", body=patch, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        assert resp.status == 200
        cfg = json.loads(resp.read().decode("utf-8"))
        assert cfg["latency_mode_ms"] == 80
        assert cfg["pitch_semitones"] == 1.0

        # 3. POST /switch_voice
        voice_name = health["voices"][0]
        body = json.dumps({"voice": voice_name}).encode("utf-8")
        conn.request("POST", "/switch_voice", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        assert resp.status == 200
        sw = json.loads(resp.read().decode("utf-8"))
        assert sw["active_voice"] == voice_name

        # 4. POST /convert_chunk (persistent keep-alive f32 & pcm16)
        chunk = (np.sin(2.0 * np.pi * 200.0 * np.arange(320) / IN_SR) * 0.2).astype("<f4")
        for _ in range(8):
            conn.request("POST", "/convert_chunk?format=f32", body=chunk.tobytes(),
                         headers={"Content-Type": "application/octet-stream"})
            resp = conn.getresponse()
            assert resp.status == 200
            raw = resp.read()
            assert resp.getheader("X-Sample-Rate") == "24000"
            out_f32 = np.frombuffer(raw, dtype="<f4")
            assert len(out_f32) == 480
            assert np.all(np.isfinite(out_f32))

        chunk_i16 = (chunk * 32767.0).astype("<i2")
        conn.request("POST", "/convert_chunk?format=pcm16", body=chunk_i16.tobytes(),
                     headers={"Content-Type": "application/octet-stream"})
        resp = conn.getresponse()
        assert resp.status == 200
        assert len(np.frombuffer(resp.read(), dtype="<i2")) == 480

        # 5. POST /convert_wav
        t = np.arange(IN_SR // 2, dtype=np.float32) / IN_SR
        wav_in = _encode_wav_pcm16(0.2 * np.sin(2.0 * np.pi * 150.0 * t), IN_SR)
        conn.request("POST", "/convert_wav", body=wav_in, headers={"Content-Type": "audio/wav"})
        resp = conn.getresponse()
        assert resp.status == 200
        wav_out = resp.read()
        with wave.open(io.BytesIO(wav_out), "rb") as wf:
            assert wf.getframerate() == OUT_SR
            assert wf.getnchannels() == 1
            assert wf.getnframes() == OUT_SR // 2

        # 6. POST /reset
        conn.request("POST", "/reset")
        resp = conn.getresponse()
        assert resp.status == 200
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
