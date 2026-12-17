"""Unified Apple Silicon MLX Real-Time Streaming Pipeline for MVC Stage 3.5.

Wires together the three verified MLX GPU components into one stateful, thread-safe streaming engine:
  16 kHz mono PCM
    -> CausalLogMelMLX (shared 128-bin trailing log-mel)
    -> ContentStudentMLX (ContentStudent-v3, causal 2D-Conv + 10-blk Transformer, FP16 or oQ4e)
    -> RMVPEStudentMLX   (causal pitch + voicing, FP16 or oQ4e)
    -> Stateful OnlinePitchTracker (causal P2 +-12 st + live user pitch_semitones offset)
    -> Optional MLX-GPU Voiced-Only Norm-Preserving Softmax kNN (with optional causal velocity gate)
    -> MVCBaseMLX        (MVCBaseNet-60k + instant 3 us Voice LoRA switching, FP16 fused Metal)
  -> 24 kHz mono PCM

Latency presets (chunk = 20 ms = 320 samples @ 16 kHz -> 480 samples @ 24 kHz):
  * 80 ms  (Low Latency)  : frontend_la = 20 ms, gen_lookahead = 40 ms
  * 100 ms (Balanced)     : frontend_la = 40 ms, gen_lookahead = 40 ms
  * 120 ms (High Quality) : frontend_la = 40 ms, gen_lookahead = 60 ms
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, TypeVar

import numpy as np

try:
    import mlx.core as mx
except Exception:  # noqa: BLE001
    mx = None  # type: ignore[assignment]

from neon_vc import mvc_base_mlx as MB
from neon_vc import mvc_frontends_mlx as FE
from neon_vc import mvc_large48_mlx as MB48
from neon_vc import mvc_nsfhifi48_mlx as NSFHIFI48
from neon_vc import mvc_v6_vits48_mlx as V6
from neon_vc import mvc_wavehax48_mlx as WAVEHAX48

IN_SR = 16000
OUT_SR = 24000
IN_HOP = 160    # 10 ms @ 16 kHz
OUT_HOP = 240   # 10 ms @ 24 kHz

LATENCY_PRESETS: Dict[int, Dict[str, int]] = {
    80:  {"chunk_frames": 2, "frontend_la_ms": 20, "gen_lookahead_frames": 4},
    100: {"chunk_frames": 2, "frontend_la_ms": 40, "gen_lookahead_frames": 4},
    120: {"chunk_frames": 2, "frontend_la_ms": 40, "gen_lookahead_frames": 6},
}


class OnlinePitchTracker:
    """Strictly causal frame-by-frame online pitch policy (P2/P4 + live user semitone offset)."""

    CAPS = {"P2": 12.0, "P3": 10.0, "P4": 14.0}

    def __init__(
        self,
        policy: str = "P2",
        target_hz: float = 285.0,
        pitch_offset_semitones: float = 0.0,
        hist_s: float = 3.0,
        update_ms: int = 100,
        acquire_ms: int = 200,
        smooth_ms: int = 300,
        min_conf: float = 0.30,
        octave_reject: float = 0.75,
        fallback_hz: float = 180.0,
        frame_ms: int = 10,
    ):
        self.cap = float(self.CAPS.get(policy, 12.0))
        self.target_hz = float(target_hz)
        self.pitch_offset_semitones = float(pitch_offset_semitones)
        self.hist_frames = int(round(hist_s * 1000.0 / frame_ms))
        self.update_frames = max(1, int(round(update_ms / frame_ms)))
        self.acquire_frames = int(round(acquire_ms / frame_ms))
        self.alpha = 1.0 - math.exp(-frame_ms / (smooth_ms / 3.0))
        self.min_conf = float(min_conf)
        self.octave_reject = float(octave_reject)
        self.fallback_hz = float(fallback_hz)
        self.reset()

    def reset(self) -> None:
        self._hist: deque[Tuple[int, float]] = deque()
        self._t = 0
        self._median_hz: Optional[float] = None
        self._s_target = self._calc_target_shift(self.fallback_hz)
        self._s_app = self._s_target
        self._last_hz = self.fallback_hz

    def _calc_target_shift(self, median_hz: float) -> float:
        base = float(np.clip(round(12.0 * math.log2(self.target_hz / max(median_hz, 50.0))), -self.cap, self.cap))
        return float(np.clip(base + self.pitch_offset_semitones, -16.0, 16.0))

    def step(self, hz: np.ndarray, uv: np.ndarray, conf: np.ndarray) -> np.ndarray:
        hz = np.asarray(hz, dtype=np.float64).reshape(-1)
        uv = np.asarray(uv, dtype=np.float64).reshape(-1)
        conf = np.asarray(conf, dtype=np.float64).reshape(-1)
        n = len(hz)
        out = np.empty(n, dtype=np.float32)
        for i in range(n):
            t = self._t
            h_t, u_t, c_t = float(hz[i]), float(uv[i]), float(conf[i])
            voiced = u_t > 0.5 and math.isfinite(h_t) and h_t > 1.0
            while self._hist and self._hist[0][0] <= t - self.hist_frames:
                self._hist.popleft()
            reliable = voiced and c_t >= self.min_conf
            if reliable and self._median_hz is not None and abs(math.log2(h_t / self._median_hz)) >= self.octave_reject:
                reliable = False
            if reliable:
                self._hist.append((t, math.log2(h_t)))
                if self._median_hz is None:
                    self._median_hz = h_t
                    self._s_target = self._calc_target_shift(self._median_hz)
                    self._s_app = self._s_target
            if self._hist and (t % self.update_frames == 0):
                self._median_hz = float(2.0 ** np.median([v for _, v in self._hist]))
                self._s_target = self._calc_target_shift(self._median_hz)
            if voiced:
                if t < self.acquire_frames:
                    self._s_app = self._s_target
                else:
                    self._s_app += self.alpha * (self._s_target - self._s_app)
                self._last_hz = h_t
            held = h_t if voiced else self._last_hz
            shifted = held * (2.0 ** (self._s_app / 12.0))
            out[i] = float(min(max(shifted, 50.0), 1100.0))
            self._t += 1
        return out


DEFAULT_KNN_RATIO_SMALL = 0.35
DEFAULT_KNN_RATIO_LARGE = 0.20
DEFAULT_KNN_RATIO_V6 = 0.0


@dataclass
class MVCStreamingConfig:
    latency_mode_ms: int = 100
    pitch_policy: str = "P2"
    target_hz: float = 285.0
    pitch_semitones: float = 0.0
    # None -> tier default: DEFAULT_KNN_RATIO_SMALL (0.35) for Small 24 kHz, DEFAULT_KNN_RATIO_LARGE (0.20)
    # for Large 48 kHz. An explicit value (constructor or /config) is always respected.
    knn_ratio: Optional[float] = None
    knn_k: int = 6
    knn_temp: float = 15.0
    knn_vel_tau: float = 0.15
    bypass: bool = False
    noise_gate_db: float = -60.0
    gate_hangover_ms: int = 240


T = TypeVar("T")


class MVCRealtimePipelineMLX:
    """Thread-safe real-time 16 kHz -> 24 kHz Apple Silicon MLX voice conversion pipeline.

    All MLX Metal/GPU operations are serialized onto a single dedicated worker thread so callers
    from any thread (e.g. ``ThreadingHTTPServer`` keep-alive handlers) never hit thread-local
    ``Stream(gpu, 0)`` errors.
    """

    def __init__(
        self,
        base_ckpt: str | Path,
        content_ckpt: str | Path,
        rmvpe_ckpt: str | Path,
        voices: Optional[Dict[str, str | Path]] = None,
        *,
        default_voice: Optional[str] = None,
        dtype: str = "float16",
        quantize: str = "none",
        config: Optional[MVCStreamingConfig] = None,
        knn_bank_path: Optional[str | Path] = None,
        warmup: bool = True,
    ):
        if mx is None:
            raise ImportError("mlx is required for MVCRealtimePipelineMLX (Apple Silicon)")
        self._exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mvc-mlx-gpu")
        self._mlx_tid: Optional[int] = None
        self.dtype_name = dtype
        self.quantize_mode = quantize
        self.model_tier = "small"
        self.vocoder_arch = "small24"
        self.chunk_frames_default = 2
        self.out_sr = OUT_SR
        self.out_hop = OUT_HOP
        self.cfg = config if config is not None else MVCStreamingConfig()
        if self.cfg.latency_mode_ms not in LATENCY_PRESETS:
            self.cfg.latency_mode_ms = 100
        self.voices: Dict[str, str] = {}
        self.active_voice: Optional[str] = None
        self._knn_bank: Optional[Any] = None
        self._knn_bank_norm: Optional[Any] = None
        self._last_compute_ms = 0.0
        self._total_chunks = 0

        def _init_on_gpu_thread() -> None:
            self._mlx_tid = threading.get_ident()
            # 1. Shared mel + frontends (ContentStudent-v3 + RMVPEStudent)
            self.mel = FE.CausalLogMelMLX(compile_model=True)
            self.content = FE.ContentStudentMLX.from_checkpoint(str(content_ckpt), dtype=dtype, compile_model=True, mel=self.mel)
            self.rmvpe = FE.RMVPEStudentMLX.from_checkpoint(str(rmvpe_ckpt), dtype=dtype, compile_model=True, mel=self.mel)

            # 2. Vocoder: auto-detect MVC v6 (48 kHz VITS Flow + 512ch NSF-HiFiGAN), v5 (NSF-HiFiGAN / Wavehax),
            #    v4 Large (48 kHz), or Small (24 kHz)
            import torch

            probe_ck = torch.load(str(base_ckpt), map_location="cpu", weights_only=False)
            cfg_dict = probe_ck.get("config") if isinstance(probe_ck, dict) else None
            top_arch = str(probe_ck.get("arch", "")).lower() if isinstance(probe_ck, dict) else ""
            arch_raw = str(cfg_dict.get("arch", top_arch)).lower() if isinstance(cfg_dict, dict) else top_arch
            sd_raw = (
                probe_ck.get("model", probe_ck.get("ema", probe_ck.get("gen", probe_ck)))
                if isinstance(probe_ck, dict)
                else probe_ck
            )
            is_v6 = (
                arch_raw == "mvc_v6_vits48"
                or top_arch == "mvc_v6_vits48"
                or (isinstance(sd_raw, dict) and "enc_p.emb_phone.weight" in sd_raw)
            )
            is_48k = is_v6 or (isinstance(cfg_dict, dict) and int(cfg_dict.get("sr", 24000)) == 48000)
            is_nsfhifi = (not is_v6) and is_48k and (
                "nsfhifi" in arch_raw
                or (isinstance(sd_raw, dict) and ("ups.0.conv.weight" in sd_raw or "ups.0.conv.weight_v" in sd_raw))
            )
            is_wavehax = (not is_v6) and is_48k and (
                "wavehax" in arch_raw
                or (isinstance(sd_raw, dict) and "blocks2d.0.dw.weight" in sd_raw)
            )
            if is_v6:
                self.model_tier = "large"
                self.vocoder_arch = "mvc_v6_vits48"
                self.chunk_frames_default = 2  # True 20 ms real-time on M1 Ultra (p50 ~11 ms, p95 ~12.5 ms)
                self.out_sr = V6.SR_48K
                self.out_hop = V6.HOP_48K
                self.base = V6.MVCV6Vits48MLX(
                    sd_raw,
                    dtype=dtype,
                    compile_model=True,
                    past_ms=600.0,
                    voice_name=default_voice or Path(base_ckpt).stem,
                )
                self.voices[self.base.active_voice] = str(base_ckpt)
                self.active_voice = self.base.active_voice
            elif is_nsfhifi:
                self.model_tier = "large"
                self.vocoder_arch = "nsfhifi48"
                self.chunk_frames_default = 2  # True 20 ms real-time on M1 Ultra
                self.out_sr = NSFHIFI48.SR_48K
                self.out_hop = NSFHIFI48.HOP_48K
                cfg_nh = NSFHIFI48.NSFHiFi48MLXConfig.from_dict(cfg_dict)
                self.base = NSFHIFI48.NSFHiFi48MLX(
                    sd_raw, cfg_nh, spk_emb=probe_ck.get("spk_emb"), dtype=dtype, compile_model=True, past_ms=100.0
                )
            elif is_wavehax:
                self.model_tier = "large"
                self.vocoder_arch = "wavehax48"
                self.chunk_frames_default = 2  # True 20 ms real-time on M1 Ultra
                self.out_sr = WAVEHAX48.SR_48K
                self.out_hop = WAVEHAX48.HOP_48K
                cfg_wh = WAVEHAX48.Wavehax48MLXConfig.from_dict(cfg_dict)
                # Wavehax-48k complex STFT + ConvNeXt2D is faster in FP32 on Apple Silicon (3.8 vs 4.4 ms) and avoids FP16 overflow.
                self.base = WAVEHAX48.Wavehax48MLX(
                    sd_raw, cfg_wh, spk_emb=probe_ck.get("spk_emb"), dtype="float32", compile_model=True, past_ms=100.0
                )
            elif is_48k:
                self.model_tier = "large"
                self.vocoder_arch = "large48"
                self.chunk_frames_default = 4  # Legacy v4 Snake 48 kHz uses 40 ms chunks
                self.out_sr = MB48.SR_48K
                self.out_hop = MB48.HOP_48K
                cfg48 = MB48.MVCLarge48MLXConfig.from_dict(cfg_dict)
                self.base = MB48.MVCBase48MLX(
                    sd_raw, cfg48, spk_emb=probe_ck.get("spk_emb"), dtype=dtype, compile_model=True, past_ms=120.0
                )
            else:
                self.model_tier = "small"
                self.vocoder_arch = "small24"
                self.chunk_frames_default = 2
                self.out_sr = OUT_SR
                self.out_hop = OUT_HOP
                raw, ids = MB.load_base_state(base_ckpt)
                self.base = MB.MVCBaseMLX(raw, ids, dtype=dtype, compile_model=True, fused_kernels=True)
            if self.cfg.knn_ratio is None:
                if self.vocoder_arch == "mvc_v6_vits48":
                    self.cfg.knn_ratio = DEFAULT_KNN_RATIO_V6
                else:
                    self.cfg.knn_ratio = DEFAULT_KNN_RATIO_LARGE if self.model_tier == "large" else DEFAULT_KNN_RATIO_SMALL
            if voices:
                for name, path in voices.items():
                    if name in self.voices and Path(self.voices[name]).resolve() == Path(path).resolve():
                        continue
                    self.base.preload_voice(name, path)
                    self.voices[name] = str(path)
                pick = default_voice if (default_voice and default_voice in self.voices) else next(iter(self.voices))
                self.base.switch_voice(pick)
                self.active_voice = pick

            # 3. Optional MLX-GPU kNN bank
            if knn_bank_path and Path(knn_bank_path).exists():
                self._load_knn_bank_impl(knn_bank_path)

            # 4. Pitch tracker & streaming buffers
            self.pitch_tracker = OnlinePitchTracker(
                policy=self.cfg.pitch_policy,
                target_hz=self.cfg.target_hz,
                pitch_offset_semitones=self.cfg.pitch_semitones,
            )
            self._reset_impl()
            if warmup:
                self._warmup_impl()

        self._run(_init_on_gpu_thread)

    def _run(self, fn: Callable[[], T]) -> T:
        if self._mlx_tid is not None and threading.get_ident() == self._mlx_tid:
            return fn()
        return self._exec.submit(fn).result()

    def close(self) -> None:
        self._exec.shutdown(wait=False)

    def _load_knn_bank_impl(self, path: str | Path) -> None:
        arr = np.load(str(path))
        raw_b = arr["bank"] if "bank" in arr else arr[arr.files[0]]
        b = mx.array(np.asarray(raw_b, dtype=np.float32))
        bn = b / mx.maximum(mx.linalg.norm(b, axis=-1, keepdims=True), 1e-6)
        mx.eval(b, bn)
        self._knn_bank = b
        self._knn_bank_norm = bn

    def load_knn_bank(self, path: str | Path) -> None:
        self._run(lambda: self._load_knn_bank_impl(path))

    def _preset(self) -> Dict[str, int]:
        return LATENCY_PRESETS[self.cfg.latency_mode_ms]

    def _warmup_impl(self) -> None:
        """Compile all fixed-shape Metal/MLX graphs (including full past ramp) for zero live JIT spike."""
        self._reset_impl()
        step_frames = self.chunk_frames_default
        dummy = np.zeros(IN_HOP * step_frames, dtype=np.float32)
        for _ in range(18 if step_frames >= 4 else 25):
            self._step_impl(dummy, pad_initial=True)
        self._reset_impl()
        self._total_chunks = 0

    def warmup(self) -> None:
        self._run(self._warmup_impl)

    def _reset_impl(self) -> None:
        self._pcm_state = self.mel.init_state(1)
        self._rmvpe_state = self.rmvpe.init_state(1)
        self._content_state = self.content.init_state(1)
        self.pitch_tracker.reset()
        self.base.reset()
        self._pitch_fifo: deque[Tuple[float, float, float]] = deque()
        self._content_fifo: deque[np.ndarray] = deque()
        self._gen_ph: list[np.ndarray] = []
        self._gen_hz: list[float] = []
        self._gen_uv: list[float] = []
        self._prev_q: Optional[np.ndarray] = None
        self._gate_hangover = 0
        self._gate_prev_open = True

    def reset(self) -> None:
        self._run(self._reset_impl)

    def _switch_voice_impl(self, name: str) -> str:
        if name not in self.voices:
            raise KeyError(f"Unknown voice {name!r}; available: {sorted(self.voices)}")
        self.base.switch_voice(name)
        self.active_voice = name
        return name

    def switch_voice(self, name: str) -> str:
        return self._run(lambda: self._switch_voice_impl(name))

    def _preload_voice_impl(self, name: str, path: str | Path, *, activate: bool = True) -> str:
        p = Path(path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Voice checkpoint not found: {p}")
        self.base.preload_voice(name, p)
        self.voices[name] = str(p)
        if activate:
            self.base.switch_voice(name)
            self.active_voice = name
        return name

    def preload_voice(self, name: str, path: str | Path, *, activate: bool = True) -> str:
        """Hot-load a voice checkpoint into the running MLX GPU pipeline without restarting."""
        return self._run(lambda: self._preload_voice_impl(name, path, activate=activate))

    def _update_config_impl(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        need_reset = False
        if "latency_mode_ms" in patch:
            lm = int(patch["latency_mode_ms"])
            if lm not in LATENCY_PRESETS:
                raise ValueError(f"latency_mode_ms must be one of {sorted(LATENCY_PRESETS)}")
            if lm != self.cfg.latency_mode_ms:
                self.cfg.latency_mode_ms = lm
                need_reset = True
        if "pitch_semitones" in patch:
            self.cfg.pitch_semitones = float(np.clip(float(patch["pitch_semitones"]), -12.0, 12.0))
            self.pitch_tracker.pitch_offset_semitones = self.cfg.pitch_semitones
        if "target_hz" in patch:
            self.cfg.target_hz = float(np.clip(float(patch["target_hz"]), 60.0, 800.0))
            self.pitch_tracker.target_hz = self.cfg.target_hz
        if "knn_ratio" in patch:
            self.cfg.knn_ratio = float(np.clip(float(patch["knn_ratio"]), 0.0, 0.8))
        if "knn_vel_tau" in patch:
            self.cfg.knn_vel_tau = float(max(0.0, float(patch["knn_vel_tau"])))
        if "bypass" in patch:
            self.cfg.bypass = bool(patch["bypass"])
        if "noise_gate_db" in patch:
            self.cfg.noise_gate_db = float(np.clip(float(patch["noise_gate_db"]), -80.0, -5.0))
        if "voice" in patch and patch["voice"]:
            self._switch_voice_impl(str(patch["voice"]))
        if need_reset:
            self._reset_impl()
        return self._status_dict_impl()

    def update_config(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        return self._run(lambda: self._update_config_impl(patch))

    def _status_dict_impl(self) -> Dict[str, Any]:
        p = self._preset()
        cf = self.chunk_frames_default
        return {
            "status": "ok",
            "engine": "mvc_mlx",
            "tier": self.model_tier,
            "vocoder_arch": self.vocoder_arch,
            "sample_rate": IN_SR,
            "sample_rate_in": IN_SR,
            "sample_rate_out": self.out_sr,
            "hop_samples_in": IN_HOP,
            "hop_samples_out": self.out_hop,
            "chunk_samples_in": IN_HOP * cf,
            "chunk_samples_out": self.out_hop * cf,
            "has_vocoder": True,
            "backend": "mlx",
            "device": "apple_silicon_gpu",
            "dtype": self.dtype_name,
            "quantization": self.quantize_mode,
            "latency_mode_ms": self.cfg.latency_mode_ms,
            "frontend_lookahead_ms": p["frontend_la_ms"],
            "gen_lookahead_ms": p["gen_lookahead_frames"] * 10,
            "pitch_semitones": self.cfg.pitch_semitones,
            "target_hz": self.cfg.target_hz,
            "knn_ratio": self.cfg.knn_ratio,
            "knn_active": self._knn_bank is not None and self.cfg.knn_ratio > 0.0,
            "bypass": self.cfg.bypass,
            "noise_gate_db": self.cfg.noise_gate_db,
            "voices": sorted(self.voices),
            "active_voice": self.active_voice,
            "last_compute_ms": round(self._last_compute_ms, 2),
            "total_chunks": self._total_chunks,
        }

    def status_dict(self) -> Dict[str, Any]:
        return self._run(self._status_dict_impl)

    def _apply_knn(self, ph_np: np.ndarray, uv_np: np.ndarray) -> np.ndarray:
        if self._knn_bank is None or self.cfg.knn_ratio <= 0.0 or len(ph_np) == 0:
            return ph_np
        ph_mx = mx.array(ph_np.astype(np.float32))
        n_in = mx.maximum(mx.linalg.norm(ph_mx, axis=-1, keepdims=True), 1e-6)
        q = ph_mx / n_in
        sims = q @ self._knn_bank_norm.T  # [M, N_bank]
        k = min(self.cfg.knn_k, sims.shape[-1])
        idx = mx.argpartition(-sims, k - 1, axis=-1)[:, :k]
        topv = mx.take_along_axis(sims, idx, axis=-1)
        w = mx.softmax(topv * self.cfg.knn_temp, axis=-1)[:, :, None]
        rep = mx.sum(self._knn_bank[idx] * w, axis=1)
        mx.eval(q, rep)
        q_np = np.array(q, dtype=np.float32)
        rep_np = np.array(rep, dtype=np.float32)

        gate = uv_np.astype(np.float32).copy()
        if self.cfg.knn_vel_tau > 0.0:
            prev = q_np[:-1] if len(q_np) > 1 else np.empty((0, q_np.shape[1]), np.float32)
            first = self._prev_q[None, :] if self._prev_q is not None else q_np[:1]
            prev_all = np.concatenate([first, prev], axis=0)
            vel = np.maximum(0.0, 1.0 - np.sum(q_np * prev_all, axis=-1))
            gate *= np.exp(-((vel / self.cfg.knn_vel_tau) ** 2))
        self._prev_q = q_np[-1].copy()

        r = (self.cfg.knn_ratio * gate)[:, None]
        out = (1.0 - r) * ph_np + r * rep_np
        out_n = np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-6)
        in_n = np.maximum(np.linalg.norm(ph_np, axis=-1, keepdims=True), 1e-6)
        return (out * (in_n / out_n)).astype(np.float32)

    def _upsample_16k_to_out(self, x16: np.ndarray) -> np.ndarray:
        """Fast linear 16 kHz -> out_sr (24 kHz or 48 kHz) bypass upsampler."""
        n_in = len(x16)
        if n_in == 0:
            return np.zeros(0, dtype=np.float32)
        n_out = (n_in * self.out_sr) // IN_SR
        xp = np.linspace(0.0, n_in - 1, n_out, dtype=np.float32)
        return np.interp(xp, np.arange(n_in, dtype=np.float32), x16).astype(np.float32)

    def _drain_aligned(self, force_flush: bool = False) -> np.ndarray:
        p = self._preset()
        L_g = p["gen_lookahead_frames"]
        m = min(len(self._pitch_fifo), len(self._content_fifo))
        if m > 0:
            ph_list, hz_list, uv_list, cf_list = [], [], [], []
            for _ in range(m):
                h, u, c = self._pitch_fifo.popleft()
                ph_list.append(self._content_fifo.popleft())
                hz_list.append(h); uv_list.append(u); cf_list.append(c)
            ph_arr = np.stack(ph_list, axis=0)
            hz_arr = np.array(hz_list, dtype=np.float32)
            uv_arr = (np.array(uv_list, dtype=np.float32) > 0.5).astype(np.float32)
            cf_arr = np.array(cf_list, dtype=np.float32)

            hz_shifted = self.pitch_tracker.step(hz_arr, uv_arr, cf_arr)
            ph_arr = self._apply_knn(ph_arr, uv_arr)

            for i in range(m):
                self._gen_ph.append(ph_arr[i])
                self._gen_hz.append(float(hz_shifted[i]))
                self._gen_uv.append(float(uv_arr[i]))

        avail = len(self._gen_ph)
        if not force_flush:
            if avail <= L_g:
                return np.zeros(0, dtype=np.float32)
            fresh = avail - L_g
            ph_w = np.stack(self._gen_ph[: fresh + L_g], axis=0)
            hz_w = np.array(self._gen_hz[: fresh + L_g], dtype=np.float32)
            uv_w = np.array(self._gen_uv[: fresh + L_g], dtype=np.float32)
            self._gen_ph = self._gen_ph[fresh:]
            self._gen_hz = self._gen_hz[fresh:]
            self._gen_uv = self._gen_uv[fresh:]
            y = self.base.step(ph_w, hz_w, uv_w, lookahead_frames=L_g)
            mx.eval(y)
            return np.array(y, dtype=np.float32).reshape(-1)

        # Flush remaining buffered frames at end of stream (pad right with last frame)
        if avail == 0:
            return np.zeros(0, dtype=np.float32)
        ph_w = np.stack(self._gen_ph + [self._gen_ph[-1]] * L_g, axis=0)
        hz_w = np.array(self._gen_hz + [self._gen_hz[-1]] * L_g, dtype=np.float32)
        uv_w = np.array(self._gen_uv + [self._gen_uv[-1]] * L_g, dtype=np.float32)
        self._gen_ph.clear(); self._gen_hz.clear(); self._gen_uv.clear()
        y = self.base.step(ph_w, hz_w, uv_w, lookahead_frames=L_g)
        mx.eval(y)
        return np.array(y, dtype=np.float32).reshape(-1)

    def _step_impl(self, pcm16k: np.ndarray, *, pad_initial: bool = True) -> Tuple[np.ndarray, float]:
        x = np.asarray(pcm16k, dtype=np.float32).reshape(-1)
        expected_out = (len(x) * self.out_sr) // IN_SR
        t0 = time.perf_counter()
        if self.cfg.bypass:
            out = self._upsample_16k_to_out(x)
            dt = (time.perf_counter() - t0) * 1e3
            self._last_compute_ms = dt
            self._total_chunks += 1
            return out, dt

        # Hangover-aware clickless RMS noise gate (never clips word endings behind lookahead)
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        db = 20.0 * math.log10(max(rms, 1e-7))
        chunk_ms = max(10, int(round(len(x) * 1000.0 / IN_SR)))
        hangover_chunks = max(1, int(math.ceil(self.cfg.gate_hangover_ms / chunk_ms)))
        if db >= self.cfg.noise_gate_db:
            self._gate_hangover = hangover_chunks
        elif self._gate_hangover > 0:
            self._gate_hangover -= 1
        gate_open = self._gate_hangover > 0

        p = self._preset()
        mel_mx, self._pcm_state = self.mel.step(mx.array(x[None, :]), self._pcm_state)
        if mel_mx.shape[1] > 0:
            (hz_mx, uv_mx, cf_mx) = self.rmvpe.step_from_mel(mel_mx, self._rmvpe_state, lookahead_ms=20, decode=True)
            ph_mx = self.content.step_from_mel(mel_mx, self._content_state, lookahead_ms=p["frontend_la_ms"])
            mx.eval(hz_mx, uv_mx, cf_mx, ph_mx)
            if hz_mx.shape[1] > 0:
                hz_np = np.array(hz_mx[0], dtype=np.float32)
                uv_np = np.array(uv_mx[0], dtype=np.float32)
                cf_np = np.array(cf_mx[0], dtype=np.float32)
                for i in range(len(hz_np)):
                    self._pitch_fifo.append((float(hz_np[i]), float(uv_np[i]), float(cf_np[i])))
            if ph_mx.shape[1] > 0:
                ph_np = np.array(ph_mx[0], dtype=np.float32)
                for i in range(len(ph_np)):
                    self._content_fifo.append(ph_np[i])

        y = self._drain_aligned(force_flush=False)
        if len(y) > 0:
            if not gate_open:
                if self._gate_prev_open:
                    ramp = min(24, len(y))
                    y = y.copy()
                    y[:ramp] *= np.linspace(1.0, 0.0, ramp, dtype=np.float32)
                    y[ramp:] = 0.0
                else:
                    y = np.zeros_like(y)
            elif not self._gate_prev_open:
                ramp = min(24, len(y))
                y = y.copy()
                y[:ramp] *= np.linspace(0.0, 1.0, ramp, dtype=np.float32)
            self._gate_prev_open = gate_open
        if pad_initial and len(y) < expected_out:
            y = np.concatenate([np.zeros(expected_out - len(y), dtype=np.float32), y])
        dt = (time.perf_counter() - t0) * 1e3
        self._last_compute_ms = dt
        self._total_chunks += 1
        return y, dt

    def step(self, pcm16k: np.ndarray, *, pad_initial: bool = True) -> Tuple[np.ndarray, float]:
        """Process a 16 kHz mono float32 chunk -> ``(pcm24k_float32, compute_ms)``."""
        return self._run(lambda: self._step_impl(pcm16k, pad_initial=pad_initial))

    def _flush_impl(self) -> np.ndarray:
        p = self._preset()
        hz_mx, uv_mx, cf_mx = self.rmvpe.flush(self._rmvpe_state, lookahead_ms=20, decode=True)
        ph_mx = self.content.flush(self._content_state, lookahead_ms=p["frontend_la_ms"])
        mx.eval(hz_mx, uv_mx, cf_mx, ph_mx)
        if hz_mx.shape[1] > 0:
            hz_np = np.array(hz_mx[0], dtype=np.float32)
            uv_np = np.array(uv_mx[0], dtype=np.float32)
            cf_np = np.array(cf_mx[0], dtype=np.float32)
            for i in range(len(hz_np)):
                self._pitch_fifo.append((float(hz_np[i]), float(uv_np[i]), float(cf_np[i])))
        if ph_mx.shape[1] > 0:
            ph_np = np.array(ph_mx[0], dtype=np.float32)
            for i in range(len(ph_np)):
                self._content_fifo.append(ph_np[i])
        return self._drain_aligned(force_flush=True)

    def flush(self) -> np.ndarray:
        """Emit all buffered lookahead frames at end-of-utterance."""
        return self._run(self._flush_impl)

    def _convert_utterance_impl(self, pcm16k: np.ndarray, chunk_ms: int = 20) -> Tuple[np.ndarray, float]:
        self._reset_impl()
        x = np.asarray(pcm16k, dtype=np.float32).reshape(-1)
        step_n = max(IN_HOP, (chunk_ms // 10) * IN_HOP)
        t0 = time.perf_counter()
        outs = []
        for pos in range(0, len(x), step_n):
            chunk = x[pos : pos + step_n]
            if len(chunk) < step_n:
                chunk = np.pad(chunk, (0, step_n - len(chunk)))
            y, _ = self._step_impl(chunk, pad_initial=False)
            if len(y):
                outs.append(y)
        tail = self._flush_impl()
        if len(tail):
            outs.append(tail)
        total_ms = (time.perf_counter() - t0) * 1e3
        self._reset_impl()
        out = np.concatenate(outs) if outs else np.zeros(0, dtype=np.float32)
        target_len = (len(x) * self.out_sr) // IN_SR
        return out[:target_len], total_ms

    def _convert_utterance_offline_impl(self, pcm16k: np.ndarray) -> Tuple[np.ndarray, float]:
        """Full-utterance offline conversion using ``self.base.forward`` when available."""
        if not hasattr(self.base, "forward"):
            return self._convert_utterance_impl(pcm16k, chunk_ms=self.chunk_frames_default * 10)
        self._reset_impl()
        x = np.asarray(pcm16k, dtype=np.float32).reshape(-1)
        target_len = (len(x) * self.out_sr) // IN_SR
        if len(x) == 0:
            return np.zeros(0, dtype=np.float32), 0.0
        t0 = time.perf_counter()
        p = self._preset()
        mel_mx, self._pcm_state = self.mel.step(mx.array(x[None, :]), self._pcm_state)
        hz_parts, uv_parts, cf_parts, ph_parts = [], [], [], []
        if mel_mx.shape[1] > 0:
            hz1, uv1, cf1 = self.rmvpe.step_from_mel(mel_mx, self._rmvpe_state, lookahead_ms=20, decode=True)
            ph1 = self.content.step_from_mel(mel_mx, self._content_state, lookahead_ms=p["frontend_la_ms"])
            mx.eval(hz1, uv1, cf1, ph1)
            if hz1.shape[1] > 0:
                hz_parts.append(np.array(hz1[0], dtype=np.float32))
                uv_parts.append(np.array(uv1[0], dtype=np.float32))
                cf_parts.append(np.array(cf1[0], dtype=np.float32))
            if ph1.shape[1] > 0:
                ph_parts.append(np.array(ph1[0], dtype=np.float32))
        hz2, uv2, cf2 = self.rmvpe.flush(self._rmvpe_state, lookahead_ms=20, decode=True)
        ph2 = self.content.flush(self._content_state, lookahead_ms=p["frontend_la_ms"])
        mx.eval(hz2, uv2, cf2, ph2)
        if hz2.shape[1] > 0:
            hz_parts.append(np.array(hz2[0], dtype=np.float32))
            uv_parts.append(np.array(uv2[0], dtype=np.float32))
            cf_parts.append(np.array(cf2[0], dtype=np.float32))
        if ph2.shape[1] > 0:
            ph_parts.append(np.array(ph2[0], dtype=np.float32))

        if not ph_parts or not hz_parts:
            self._reset_impl()
            return np.zeros(target_len, dtype=np.float32), (time.perf_counter() - t0) * 1e3

        ph_all = np.concatenate(ph_parts, axis=0)
        hz_all = np.concatenate(hz_parts, axis=0)
        uv_all = (np.concatenate(uv_parts, axis=0) > 0.5).astype(np.float32)
        cf_all = np.concatenate(cf_parts, axis=0)
        n = min(len(ph_all), len(hz_all))
        ph_all, hz_all, uv_all, cf_all = ph_all[:n], hz_all[:n], uv_all[:n], cf_all[:n]

        hz_shifted = self.pitch_tracker.step(hz_all, uv_all, cf_all)
        ph_all = self._apply_knn(ph_all, uv_all)
        y_mx = self.base.forward(ph_all, hz_shifted, uv_all)
        mx.eval(y_mx)
        out = np.array(y_mx, dtype=np.float32).reshape(-1)
        total_ms = (time.perf_counter() - t0) * 1e3
        self._reset_impl()
        if len(out) < target_len:
            out = np.pad(out, (0, target_len - len(out)))
        return out[:target_len], total_ms

    def convert_utterance(
        self,
        pcm16k: np.ndarray,
        chunk_ms: int = 20,
        *,
        mode: str = "stream",
    ) -> Tuple[np.ndarray, float]:
        """Convert a full 16 kHz utterance via ``'stream'`` (causal chunks) or ``'offline'`` (full-utterance)."""
        if mode == "offline":
            return self._run(lambda: self._convert_utterance_offline_impl(pcm16k))
        return self._run(lambda: self._convert_utterance_impl(pcm16k, chunk_ms=chunk_ms))
