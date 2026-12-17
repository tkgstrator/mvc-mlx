"""Apple Silicon MLX GPU ports of the two Stage-2 streaming frontends of MVC.

* :class:`CausalLogMelMLX`   - exact trailing 128-bin Slaney log-mel (``neon_vc.mvc_rmvpe_student.CausalLogMel``), shared
  by both frontends so STFT + log-mel runs ONCE per audio chunk.
* :class:`RMVPEStudentMLX`   - 3.16 M causal ConvNeXt pitch student (``RMVPEStudent``) with the 9-bin weighted-cent decode.
* :class:`ContentStudentMLX` - 10.43 M causal Transformer ContentVec student (``ContentStudent``) with a fixed-shape
  ``[B, 5, 60, 64]`` sliding-window K/V ring per layer.
* :class:`DualFrontendMLX`   - convenience wrapper: one shared log-mel, then both students.

Streaming design (everything on the hot path has a fixed shape for a fixed chunk size, hence is ``mx.compile``-friendly
and performs no dynamic allocation or host sync):

* ``step_from_mel(mel [B, n, 128], state)`` always runs the backbone over the ``n`` new frames and applies the selected
  head to the ``n`` new backbone states.  The delayed output of a head with ``d`` frames of lookahead is simply the
  head output of state ``s`` labelled as frame ``s - d``; hence the first ``d`` outputs of a stream are dropped (no
  ``pend`` buffer is needed) and ``flush`` repeats the head of the last backbone state ``d`` times (the deterministic
  edge clamp of the PyTorch reference).  Python-side counters decide the drop; nothing is read back from the GPU.
* attention K/V cache: ``[B, H, 60, hd]`` per layer is concatenated with the ``n`` new keys; a fixed boolean mask built
  in-graph from a device scalar ``nv`` (number of valid cached frames, saturating at 60) implements
  ``(i >= j) & (i - j < 60)`` and hides the not-yet-filled zeros at stream start.
* The log-mel is always computed in float32 (precision of ``log``); only the backbones run in the requested dtype.

``mlx`` is optional: importing this module never fails without it (``is_mlx_available()``).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:  # optional dependency (Apple Silicon)
    import mlx.core as mx
except Exception:  # noqa: BLE001 - any import failure means "backend unavailable"
    mx = None  # type: ignore[assignment]

__all__ = ["CausalLogMelMLX", "RMVPEStudentMLX", "ContentStudentMLX", "DualFrontendMLX", "is_mlx_available",
           "slaney_mel_filterbank"]

SR = 16000
HOP = 160
WIN = 640
N_FFT = 1024
N_MELS = 128
FRAME_MS = 10
N_BINS = 360
CENTS_BASE = 1997.3794084376191
CONTENT_DIM = 768
DEFAULT_DILATIONS = (1, 2, 4, 8, 16, 1, 2, 4, 8, 16)
LN_EPS = 1e-5


def is_mlx_available() -> bool:
    return mx is not None


def _dtype(name):
    if not isinstance(name, str):
        return name
    return {"float32": mx.float32, "fp32": mx.float32, "float16": mx.float16, "fp16": mx.float16,
            "bfloat16": mx.bfloat16, "bf16": mx.bfloat16}[name]


def _np(t) -> np.ndarray:
    """torch tensor / numpy / mx array -> float32 numpy."""
    if hasattr(t, "detach"):
        t = t.detach().cpu().float().numpy()
    return np.asarray(t, dtype=np.float32)


def _arr(t, dtype) -> "mx.array":
    return mx.array(_np(t)).astype(dtype)


# ===================================================================================== log-mel
def slaney_mel_filterbank(n_freqs: int = N_FFT // 2 + 1, f_min: float = 30.0, f_max: float = 8000.0,
                          n_mels: int = N_MELS, sample_rate: int = SR) -> np.ndarray:
    """Slaney-scale / Slaney-normalised mel filterbank ``[n_freqs, n_mels]`` (== ``torchaudio.functional.melscale_fbanks``)."""
    f_sp, min_log_hz = 200.0 / 3.0, 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def hz2mel(f):
        f = np.asarray(f, dtype=np.float64)
        return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-12) / min_log_hz) / logstep, f / f_sp)

    def mel2hz(m):
        m = np.asarray(m, dtype=np.float64)
        return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)

    all_freqs = np.linspace(0, sample_rate // 2, n_freqs)
    f_pts = mel2hz(np.linspace(float(hz2mel(f_min)), float(hz2mel(f_max)), n_mels + 2))
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - all_freqs[:, None]
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))
    fb *= (2.0 / (f_pts[2:n_mels + 2] - f_pts[:n_mels]))[None, :]
    return fb.astype(np.float32)


class CausalLogMelMLX:
    """Trailing zero-lookahead 128-bin Slaney log-mel; frame ``t`` = Hann(640) over original samples ``[160t-480, 160(t+1))``.

    The windowed zero-padded 1024-point real DFT of the 640-sample frame is one ``[640, 2*513]`` matmul (Hann window folded
    into the matrix) - exact, no FFT kernel launches, and the frames are assembled by 4 shifted views of ``[B, n+3, 160]``.
    """

    history = WIN - HOP  # 480

    def __init__(self, fb: Optional[np.ndarray] = None, compile_model: bool = True):
        n = np.arange(WIN, dtype=np.float64)[:, None]
        k = np.arange(N_FFT // 2 + 1, dtype=np.float64)[None, :]
        hann = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(WIN) / WIN))[:, None]
        ang = 2.0 * np.pi * n * k / N_FFT
        dft = np.concatenate((hann * np.cos(ang), -hann * np.sin(ang)), axis=1).astype(np.float32)  # [640, 1026]
        self.dft = mx.array(dft)
        self.fb = mx.array(slaney_mel_filterbank() if fb is None else _np(fb))
        self._n_freq = N_FFT // 2 + 1
        self._compiled = mx.compile(self._step) if compile_model else self._step

    @classmethod
    def from_torch(cls, torch_mel, compile_model: bool = True) -> "CausalLogMelMLX":
        """Take the exact filterbank buffer out of a PyTorch ``CausalLogMel``."""
        return cls(fb=_np(torch_mel.fb), compile_model=compile_model)

    # ---- pure functions
    def from_padded(self, xp: "mx.array") -> "mx.array":
        """``xp`` [B, 480 + n*160] float -> [B, n, 128] float32 (the sample count must be ``480 + n*160``)."""
        B, L = xp.shape
        n = (L - self.history) // HOP
        blk = xp.astype(mx.float32)[:, : (n + 3) * HOP].reshape(B, n + 3, HOP)
        frames = mx.concatenate([blk[:, i:i + n] for i in range(4)], axis=-1)           # [B, n, 640]
        y = frames @ self.dft
        re, im = y[..., :self._n_freq], y[..., self._n_freq:]
        mag = mx.sqrt(re * re + im * im)
        mel = mag @ self.fb
        return (mx.log(mx.maximum(mel, 1e-5)) + 5.0) / 5.0

    def _step(self, pcm: "mx.array", chunk: "mx.array"):
        x = mx.concatenate((pcm, chunk.astype(mx.float32)), axis=1)
        return self.from_padded(x), x[:, -self.history:]

    # ---- API
    def init_state(self, batch: int = 1) -> "mx.array":
        return mx.zeros((batch, self.history), dtype=mx.float32)

    def __call__(self, w16: "mx.array") -> "mx.array":
        """Batch: [B, N] (or [N]) -> [B, N // 160, 128] with the 480-sample zero left pad."""
        w16 = mx.array(w16) if not isinstance(w16, mx.array) else w16
        if w16.ndim == 1:
            w16 = w16[None]
        n = w16.shape[1] // HOP
        w16 = w16[:, : n * HOP]
        return self.from_padded(mx.concatenate((mx.zeros((w16.shape[0], self.history), mx.float32),
                                                w16.astype(mx.float32)), axis=1))

    def step(self, w16_chunk: "mx.array", pcm: "mx.array"):
        """Feed any number of samples; returns ``(mel [B, m, 128], new_pcm)``; ``m == 0`` until 160 new samples exist.

        Aligned chunks (``pcm`` is the bare 480-sample history and the chunk is a multiple of 160 samples) use the compiled
        fixed-shape graph; ragged chunks fall back to the eager path."""
        if w16_chunk.ndim == 1:
            w16_chunk = w16_chunk[None]
        if pcm.shape[1] == self.history and w16_chunk.shape[1] % HOP == 0 and w16_chunk.shape[1] > 0:
            return self._compiled(pcm, w16_chunk)
        x = mx.concatenate((pcm, w16_chunk.astype(mx.float32)), axis=1)
        nf = max(0, (x.shape[1] - self.history) // HOP)
        if nf == 0:
            return mx.zeros((x.shape[0], 0, N_MELS), mx.float32), x
        return self.from_padded(x[:, : nf * HOP + self.history]), x[:, nf * HOP:]


# ===================================================================================== shared building blocks
def _ln(x, p, name):
    return mx.fast.layer_norm(x, p[name + ".w"], p[name + ".b"], LN_EPS)


def _lin(x, p, name):
    return mx.addmm(p[name + ".b"], x, p[name + ".wt"])


def _depthwise(xc, w, b, n: int, kernel: int, dilation: int):
    """Causal depthwise conv: ``xc`` [B, pad + n, C] (cache ++ new) -> [B, n, C]; ``w`` [K, C]."""
    y = xc[:, 0:n] * w[0]
    for k in range(1, kernel):
        y = y + xc[:, k * dilation:k * dilation + n] * w[k]
    return y + b


def _gelu(x):
    return x * 0.5 * (1.0 + mx.erf(x * 0.7071067811865476))


def _load_lin(p, sd, key, name, dt):
    p[name + ".wt"] = _arr(sd[key + ".weight"], dt).T
    p[name + ".wt"] = mx.contiguous(p[name + ".wt"])
    p[name + ".b"] = _arr(sd[key + ".bias"], dt)


def _load_ln(p, sd, key, name, dt):
    p[name + ".w"] = _arr(sd[key + ".weight"], dt)
    p[name + ".b"] = _arr(sd[key + ".bias"], dt)


def _load_dw(p, sd, key, name, dt):
    w = _np(sd[key + ".weight"])          # [C, 1, K]
    p[name + ".w"] = mx.array(np.ascontiguousarray(w[:, 0, :].T)).astype(dt)   # [K, C]
    p[name + ".b"] = _arr(sd[key + ".bias"], dt)


def _load_torch_ckpt(path: str):
    import torch  # noqa: PLC0415 - only needed to unpickle a checkpoint
    return torch.load(path, map_location="cpu", weights_only=True)


# ===================================================================================== RMVPE student
class RMVPEStudentMLX:
    """MLX port of ``RMVPEStudent`` (3.16 M): Linear(128,256)+LN -> 10 causal dilated depthwise ConvNeXt blocks -> heads."""

    def __init__(self, params: Dict[str, "mx.array"], config: Dict[str, Any], dtype="float32",
                 compile_model: bool = True, mel: Optional[CausalLogMelMLX] = None):
        self.p = params
        self.cfg = dict(config)
        self.dtype = _dtype(dtype)
        self.width = int(config["width"])
        self.blocks = int(config["blocks"])
        self.kernel = int(config.get("kernel", 5))
        self.lookaheads_ms = tuple(int(m) for m in config["lookaheads_ms"])
        dil = config.get("dilations")
        self.dilations = tuple(dil) if dil is not None else tuple(DEFAULT_DILATIONS[i % 10] for i in range(self.blocks))
        self.pads = tuple((self.kernel - 1) * d for d in self.dilations)
        self.compile_model = compile_model
        self.mel = mel if mel is not None else CausalLogMelMLX(compile_model=compile_model)
        cents = 20.0 * np.arange(N_BINS, dtype=np.float32) + np.float32(CENTS_BASE)
        self._cents_pad = mx.array(np.pad(cents, (4, 4)))
        self._offsets = mx.arange(-4, 5, dtype=mx.int32)
        self._cores: Dict[Tuple[int, bool], Any] = {}

    # ---- construction
    @classmethod
    def from_torch_state_dict(cls, sd, config, dtype="float32", compile_model=True, mel=None) -> "RMVPEStudentMLX":
        dt = _dtype(dtype)
        cfg = dict(config)
        p: Dict[str, mx.array] = {}
        _load_lin(p, sd, "stem", "stem", dt)
        _load_ln(p, sd, "stem_norm", "stem_norm", dt)
        for i in range(int(cfg["blocks"])):
            b = f"blocks.{i}"
            _load_dw(p, sd, f"{b}.dw", f"b{i}.dw", dt)
            _load_ln(p, sd, f"{b}.norm", f"b{i}.norm", dt)
            _load_lin(p, sd, f"{b}.pw1", f"b{i}.pw1", dt)
            _load_lin(p, sd, f"{b}.pw2", f"b{i}.pw2", dt)
            p[f"b{i}.gamma"] = _arr(sd[f"{b}.gamma"], dt)
        for j in range(len(cfg["lookaheads_ms"])):
            h = f"heads.{j}"
            _load_ln(p, sd, f"{h}.norm", f"h{j}.norm", dt)
            _load_lin(p, sd, f"{h}.fc1", f"h{j}.fc1", dt)
            _load_lin(p, sd, f"{h}.fc2", f"h{j}.fc2", dt)
        mx.eval(p)
        return cls(p, cfg, dtype, compile_model, mel)

    @classmethod
    def from_checkpoint(cls, ckpt_path: str, dtype="float32", compile_model=True, mel=None, key: str = "model"):
        ck = _load_torch_ckpt(ckpt_path)
        cfg = dict(ck["config"])
        cfg["lookaheads_ms"] = tuple(cfg["lookaheads_ms"])
        return cls.from_torch_state_dict(ck[key], cfg, dtype, compile_model, mel)

    # ---- helpers
    def delay_frames(self, lookahead_ms: int) -> int:
        return int(lookahead_ms) // FRAME_MS

    def head_index(self, lookahead_ms: int) -> int:
        try:
            return self.lookaheads_ms.index(int(lookahead_ms))
        except ValueError:
            raise ValueError(f"lookahead_ms={lookahead_ms} not in configured heads {self.lookaheads_ms}") from None

    # ---- graph
    def _backbone(self, mel, conv: List["mx.array"]):
        p = self.p
        n = mel.shape[1]
        x = _ln(_lin(mel.astype(self.dtype), p, "stem"), p, "stem_norm")
        new = []
        for i in range(self.blocks):
            xc = mx.concatenate((conv[i], x), axis=1)
            new.append(xc[:, -self.pads[i]:])
            y = _depthwise(xc, p[f"b{i}.dw.w"], p[f"b{i}.dw.b"], n, self.kernel, self.dilations[i])
            y = _lin(_gelu_silu(_lin(_ln(y, p, f"b{i}.norm"), p, f"b{i}.pw1")), p, f"b{i}.pw2")
            x = x + p[f"b{i}.gamma"] * y
        return x, new

    def _head(self, h, j: int):
        p = self.p
        o = _lin(_silu(_lin(_ln(h, p, f"h{j}.norm"), p, f"h{j}.fc1")), p, f"h{j}.fc2")
        return o[..., :N_BINS], o[..., N_BINS]

    def decode(self, sal, uvl):
        """9-bin weighted-cent decode (``RMVPEStudent.analyze`` with ``use_uv_head`` and no gap fill) -> ``(hz, uv, conf)``."""
        p = mx.sigmoid(sal.astype(mx.float32))
        conf = mx.max(p, axis=-1)
        center = mx.argmax(p, axis=-1).astype(mx.int32)
        pp = mx.pad(p, [(0, 0), (0, 0), (4, 4)])
        idx = (center + 4)[..., None] + self._offsets
        w = mx.take_along_axis(pp, idx, axis=-1)
        c = self._cents_pad[idx]
        cents = mx.sum(w * c, axis=-1) / mx.maximum(mx.sum(w, axis=-1), 1e-8)
        hz = 10.0 * mx.power(2.0, cents / 1200.0)
        uv = (mx.sigmoid(uvl.astype(mx.float32)) >= 0.5).astype(mx.float32)
        hz = mx.clip(mx.where(uv > 0.5, hz, 150.0), 50.0, 1100.0)
        return hz, uv, conf

    def _core(self, j: int, decode: bool):
        key = (j, decode)
        if key not in self._cores:
            def fn(mel, conv):
                h, new = self._backbone(mel, conv)
                sal, uvl = self._head(h, j)
                if decode:
                    return self.decode(sal, uvl), new
                return (sal, uvl), new
            self._cores[key] = mx.compile(fn) if self.compile_model else fn
        return self._cores[key]

    # ---- streaming API
    def init_state(self, batch: int = 1) -> dict:
        return {"pcm": self.mel.init_state(batch),
                "conv": [mx.zeros((batch, pad, self.width), self.dtype) for pad in self.pads],
                "n_states": 0, "n_emitted": 0, "last": None}

    def step_from_mel(self, mel_chunk: "mx.array", state: dict, lookahead_ms: int = 20, decode: bool = False):
        """``mel_chunk`` [B, n, 128] fresh log-mel frames (from a shared :class:`CausalLogMelMLX`) -> outputs for the
        frames that became final (arrays, lazily evaluated; ``m = n`` once the lookahead is filled, ``m < n`` while filling):

        * ``decode=False``: ``(salience_logits [B, m, 360], uv_logits [B, m])``
        * ``decode=True`` : ``(hz [B, m], uv [B, m], conf [B, m])`` (150 Hz when unvoiced, clamped 50..1100, no gap fill)
        """
        n = mel_chunk.shape[1]
        d = self.delay_frames(lookahead_ms)
        j = self.head_index(lookahead_ms)
        out, state["conv"] = self._core(j, decode)(mel_chunk, state["conv"])
        # keep the last backbone state's head output for flush(): re-derive lazily from the last output frame
        state["last"] = tuple(o[:, -1:] for o in out)
        drop = max(0, min(n, d - state["n_states"]))
        state["n_states"] += n
        state["n_emitted"] += n - drop
        if drop:
            out = tuple(o[:, drop:] for o in out)
        return out

    def step(self, w16_chunk, state: dict, lookahead_ms: int = 20, decode: bool = False):
        """Feed any number of new 16 kHz samples (``[B, N]`` or ``[N]``); see :meth:`step_from_mel` for the outputs."""
        if not isinstance(w16_chunk, mx.array):
            w16_chunk = mx.array(np.asarray(w16_chunk, dtype=np.float32))
        mel, state["pcm"] = self.mel.step(w16_chunk, state["pcm"])
        if mel.shape[1] == 0:
            B = mel.shape[0]
            return ((mx.zeros((B, 0), mx.float32),) * 3) if decode else (mx.zeros((B, 0, N_BINS), self.dtype),
                                                                        mx.zeros((B, 0), self.dtype))
        return self.step_from_mel(mel, state, lookahead_ms, decode)

    def flush(self, state: dict, lookahead_ms: int = 20, decode: bool = False):
        """End of stream: the pending ``d`` frames all clamp to the last backbone state."""
        d = self.delay_frames(lookahead_ms)
        pending = state["n_states"] - state["n_emitted"]
        last = state["last"]
        if pending <= 0 or last is None:
            B = state["conv"][0].shape[0]
            return ((mx.zeros((B, 0), mx.float32),) * 3) if decode else (mx.zeros((B, 0, N_BINS), self.dtype),
                                                                        mx.zeros((B, 0), self.dtype))
        assert pending <= d or d == 0
        out = tuple(mx.repeat(o, pending, axis=1) for o in last)
        state["n_emitted"] += pending
        return out

    # ---- batch API
    def forward_from_mel(self, mel: "mx.array", lookahead_ms: int = 0, decode: bool = False):
        """Whole utterance (``T`` frames) -> ``T`` outputs; frame ``t`` uses state ``min(t + d, T - 1)``."""
        st = self.init_state(mel.shape[0])
        d = self.delay_frames(lookahead_ms)
        j = self.head_index(lookahead_ms)
        T = mel.shape[1]
        h, _ = self._backbone(mel, st["conv"])
        idx = mx.minimum(mx.arange(T) + d, T - 1)
        sal, uvl = self._head(h[:, idx], j)
        return self.decode(sal, uvl) if decode else (sal, uvl)

    def forward(self, w16, lookahead_ms: int = 0, decode: bool = False):
        w16 = w16 if isinstance(w16, mx.array) else mx.array(np.asarray(w16, dtype=np.float32))
        return self.forward_from_mel(self.mel(w16), lookahead_ms, decode)

    def warmup(self, n_frames: int = 1, lookahead_ms: int = 20, decode: bool = True, batch: int = 1) -> None:
        st = self.init_state(batch)
        mel = mx.zeros((batch, n_frames, N_MELS), mx.float32)
        for _ in range(3):
            mx.eval(self.step_from_mel(mel, st, lookahead_ms, decode))


def _silu(x):
    return x * mx.sigmoid(x)


def _gelu_silu(x):  # ConvNeXt block uses SiLU
    return _silu(x)


def _frame_gn2d(x, w, b, groups: int = 8, eps: float = 1e-5):
    """Per-frame GroupNorm2d on NHWC [B, T, F, C] (zero temporal mixing, exact match to PyTorch FrameGroupNorm2d)."""
    B, T, Fdim, C = x.shape
    dt = x.dtype
    y = x.astype(mx.float32).reshape(B, T, Fdim, groups, C // groups)
    mu = mx.mean(y, axis=(2, 4), keepdims=True)
    var = mx.mean((y - mu) ** 2, axis=(2, 4), keepdims=True)
    y = ((y - mu) * mx.rsqrt(var + eps)).reshape(B, T, Fdim, C)
    return (y * w.astype(mx.float32) + b.astype(mx.float32)).astype(dt)


def _load_conv2d(p: dict, sd: dict, src: str, dst: str, dt) -> None:
    # PyTorch Conv2d weight: [Cout, Cin, kT, kF] -> MLX conv2d: [Cout, kT, kF, Cin]
    w = _np(sd[f"{src}.weight"]).transpose(0, 2, 3, 1)
    p[f"{dst}.w"] = mx.array(w).astype(dt)
    p[f"{dst}.b"] = _arr(sd[f"{src}.bias"], dt)


# ===================================================================================== Content student
class ContentStudentMLX:
    """MLX port of ``ContentStudent`` (v2 linear stem or v3 causal Conv2d mel stem): pre-LN causal Transformer blocks
    and 768-d delayed heads."""

    def __init__(self, params: Dict[str, "mx.array"], config: Dict[str, Any], dtype="float32",
                 compile_model: bool = True, mel: Optional[CausalLogMelMLX] = None):
        self.p = params
        self.cfg = dict(config)
        self.dtype = _dtype(dtype)
        self.dim = int(config["dim"])
        self.blocks = int(config["blocks"])
        self.heads_n = int(config["heads"])
        self.head_dim = self.dim // self.heads_n
        self.window = int(config["window_frames"])
        self.pos_kernel = int(config["pos_kernel"])
        self.pos_pad = self.pos_kernel - 1
        self.lookaheads_ms = tuple(int(m) for m in config["lookaheads_ms"])
        self.n_mels = int(config.get("n_mels", N_MELS))
        self.stem_type = str(config.get("stem_type", "linear"))
        self.compile_model = compile_model
        self.mel = mel if mel is not None else CausalLogMelMLX(compile_model=compile_model)
        self._cores: Dict[int, Any] = {}

    @classmethod
    def from_torch_state_dict(cls, sd, config, dtype="float32", compile_model=True, mel=None) -> "ContentStudentMLX":
        dt = _dtype(dtype)
        cfg = dict(config)
        p: Dict[str, mx.array] = {}
        stem_type = str(cfg.get("stem_type", "linear"))
        if stem_type == "conv2d":
            for k in (1, 2, 3):
                _load_conv2d(p, sd, f"stem.c{k}", f"stem.c{k}", dt)
                _load_ln(p, sd, f"stem.n{k}", f"stem.n{k}", dt)
            _load_lin(p, sd, "stem.proj", "stem.proj", dt)
            _load_ln(p, sd, "stem.norm", "stem.norm", dt)
        else:
            _load_lin(p, sd, "stem", "stem", dt)
            _load_ln(p, sd, "stem_norm", "stem_norm", dt)
        for i in range(int(cfg["blocks"])):
            b = f"blocks.{i}"
            _load_ln(p, sd, f"{b}.norm_pos", f"b{i}.norm_pos", dt)
            _load_dw(p, sd, f"{b}.pos", f"b{i}.pos", dt)
            _load_ln(p, sd, f"{b}.norm_attn", f"b{i}.norm_attn", dt)
            _load_lin(p, sd, f"{b}.attn.qkv", f"b{i}.qkv", dt)
            _load_lin(p, sd, f"{b}.attn.proj", f"b{i}.proj", dt)
            _load_ln(p, sd, f"{b}.norm_ffn", f"b{i}.norm_ffn", dt)
            _load_lin(p, sd, f"{b}.fc1", f"b{i}.fc1", dt)
            _load_lin(p, sd, f"{b}.fc2", f"b{i}.fc2", dt)
            p[f"b{i}.gamma_attn"] = _arr(sd[f"{b}.gamma_attn"], dt)
            p[f"b{i}.gamma_ffn"] = _arr(sd[f"{b}.gamma_ffn"], dt)
        for j in range(len(cfg["lookaheads_ms"])):
            _load_ln(p, sd, f"heads.{j}.norm", f"h{j}.norm", dt)
            _load_lin(p, sd, f"heads.{j}.fc", f"h{j}.fc", dt)
        mx.eval(p)
        return cls(p, cfg, dtype, compile_model, mel)

    @classmethod
    def from_checkpoint(cls, ckpt_path: str, dtype="float32", compile_model=True, mel=None, key: str = "model"):
        ck = _load_torch_ckpt(ckpt_path)
        cfg = dict(ck["config"])
        cfg["lookaheads_ms"] = tuple(cfg["lookaheads_ms"])
        return cls.from_torch_state_dict(ck[key], cfg, dtype, compile_model, mel)

    def delay_frames(self, lookahead_ms: int) -> int:
        return int(lookahead_ms) // FRAME_MS

    def head_index(self, lookahead_ms: int) -> int:
        try:
            return self.lookaheads_ms.index(int(lookahead_ms))
        except ValueError:
            raise ValueError(f"lookahead_ms={lookahead_ms} not in configured heads {self.lookaheads_ms}") from None

    # ---- graph
    def _backbone(self, mel, st):
        """``mel`` [B, n, 128]; ``st`` = {"conv": [L x [B,6,C]], "k": [L x [B,H,W,hd]], "v": [...], "nv": int32 scalar}."""
        p = self.p
        B, n, _ = mel.shape
        H, hd, W = self.heads_n, self.head_dim, self.window
        nv = st["nv"]
        # band-causal mask over keys = [W cached | n new]; query i (global W + i) sees keys j in (i, W + i]; cached slots
        # that were never filled (j < W - nv) are hidden.
        qi = mx.arange(n)[:, None]
        kj = mx.arange(W + n)[None, :]
        mask = (kj > qi) & (kj <= W + qi) & (kj >= (W - nv))
        scale = 1.0 / math.sqrt(hd)
        stem_new = None
        if self.stem_type == "conv2d":
            x2d = mel.astype(self.dtype)[:, :, :, None]  # [B, n, F, 1]
            stem_new = []
            for idx_s, (k_name, fpad) in enumerate((("c1", 2), ("c2", 2), ("c3", 1))):
                xc = mx.concatenate((st["stem"][idx_s], x2d), axis=1)  # [B, 2+n, F, C]
                stem_new.append(xc[:, -2:])
                n_name = f"n{idx_s + 1}"
                x2d = mx.conv2d(xc, p[f"stem.{k_name}.w"], stride=(1, 2), padding=(0, fpad)) + p[f"stem.{k_name}.b"]
                x2d = _silu(_frame_gn2d(x2d, p[f"stem.{n_name}.w"], p[f"stem.{n_name}.b"], groups=8))
            # Match PyTorch [B, C, T, F] -> permute(0, 2, 1, 3) -> [B, T, C*F]
            x = x2d.transpose(0, 1, 3, 2).reshape(B, n, -1)
            x = _ln(_lin(x, p, "stem.proj"), p, "stem.norm")
        else:
            x = _ln(_lin(mel.astype(self.dtype), p, "stem"), p, "stem_norm")
        conv_new, k_new, v_new = [], [], []
        for i in range(self.blocks):
            y = _ln(x, p, f"b{i}.norm_pos")
            yc = mx.concatenate((st["conv"][i], y), axis=1)
            conv_new.append(yc[:, -self.pos_pad:])
            x = x + _depthwise(yc, p[f"b{i}.pos.w"], p[f"b{i}.pos.b"], n, self.pos_kernel, 1)
            a = _ln(x, p, f"b{i}.norm_attn")
            qkv = _lin(a, p, f"b{i}.qkv").reshape(B, n, 3, H, hd).transpose(2, 0, 3, 1, 4)   # [3, B, H, n, hd]
            q, k, v = qkv[0], qkv[1], qkv[2]
            K = mx.concatenate((st["k"][i], k), axis=2)
            V = mx.concatenate((st["v"][i], v), axis=2)
            k_new.append(K[:, :, -W:])
            v_new.append(V[:, :, -W:])
            o = mx.fast.scaled_dot_product_attention(q, K, V, scale=scale, mask=mask)
            o = o.transpose(0, 2, 1, 3).reshape(B, n, H * hd)
            x = x + p[f"b{i}.gamma_attn"] * _lin(o, p, f"b{i}.proj")
            f = _lin(_gelu(_lin(_ln(x, p, f"b{i}.norm_ffn"), p, f"b{i}.fc1")), p, f"b{i}.fc2")
            x = x + p[f"b{i}.gamma_ffn"] * f
        nv_new = mx.minimum(nv + n, W)
        new_st = {"conv": conv_new, "k": k_new, "v": v_new, "nv": nv_new}
        if stem_new is not None:
            new_st["stem"] = stem_new
        return x, new_st

    def _head(self, h, j: int):
        return _lin(_ln(h, self.p, f"h{j}.norm"), self.p, f"h{j}.fc")

    def _core(self, j: int):
        if j not in self._cores:
            def fn(mel, st):
                h, new = self._backbone(mel, st)
                return self._head(h, j), new
            self._cores[j] = mx.compile(fn) if self.compile_model else fn
        return self._cores[j]

    # ---- streaming API
    def init_state(self, batch: int = 1) -> dict:
        z = lambda *s: mx.zeros(s, self.dtype)  # noqa: E731
        H, hd, W = self.heads_n, self.head_dim, self.window
        core = {"conv": [z(batch, self.pos_pad, self.dim) for _ in range(self.blocks)],
                "k": [z(batch, H, W, hd) for _ in range(self.blocks)],
                "v": [z(batch, H, W, hd) for _ in range(self.blocks)],
                "nv": mx.array(0, dtype=mx.int32)}
        if self.stem_type == "conv2d":
            core["stem"] = [
                z(batch, 2, self.n_mels, 1),
                z(batch, 2, self.n_mels // 2, 32),
                z(batch, 2, self.n_mels // 4, 64),
            ]
        return {"pcm": self.mel.init_state(batch), "core": core,
                "n_states": 0, "n_emitted": 0, "last": None}

    def step_from_mel(self, mel_chunk: "mx.array", state: dict, lookahead_ms: int = 20) -> "mx.array":
        """``mel_chunk`` [B, n, 128] -> ``[B, m, 768]`` for the frames that became final (``m = n`` once lookahead is filled)."""
        n = mel_chunk.shape[1]
        d = self.delay_frames(lookahead_ms)
        out, state["core"] = self._core(self.head_index(lookahead_ms))(mel_chunk, state["core"])
        state["last"] = out[:, -1:]
        drop = max(0, min(n, d - state["n_states"]))
        state["n_states"] += n
        state["n_emitted"] += n - drop
        return out[:, drop:] if drop else out

    def step(self, w16_chunk, state: dict, lookahead_ms: int = 20) -> "mx.array":
        if not isinstance(w16_chunk, mx.array):
            w16_chunk = mx.array(np.asarray(w16_chunk, dtype=np.float32))
        mel, state["pcm"] = self.mel.step(w16_chunk, state["pcm"])
        if mel.shape[1] == 0:
            return mx.zeros((mel.shape[0], 0, CONTENT_DIM), self.dtype)
        return self.step_from_mel(mel, state, lookahead_ms)

    def flush(self, state: dict, lookahead_ms: int = 20) -> "mx.array":
        pending = state["n_states"] - state["n_emitted"]
        last = state["last"]
        if pending <= 0 or last is None:
            return mx.zeros((state["core"]["conv"][0].shape[0], 0, CONTENT_DIM), self.dtype)
        state["n_emitted"] += pending
        return mx.repeat(last, pending, axis=1)

    # ---- batch API
    def forward_from_mel(self, mel: "mx.array", lookahead_ms: int = 20) -> "mx.array":
        st = self.init_state(mel.shape[0])
        d = self.delay_frames(lookahead_ms)
        T = mel.shape[1]
        h, _ = self._backbone(mel, st["core"])
        idx = mx.minimum(mx.arange(T) + d, T - 1)
        return self._head(h[:, idx], self.head_index(lookahead_ms))

    def forward(self, w16, lookahead_ms: int = 20) -> "mx.array":
        w16 = w16 if isinstance(w16, mx.array) else mx.array(np.asarray(w16, dtype=np.float32))
        return self.forward_from_mel(self.mel(w16), lookahead_ms)

    def warmup(self, n_frames: int = 1, lookahead_ms: int = 20, batch: int = 1) -> None:
        st = self.init_state(batch)
        mel = mx.zeros((batch, n_frames, N_MELS), mx.float32)
        for _ in range(3):
            mx.eval(self.step_from_mel(mel, st, lookahead_ms))


# ===================================================================================== both frontends, one log-mel
class DualFrontendMLX:
    """Shared :class:`CausalLogMelMLX` feeding an :class:`RMVPEStudentMLX` and a :class:`ContentStudentMLX`."""

    def __init__(self, rmvpe: RMVPEStudentMLX, content: ContentStudentMLX, mel: Optional[CausalLogMelMLX] = None):
        self.mel = mel if mel is not None else rmvpe.mel
        rmvpe.mel = content.mel = self.mel
        self.rmvpe, self.content = rmvpe, content

    def init_state(self, batch: int = 1) -> dict:
        return {"pcm": self.mel.init_state(batch), "rmvpe": self.rmvpe.init_state(batch),
                "content": self.content.init_state(batch)}

    def step(self, w16_chunk, state: dict, rmvpe_lookahead_ms: int = 20, content_lookahead_ms: int = 20,
             decode: bool = True):
        """-> ``(rmvpe_outputs, content_features)`` (see the two ``step_from_mel`` methods); mel computed once."""
        if not isinstance(w16_chunk, mx.array):
            w16_chunk = mx.array(np.asarray(w16_chunk, dtype=np.float32))
        mel, state["pcm"] = self.mel.step(w16_chunk, state["pcm"])
        if mel.shape[1] == 0:
            return None, None
        return (self.rmvpe.step_from_mel(mel, state["rmvpe"], rmvpe_lookahead_ms, decode),
                self.content.step_from_mel(mel, state["content"], content_lookahead_ms))
