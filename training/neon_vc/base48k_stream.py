"""Engine-equivalent conversion harness for ``eval_base48k.py`` (design v2 §5.2-5.3): a line-by-line port of Swift
``MVCEngine.convertUtterance`` (``convertStreamLocked`` / ``convertOfflineLocked``) and ``MVCNoiseGate``.

Streaming (``engine_stream``): the 16 kHz input is cut into ``F * 160``-sample chunks, the last chunk zero-padded to a full
chunk; every chunk pushes a delay-compensated noise-gate decision, runs the causal frontends' ``step`` (pitch + content
FIFOs), drains ``min(len(pitch), len(content))`` frames through the stateful ``OnlinePitchTracker`` and, once more than
``L`` generator frames are pending, synthesises ``fresh = pending - L`` committed frames with ``L`` lookahead frames. End
of stream: frontends ``flush`` (pending-frame emission clamped to the last backbone state), then a forced drain that pads
the generator window with ``L`` copies of the last frame. Output is zero-padded / truncated to exactly ``3 * N16``
samples. Offline (``engine_offline``) mirrors ``convertOfflineLocked`` (no gate, same exact final length).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

IN_HOP, OUT_RATIO, CONTENT_DIM = 160, 3, 768


def _swift_round(x: float) -> float:
    return float(math.floor(x + 0.5)) if x >= 0 else -float(math.floor(-x + 0.5))


@dataclass
class GateConfig:
    threshold_db: float = -60.0  # MVCEngineConfig.noiseGateDb
    hangover_ms: int = 240  # MVCEngineConfig.gateHangoverMs


class NoiseGate:
    """Exact port of Swift ``MVCNoiseGate`` (queued per-chunk decisions applied to the 48 kHz output they carry)."""

    RAMP = 24

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.queue: List[List] = []  # [open, remaining16k]
        self.head = 0
        self.hangover = 0
        self.prev_open = True

    def push(self, pcm16: np.ndarray, threshold_db: float, hangover_ms: int) -> bool:
        x = np.asarray(pcm16, np.float32)
        sq = np.concatenate([np.array([1e-12], np.float32), x * x]).astype(np.float32)
        sum_sq = np.cumsum(sq, dtype=np.float32)[-1]  # sequential Float accumulation like Swift
        rms = np.float32(np.sqrt(np.float32(sum_sq / np.float32(max(1, x.size)))))
        db = 20.0 * math.log10(max(float(rms), float(np.float32(1e-7))))
        chunk_ms = max(10, int(_swift_round(x.size * 1000.0 / 16000.0)))
        hang = int(math.ceil(max(0, hangover_ms) / chunk_ms))
        if db >= threshold_db:
            self.hangover, is_open = hang, True
        elif self.hangover > 0:
            self.hangover, is_open = self.hangover - 1, True
        else:
            is_open = False
        if x.size:
            self.queue.append([is_open, int(x.size)])
        return is_open

    def _segment(self, y: np.ndarray, lo: int, n: int, is_open: bool) -> None:
        if not is_open:
            if self.prev_open:
                ramp = min(self.RAMP, n)
                y[lo:lo + ramp] *= (np.float32(ramp - 1) - np.arange(ramp, dtype=np.float32)) / np.float32(max(1, ramp - 1))
                y[lo + ramp:lo + n] = 0.0
            else:
                y[lo:lo + n] = 0.0
        elif not self.prev_open:
            ramp = min(self.RAMP, n)
            y[lo:lo + ramp] *= np.arange(ramp, dtype=np.float32) / np.float32(max(1, ramp - 1))
        self.prev_open = is_open

    def apply(self, y: np.ndarray) -> np.ndarray:
        y = np.array(y, np.float32, copy=True)
        pos = 0
        while pos < y.size:
            if self.head < len(self.queue):
                is_open = self.queue[self.head][0]
                ln = min(y.size - pos, self.queue[self.head][1] * OUT_RATIO)
                self.queue[self.head][1] -= (ln + OUT_RATIO - 1) // OUT_RATIO
                if self.queue[self.head][1] <= 0:
                    self.head += 1
                ln = max(1, ln)
            else:
                is_open, ln = self.prev_open, y.size - pos
            self._segment(y, pos, ln, is_open)
            pos += ln
        return y


def decode_rmvpe(sal, uvl) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``RMVPEStudent.analyze(fill_unvoiced=False)`` / Swift ``RMVPEStudentMLX.decode`` on raw head outputs."""
    import torch

    from neon_vc.mvc_rmvpe_student import cents_to_hz, decode_cents_from_probs

    p = torch.sigmoid(sal.float())
    conf, center = p.max(-1)
    hz = cents_to_hz(decode_cents_from_probs(p, center))
    uv = (torch.sigmoid(uvl.float()) >= 0.5).float()
    hz = torch.where(uv > 0.5, hz, torch.full_like(hz, 150.0)).clamp(50.0, 1100.0)
    return hz[0].cpu().numpy(), uv[0].cpu().numpy(), conf[0].cpu().numpy()


class TorchStreamFrontends:
    """Causal PyTorch students driven through their streaming ``step`` / ``flush`` API (Swift ``stepFromMel``)."""

    def __init__(self, content, rmvpe, content_la_ms: int, pitch_la_ms: int = 20, device: str = "cpu"):
        self.c, self.p, self.cla, self.pla, self.dev = content, rmvpe, int(content_la_ms), int(pitch_la_ms), device
        self.reset()

    def reset(self) -> None:
        self.cs = self.c.init_state(1, device=self.dev)
        self.ps = self.p.init_state(1, device=self.dev)

    def _out(self, sal, uvl, ph):
        hz, uv, cf = decode_rmvpe(sal, uvl) if sal.shape[1] else (np.zeros(0, np.float32),) * 3
        return (hz, uv, cf), ph[0].float().cpu().numpy()

    def step(self, chunk16: np.ndarray):
        import torch

        x = torch.from_numpy(np.asarray(chunk16, np.float32))[None].to(self.dev)
        sal, uvl = self.p.step(x, self.ps, lookahead_ms=self.pla)
        return self._out(sal, uvl, self.c.step(x, self.cs, lookahead_ms=self.cla))

    def flush(self):
        sal, uvl = self.p.flush(self.ps, lookahead_ms=self.pla)
        return self._out(sal, uvl, self.c.flush(self.cs, lookahead_ms=self.cla))


def _to_np(y) -> np.ndarray:
    try:
        import mlx.core as mx

        if isinstance(y, mx.array):
            mx.eval(y)
    except ImportError:  # pragma: no cover
        pass
    return np.asarray(np.array(y), np.float32).reshape(-1)


def _fit(y: List[np.ndarray], n: int) -> np.ndarray:
    out = np.concatenate(y) if y else np.zeros(0, np.float32)
    return np.pad(out, (0, max(0, n - out.size)))[:n].astype(np.float32)


def engine_stream(v6, fe, tracker, pcm16: np.ndarray, chunk_frames: int, gen_lookahead: int,
                  z_scale: Optional[float] = None, gate: Optional[GateConfig] = GateConfig()) -> np.ndarray:
    """``MVCEngine.convertUtterance(mode: .stream)`` -> exactly ``3 * len(pcm16)`` samples at 48 kHz."""
    x = np.asarray(pcm16, np.float32).reshape(-1)
    target = x.size * OUT_RATIO
    step_n = int(chunk_frames) * IN_HOP
    L = int(gen_lookahead)
    v6.reset()
    fe.reset()
    tracker.reset()
    g = NoiseGate()
    pitch: List[Tuple[float, float, float]] = []
    content: List[np.ndarray] = []
    gen_ph: List[np.ndarray] = []
    gen_hz: List[float] = []
    gen_uv: List[float] = []
    zkw = {} if z_scale is None else {"z_scale": z_scale}

    def push(fe_out) -> None:
        (hz, uv, cf), ph = fe_out
        pitch.extend(zip(np.asarray(hz).tolist(), np.asarray(uv).tolist(), np.asarray(cf).tolist()))
        content.extend(np.asarray(ph, np.float32).reshape(-1, CONTENT_DIM))

    def drain(force: bool) -> np.ndarray:
        m = min(len(pitch), len(content))
        if m:
            hz = np.array([pitch[i][0] for i in range(m)], np.float32)
            uv = np.array([1.0 if pitch[i][1] > 0.5 else 0.0 for i in range(m)], np.float32)
            cf = np.array([pitch[i][2] for i in range(m)], np.float32)
            shifted = tracker.step(hz, uv, cf)
            gen_ph.extend(content[:m])
            gen_hz.extend(np.asarray(shifted, np.float32).tolist())
            gen_uv.extend(uv.tolist())
            del pitch[:m], content[:m]
        avail = len(gen_ph)
        if not force:
            if avail <= L:
                return np.zeros(0, np.float32)
            fresh = avail - L
            y = v6.step(np.stack(gen_ph[:fresh + L]), np.array(gen_hz[:fresh + L], np.float32),
                        np.array(gen_uv[:fresh + L], np.float32), lookahead_frames=L, **zkw)
            del gen_ph[:fresh], gen_hz[:fresh], gen_uv[:fresh]
            return _to_np(y)
        if avail == 0:
            return np.zeros(0, np.float32)
        ph = np.stack(gen_ph + [gen_ph[-1]] * L)
        hz = np.array(gen_hz + [gen_hz[-1]] * L, np.float32)
        uv = np.array(gen_uv + [gen_uv[-1]] * L, np.float32)
        gen_ph.clear(), gen_hz.clear(), gen_uv.clear()
        return _to_np(v6.step(ph, hz, uv, lookahead_frames=L, **zkw))

    out: List[np.ndarray] = []
    for pos in range(0, x.size, step_n):
        chunk = x[pos:pos + step_n]
        if chunk.size < step_n:
            chunk = np.pad(chunk, (0, step_n - chunk.size))
        if gate is not None:
            g.push(chunk, gate.threshold_db, gate.hangover_ms)
        push(fe.step(chunk))
        y = drain(False)
        out.append(g.apply(y) if gate is not None else y)
    push(fe.flush())
    tail = drain(True)
    out.append(g.apply(tail) if gate is not None else tail)
    v6.reset()
    return _fit(out, target)


def engine_offline(v6, offline_fe: Callable, tracker, pcm16: np.ndarray, z_scale: Optional[float] = None) -> np.ndarray:
    """``MVCEngine.convertUtterance(mode: .offline)``: ``offline_fe(w16) -> (hz, uv, conf, ph40)``; exact final length."""
    x = np.asarray(pcm16, np.float32).reshape(-1)
    target = x.size * OUT_RATIO
    if x.size == 0:
        return np.zeros(0, np.float32)
    hz, uv, cf, ph = offline_fe(x)
    n = min(len(hz), len(ph))
    if n == 0:
        return np.zeros(target, np.float32)
    uvb = (np.asarray(uv[:n]) > 0.5).astype(np.float32)
    tracker.reset()
    f0 = tracker.step(np.asarray(hz[:n], np.float32), uvb, np.asarray(cf[:n], np.float32))
    y = v6.forward(np.asarray(ph[:n], np.float32), f0, uvb, **({} if z_scale is None else {"z_scale": z_scale}))
    return _fit([_to_np(y)], target)


def preset_table() -> Sequence[Tuple[str, int, int, int]]:
    """Swift ``MVCLatencyPreset`` table: ``(name, chunk F, content lookahead ms, generator lookahead L)``."""
    return (("ms80", 2, 20, 4), ("ms100", 2, 40, 4), ("ms120", 2, 40, 6), ("ms200", 4, 40, 12), ("ms300", 6, 40, 20))
