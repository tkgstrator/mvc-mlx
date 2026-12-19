import Foundation

public enum MVCConvertMode: String, CaseIterable, Identifiable, Sendable {
    case offline
    case stream
    public var id: String { rawValue }
    public var label: String {
        switch self {
        case .offline: return "Offline 48k"
        case .stream: return "Online Stream"
        }
    }
}

public struct MVCEngineConfig: Sendable, Equatable {
    /// Latency preset key (ms). Unknown values snap to the nearest `MVCLatencyPreset` on `updateConfig`.
    public var latencyModeMs: Int = MVCLatencyPreset.defaultLatencyMs
    public var pitchSemitones: Double = 0.0
    public var targetHz: Double = 285.0
    public var noiseGateDb: Double = -60.0
    public var gateHangoverMs: Int = 240
    public var bypass: Bool = false

    public init() {}

    /// Active preset: `latencyModeMs` snapped to the nearest supported key (see `MVCLatencyPreset`).
    public var preset: MVCLatencyPreset {
        MVCLatencyPreset.nearest(to: latencyModeMs)
    }

    /// Fresh 10 ms frames per streaming step (F).
    public var chunkFrames: Int { preset.chunkFrames }
    /// 16 kHz input samples per streaming step (`chunkFrames * 160`).
    public var chunkSamplesIn: Int { preset.chunkSamplesIn }
    /// Streaming step duration in ms.
    public var chunkMs: Int { preset.chunkMs }
    /// ContentStudent lookahead head (ms) used by the live stream.
    public var frontendLookaheadMs: Int { preset.contentLookaheadMs }
    /// RMVPEStudent lookahead head (ms); 20 ms in every preset (v6 / LoRA training condition).
    public var pitchLookaheadMs: Int { preset.pitchLookaheadMs }
    /// Generator lookahead frames (L).
    public var genLookaheadFrames: Int { preset.genLookaheadFrames }
    /// Chunk + frontend lookahead + generator lookahead (ms); excludes compute and CoreAudio I/O.
    public var algorithmicLatencyMs: Int { preset.algorithmicLatencyMs }
}

public struct MVCEngineSnapshot: Sendable, Equatable {
    public let isLoaded: Bool
    public let sampleRateIn: Int
    public let sampleRateOut: Int
    public let chunkSamplesIn: Int
    public let activeVoice: String?
    public let voices: [String]
    public let config: MVCEngineConfig
    public let lastComputeMs: Double
    public let totalChunks: Int
}

/// Linear 16 kHz -> 48 kHz upsampler used by the bypass path.
func mvcUpsampleLinear16kTo48k(_ x16: [Float]) -> [Float] {
    guard !x16.isEmpty else { return [] }
    let nOut = (x16.count * MVCConstants.outSR) / MVCConstants.inSR
    var out = [Float](repeating: 0, count: nOut)
    let ratio = Double(x16.count - 1) / Double(max(1, nOut - 1))
    for i in 0..<nOut {
        let pos = Double(i) * ratio
        let lo = Int(pos)
        let hi = min(x16.count - 1, lo + 1)
        let frac = Float(pos - Double(lo))
        out[i] = x16[lo] * (1 - frac) + x16[hi] * frac
    }
    return out
}
