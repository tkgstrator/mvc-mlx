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

/// Result of `MVCEngine.loadModels`: which voices are usable and which were skipped (voice key -> human-readable reason).
public struct MVCEngineLoadReport: Sendable, Equatable {
    public let loadedVoices: [String]
    public let activeVoice: String
    public let skippedVoices: [String: String]
    /// Why each skipped voice was skipped (same keys as `skippedVoices`).
    public let skippedKinds: [String: MVCVoiceSkipKind]

    public init(loadedVoices: [String], activeVoice: String, skippedVoices: [String: String], skippedKinds: [String: MVCVoiceSkipKind] = [:]) {
        self.loadedVoices = loadedVoices
        self.activeVoice = activeVoice
        self.skippedVoices = skippedVoices
        self.skippedKinds = skippedKinds
    }
}

/// Coarse category of a voice that could not be loaded (drives distinct user-facing messages).
public enum MVCVoiceSkipKind: String, Sendable, Equatable {
    /// The required base checkpoint is not installed / not supplied.
    case missingBase
    /// A base was supplied but does not match the adapter's recorded provenance (SHA-256 / filename).
    case baseMismatch
    /// The voice file (or its provenance / weights) is corrupt, malformed or otherwise invalid.
    case invalidFile

    public static func classify(_ error: Error) -> MVCVoiceSkipKind {
        switch error as? MVCAdapterBaseError {
        case .baseRequired, .baseMissing: return .missingBase
        case .provenanceMismatch, .baseNameMismatch: return .baseMismatch
        case .malformedProvenance, .none: return .invalidFile
        }
    }
}

/// Thrown by `MVCEngine.loadModels` when NO voice could be loaded; carries every per-voice reason so callers can still
/// surface them (instead of only the first error).
public struct MVCNoLoadableVoiceError: LocalizedError, Sendable, Equatable {
    public let skippedVoices: [String: String]
    public let skippedKinds: [String: MVCVoiceSkipKind]

    public var errorDescription: String? {
        let items = skippedVoices.sorted { $0.key < $1.key }
        if items.count == 1, let only = items.first { return only.value }
        return "No loadable MVC v6 voice: " + items.map { "\($0.key): \($0.value)" }.joined(separator: " / ")
    }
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
