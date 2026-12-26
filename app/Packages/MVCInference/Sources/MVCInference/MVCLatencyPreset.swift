import Foundation

/// One streaming latency preset. The single source of truth for chunk geometry; every derived value
/// (`MVCEngineConfig.chunkSamplesIn`, UI button list, gate delay compensation) comes from this table.
///
/// Algorithmic latency = chunk (10 ms * F) + frontend lookahead (max(content head, pitch head))
/// + generator lookahead (10 ms * L). Real mouth-to-ear latency additionally includes compute time
/// and CoreAudio I/O buffering.
public struct MVCLatencyPreset: Sendable, Hashable, Identifiable {
    /// Stored preset key (equals `algorithmicLatencyMs` for every shipped preset).
    public let latencyMs: Int
    /// Fresh 10 ms frames committed per streaming step (F).
    public let chunkFrames: Int
    /// ContentStudent lookahead head in ms (shipped heads: 20 / 40).
    public let contentLookaheadMs: Int
    /// RMVPEStudent lookahead head in ms. v6 / LoRA are trained with the 20 ms pitch head: keep it 20.
    public let pitchLookaheadMs: Int
    /// Generator (MVC v6 ContPhase) lookahead frames (L).
    public let genLookaheadFrames: Int
    /// Marked experimental in the UI (no listening test backs it yet).
    public let isExperimental: Bool

    public var id: Int { latencyMs }

    public init(
        latencyMs: Int,
        chunkFrames: Int,
        contentLookaheadMs: Int,
        pitchLookaheadMs: Int = 20,
        genLookaheadFrames: Int,
        isExperimental: Bool = false,
    ) {
        self.latencyMs = latencyMs
        self.chunkFrames = chunkFrames
        self.contentLookaheadMs = contentLookaheadMs
        self.pitchLookaheadMs = pitchLookaheadMs
        self.genLookaheadFrames = genLookaheadFrames
        self.isExperimental = isExperimental
    }

    /// 16 kHz input samples per streaming step.
    public var chunkSamplesIn: Int { chunkFrames * MVCConstants.inHop }
    /// 48 kHz output samples per steady-state streaming step.
    public var chunkSamplesOut: Int { chunkFrames * MVCConstants.outHop }
    /// Chunk duration in ms.
    public var chunkMs: Int { chunkFrames * MVCConstants.frameMs }
    /// Effective frontend delay: the aligned feature stream waits for the slower of the two heads.
    public var frontendDelayMs: Int { max(contentLookaheadMs, pitchLookaheadMs) }
    /// Chunk + frontend lookahead + generator lookahead, in ms.
    public var algorithmicLatencyMs: Int {
        chunkMs + frontendDelayMs + genLookaheadFrames * MVCConstants.frameMs
    }

    /// Delay (in 10 ms frames) between an input frame entering `step()` and the output audio
    /// carrying it leaving `step()`, excluding the chunk itself. Used for noise-gate compensation.
    public var outputLagFrames: Int {
        frontendDelayMs / MVCConstants.frameMs + genLookaheadFrames
    }

    /// The same lag expressed in whole chunks (integral for every shipped preset).
    public var outputLagChunks: Int { outputLagFrames / chunkFrames }

    // MARK: - Table

    public static let ms80 = MVCLatencyPreset(latencyMs: 80, chunkFrames: 2, contentLookaheadMs: 20, genLookaheadFrames: 4)
    public static let ms100 = MVCLatencyPreset(latencyMs: 100, chunkFrames: 2, contentLookaheadMs: 40, genLookaheadFrames: 4)
    public static let ms120 = MVCLatencyPreset(latencyMs: 120, chunkFrames: 2, contentLookaheadMs: 40, genLookaheadFrames: 6)
    public static let ms200 = MVCLatencyPreset(latencyMs: 200, chunkFrames: 4, contentLookaheadMs: 40, genLookaheadFrames: 12)
    public static let ms300 = MVCLatencyPreset(
        latencyMs: 300, chunkFrames: 6, contentLookaheadMs: 40, genLookaheadFrames: 20, isExperimental: true,
    )

    /// All supported presets, ascending latency.
    public static let all: [MVCLatencyPreset] = [ms80, ms100, ms120, ms200, ms300]
    /// Supported `latencyModeMs` keys, ascending (UI button list derives from this).
    public static let supportedLatencyMs: [Int] = all.map(\.latencyMs)
    /// Default preset key (behaviour of the generator is identical to the pre-preset 120 ms mode).
    public static let defaultLatencyMs = 120
    public static let `default` = ms120

    /// Exact lookup by key.
    public static func preset(forLatencyMs ms: Int) -> MVCLatencyPreset? {
        all.first { $0.latencyMs == ms }
    }

    /// Nearest supported preset; ties resolve to the higher-latency preset (more lookahead).
    public static func nearest(to ms: Int) -> MVCLatencyPreset {
        if let exact = preset(forLatencyMs: ms) { return exact }
        var best = all[0]
        var bestDist = Int.max
        for p in all {
            let dist = abs(p.latencyMs - ms)
            if dist <= bestDist {
                best = p
                bestDist = dist
            }
        }
        return best
    }
}
