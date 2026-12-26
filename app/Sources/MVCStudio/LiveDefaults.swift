import Foundation
import MVCInference

/// Single source of truth for every live-control default and range shown in the UI.
/// Engine-owned values come straight from `MVCEngineConfig()`, so a change in the inference
/// package flows into the "デフォルトに戻す" affordances automatically.
enum LiveDefaults {
    private static let engineConfig = MVCEngineConfig()

    // MARK: Engine config (latency / pitch / gate / target F0)

    /// Latency modes offered by the quick-adjust buttons; derived from the engine's preset table
    /// (`MVCLatencyPreset`), so adding a preset there adds a button here.
    static let latencyModesMs: [Int] = MVCLatencyPreset.supportedLatencyMs
    static var latencyModeMs: Int { engineConfig.latencyModeMs }

    /// Preset for a stored key (unknown keys snap to the nearest preset, exactly like the engine).
    static func latencyPreset(for ms: Int) -> MVCLatencyPreset {
        MVCLatencyPreset.nearest(to: ms)
    }

    static var pitchSemitones: Double { engineConfig.pitchSemitones }
    static var noiseGateDb: Double { engineConfig.noiseGateDb }
    static var targetHz: Double { engineConfig.targetHz }

    static let pitchRange: ClosedRange<Double> = -12 ... 12
    static let pitchStep: Double = 0.5
    static let noiseGateRange: ClosedRange<Double> = -80 ... -15

    // MARK: Output stage (owned by LiveAudioEngine)

    static let monitorGain: Float = 0.8
    static let outputGain: Float = 1.0
    static let monitorGainRange: ClosedRange<Double> = 0 ... 1.5

    static func isDefault(_ value: Double, _ reference: Double) -> Bool {
        abs(value - reference) < 1e-6
    }

    static func isDefault(_ value: Float, _ reference: Float) -> Bool {
        abs(value - reference) < 1e-4
    }
}

/// Controls that expose a "デフォルトに戻す" affordance in the live UI.
enum LiveControl: CaseIterable {
    case latency, pitch, noiseGate, monitorGain
}
