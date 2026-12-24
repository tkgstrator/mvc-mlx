import Foundation
import MVCInference

/// Live engine configuration and latency-preset plumbing.
extension StudioViewModel {
    /// Active preset for the stored `latencyModeMs` (unknown keys snap like the engine does).
    var activeLatencyPreset: MVCLatencyPreset { LiveDefaults.latencyPreset(for: latencyModeMs) }

    /// Pushes the published live controls into the engine and reconciles the live audio path with the
    /// snapshot the engine returns. Safe before the models are loaded: the engine keeps the config and
    /// `loadEngineIfAvailable` re-applies it after loading.
    func applyConfig() {
        let lm = latencyModeMs
        let pitch = pitchSemitones
        let f0 = targetHz
        let gate = noiseGateDb
        let byp = bypass
        let snap = engine.updateConfig { cfg in
            cfg.latencyModeMs = lm
            cfg.pitchSemitones = pitch
            cfg.targetHz = f0
            cfg.noiseGateDb = gate
            cfg.bypass = byp
        }
        reconcileLatency(with: snap)
    }

    /// Writes back the snapped preset key and, only when the chunk geometry actually changed,
    /// reconfigures the live audio path and restarts the p50/p95 compute history (old samples were
    /// measured for a different chunk size). Pitch / gate / bypass changes never get here with a change.
    func reconcileLatency(with snap: MVCEngineSnapshot) {
        if latencyModeMs != snap.config.latencyModeMs {
            latencyModeMs = snap.config.latencyModeMs
        }
        guard snap.chunkSamplesIn != audio.chunkSamplesIn else { return }
        audio.reconfigureChunk(snap.chunkSamplesIn)
        latencyHistoryMs.removeAll()
        appendLog("Latency preset -> \(snap.config.latencyModeMs) ms (chunk \(snap.config.chunkMs) ms, lookahead \(snap.config.genLookaheadFrames * MVCConstants.frameMs) ms)")
    }
}

/// Pure formatting helpers for the latency UI (tile + quick-adjust caption); unit-tested.
enum LatencyDisplay {
    /// Shown in the third live tile: algorithmic latency plus smoothed compute while running,
    /// algorithmic latency alone when stopped. Excludes CoreAudio I/O buffering.
    static func estimatedLatencyMs(preset: MVCLatencyPreset, isRunning: Bool, smoothedComputeMs: Double) -> Double {
        Double(preset.algorithmicLatencyMs) + (isRunning ? max(0, smoothedComputeMs) : 0)
    }

    static let estimatedLatencyHelp =
        "アルゴリズム遅延と推論時間の合計です。実際の体感遅延には CoreAudio の入出力バッファ（目安 30〜50 ms）が加わります。"

    /// Factual one-line description of a preset (no unmeasured quality claims). The three parts add
    /// up to the key: chunk + frontend (feature) lookahead + generator lookahead.
    static func caption(for preset: MVCLatencyPreset) -> String {
        let genMs = preset.genLookaheadFrames * MVCConstants.frameMs
        var text = "\(preset.latencyMs) ms: チャンク \(preset.chunkMs) ms + 特徴先読み \(preset.frontendDelayMs) ms"
            + " + 生成先読み \(genMs) ms"
        if preset.latencyMs == MVCLatencyPreset.defaultLatencyMs {
            text += "（標準）"
        } else if preset.latencyMs > MVCLatencyPreset.defaultLatencyMs {
            text += "。遅延と引き換えにオフライン変換に近づきます"
        }
        return text
    }

    static let experimentalTag = "実験的"
    static let experimentalHelp = "聴感評価を行っていない実験的なプリセットです。"

    /// Presets at or above this latency get the self-monitoring caution.
    static let monitoringCautionThresholdMs = 200
    static let monitoringCaution = "200 ms 以上では自分の声のモニタリングに違和感が出やすくなります。"

    static func showsMonitoringCaution(_ preset: MVCLatencyPreset) -> Bool {
        preset.latencyMs >= monitoringCautionThresholdMs
    }
}
