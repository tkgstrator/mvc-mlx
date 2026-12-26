import Foundation
import MLX
import MVCInference
import XCTest

/// T3: real-weights native benchmark / A-B per latency preset. Skips automatically when the local weights
/// are absent (never required in CI). Numbers are engineering evidence, NOT perceptual proof.
///
/// Input: `MVC_BENCH_PCM16K` (raw little-endian float32 mono 16 kHz, kept OUTSIDE the repo) if set and present,
/// else the 1.0 s `w16` clip from `golden_ref.safetensors` looped to 6 s.
/// Weights: `MVC_WEIGHTS_DIR` if set, else `/tmp/mvc-swift-weights`.
final class RealWeightsLatencyBenchmarkTests: XCTestCase {
    private let weightsDir = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["MVC_WEIGHTS_DIR"] ?? "/tmp/mvc-swift-weights",
    )

    private func url(_ name: String) -> URL { weightsDir.appendingPathComponent(name + ".safetensors") }

    private func loadInput() throws -> (pcm: [Float], source: String) {
        let env = ProcessInfo.processInfo.environment
        if let path = env["MVC_BENCH_PCM16K"], FileManager.default.fileExists(atPath: path) {
            let raw = try Data(contentsOf: URL(fileURLWithPath: path))
            let all: [Float] = raw.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            let secs = Int(env["MVC_BENCH_SECONDS"] ?? "") ?? 12
            return (Array(all.prefix(16000 * secs)), (path as NSString).lastPathComponent)
        }
        let g = try MLX.loadArrays(url: url("golden_ref"))
        let w16 = g["w16"]!.asType(.float32).asArray(Float.self)
        var pcm: [Float] = []
        while pcm.count < 16000 * 6 { pcm += w16 }
        return (Array(pcm.prefix(16000 * 6)), "golden_ref.w16 x6")
    }

    func testPresetLatencyBenchmarkAndOfflineDistance() throws {
        let voice = ["mvc_v6_hybrid_zhezhi_48k", "mvc_v6_pureon_zhezhi_48k"]
            .map(url).first { FileManager.default.fileExists(atPath: $0.path) }
        guard let voiceURL = voice,
              FileManager.default.fileExists(atPath: url("content_student_v3").path),
              FileManager.default.fileExists(atPath: url("rmvpe_student").path),
              FileManager.default.fileExists(atPath: url("golden_ref").path)
        else {
            throw XCTSkip("Real weights not present in \(weightsDir.path)")
        }
        let (pcm, source) = try loadInput()
        let repeats = Int(ProcessInfo.processInfo.environment["MVC_BENCH_REPEATS"] ?? "") ?? 3

        let engine = MVCEngine()
        try engine.loadModels(
            contentURL: url("content_student_v3"), rmvpeURL: url("rmvpe_student"),
            voiceURLs: ["v": voiceURL], defaultVoice: "v", warmup: true,
        )
        engine.updateConfig { $0.noiseGateDb = -200 }
        let offline = engine.convertUtterance(pcm, mode: .offline).0
        XCTAssertEqual(offline.count, pcm.count * 3)
        print("  [T3] weights=\(weightsDir.path) input=\(source) \(pcm.count / 16000)s voice=\(voiceURL.lastPathComponent) repeats=\(repeats)")
        print("  [T3] preset | F | L | 1st-run steady p50/p95 ms | repeat-run p50/p95 ms (min..max p50 over runs) | RTF warm p50 | 1st compiled step ms | logSTFT vs offline")

        for preset in MVCLatencyPreset.all {
            engine.updateConfig { $0.latencyModeMs = preset.latencyMs }
            let n = preset.chunkSamplesIn
            var coldTimes: [Double] = []
            var warmP50: [Double] = []
            var warmAll: [Double] = []
            var firstCompiled = Double.nan
            var lastOut: [Float] = []
            // Steady state = the generator has >= pastFrames (60) committed frames of history.
            let steadyFrom = preset.outputLagChunks + (60 + preset.chunkFrames - 1) / preset.chunkFrames
            for run in 0 ... repeats {
                engine.reset()
                var times: [Double] = []
                var out: [Float] = []
                var pos = 0
                while pos + n <= pcm.count {
                    let (o, dt) = engine.step(Array(pcm[pos ..< (pos + n)]), padInitial: true, expectedChunkSamples: n)
                    XCTAssertEqual(o.count, preset.chunkSamplesOut)
                    times.append(dt)
                    out += o
                    pos += n
                }
                let steady = Array(times.dropFirst(steadyFrom + 1))
                if run == 0 {
                    // run 0 = first pass over this preset in this process. NOT a true cold start: loadModels(warmup:) already\n                    // compiled the 120 ms geometry (80/100 share it) and `steady` excludes the first compiled step,\n                    // which is reported separately as `firstCompiled`.
                    coldTimes = steady
                    firstCompiled = times[min(times.count - 1, steadyFrom)]
                } else {
                    warmP50.append(AudioMetrics.percentile(steady, 0.5))
                    warmAll += steady
                }
                lastOut = out
            }
            // Live output is delayed by `outputLagChunks` padding chunks; realign before comparing.
            let shift = preset.outputLagChunks * preset.chunkSamplesOut
            let aligned = Array(lastOut[shift...])
            let lo = 100 * 480, hi = min(aligned.count, offline.count) - 20 * 480
            let dist = AudioMetrics.multiResLogSTFTDistance(aligned, offline, lo: lo, hi: hi)
            let mae = AudioMetrics.mae(Array(aligned[lo ..< hi]), Array(offline[lo ..< hi]))
            let w50 = AudioMetrics.percentile(warmAll, 0.5), w95 = AudioMetrics.percentile(warmAll, 0.95)
            print(String(
                format: "  [T3] %3d ms%@ | %d | %2d | %6.2f / %6.2f | %6.2f / %6.2f (%.2f..%.2f) | %.3f | %7.2f | %.3f dB (mae %.2e)",
                preset.latencyMs, preset.isExperimental ? "*" : " ", preset.chunkFrames, preset.genLookaheadFrames,
                AudioMetrics.percentile(coldTimes, 0.5), AudioMetrics.percentile(coldTimes, 0.95), w50, w95,
                warmP50.min() ?? .nan, warmP50.max() ?? .nan, w50 / Double(preset.chunkMs), firstCompiled, dist, mae,
            ))
            XCTAssertTrue(dist.isFinite)
        }
    }
}
