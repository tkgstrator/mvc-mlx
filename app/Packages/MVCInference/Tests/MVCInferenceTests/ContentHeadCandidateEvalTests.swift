import Foundation
import MLX
import MVCInference
import XCTest

/// Evaluation harness for ContentStudent candidates with extra lookahead heads (e.g. 20/40/80/120 ms).
/// Opt-in only: skips unless `MVC_EVAL_ROOT` points at a directory of weight sets (never run in CI).
///
/// Layout: `$MVC_EVAL_ROOT/<tag>/{content_student_v3, rmvpe_student, mvc_v6_hybrid_zhezhi_48k}.safetensors`.
/// Env:
/// - `MVC_EVAL_ROOT`     weight-set root (required).
/// - `MVC_EVAL_TAGS`     comma-separated tags (default: every sub-directory, sorted).
/// - `MVC_EVAL_REF_TAG`  fixed reference weight set (default `v3`); its offline@40 ms output is the common reference.
/// - `MVC_EVAL_RUNS`     timed streaming runs per condition after one untimed run (default 2).
/// - `MVC_EVAL_STAGE`    `A`, `B` or `AB` (default `AB`).
/// - `MVC_BENCH_PCM16K` / `MVC_BENCH_SECONDS` input, as in `RealWeightsLatencyBenchmarkTests` (default 12 s).
///
/// Stage A: shipped presets through the real `MVCEngine`; distance to the candidate's own offline@40 and to the
/// reference set's offline@40. Stage B: re-allocated long-head presets (200 = F4/C80/L8, 300 = F6/C120/L12),
/// defined ONLY here, through `StreamingPipelineReplica`, vs the C40 presets of the same latency.
/// Metrics are engineering evidence (multi-resolution log-STFT dB), NOT perceptual proof.
final class ContentHeadCandidateEvalTests: XCTestCase {
    private let env = ProcessInfo.processInfo.environment

    /// Re-allocated long-head presets (evaluation only; NOT part of `MVCLatencyPreset.all`).
    static let longHead200 = MVCLatencyPreset(latencyMs: 200, chunkFrames: 4, contentLookaheadMs: 80, genLookaheadFrames: 8)
    static let longHead300 = MVCLatencyPreset(latencyMs: 300, chunkFrames: 6, contentLookaheadMs: 120, genLookaheadFrames: 12)

    private struct WeightSet {
        let tag: String
        let content: URL
        let rmvpe: URL
        let voice: URL
    }

    private struct StreamResult {
        let out: [Float]
        let rtfP50PerRun: [Double]
        var rtfMid: Double { AudioMetrics.percentile(rtfP50PerRun, 0.5) }
        var rtfLo: Double { rtfP50PerRun.min() ?? .nan }
        var rtfHi: Double { rtfP50PerRun.max() ?? .nan }
    }

    private func weightSet(root: URL, tag: String) -> WeightSet? {
        let dir = root.appendingPathComponent(tag)
        let f = { (n: String) in dir.appendingPathComponent(n + ".safetensors") }
        let voice = ["mvc_v6_hybrid_zhezhi_48k", "mvc_v6_pureon_zhezhi_48k"].map(f)
            .first { FileManager.default.fileExists(atPath: $0.path) }
        guard let voice, FileManager.default.fileExists(atPath: f("content_student_v3").path),
              FileManager.default.fileExists(atPath: f("rmvpe_student").path) else { return nil }
        return WeightSet(tag: tag, content: f("content_student_v3"), rmvpe: f("rmvpe_student"), voice: voice)
    }

    private func loadInput(fallbackGolden: URL) throws -> (pcm: [Float], source: String) {
        if let path = env["MVC_BENCH_PCM16K"], FileManager.default.fileExists(atPath: path) {
            let raw = try Data(contentsOf: URL(fileURLWithPath: path))
            let all: [Float] = raw.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            let secs = Int(env["MVC_BENCH_SECONDS"] ?? "") ?? 12
            return (Array(all.prefix(16000 * secs)), (path as NSString).lastPathComponent)
        }
        let w16 = try MLX.loadArrays(url: fallbackGolden)["w16"]!.asType(.float32).asArray(Float.self)
        var pcm: [Float] = []
        while pcm.count < 16000 * 6 { pcm += w16 }
        return (Array(pcm.prefix(16000 * 6)), "golden_ref.w16 x6")
    }

    /// Streams `pcm` once untimed, then `runs` timed passes; returns the realigned last output and RTF p50 per run.
    private func stream(
        _ pcm: [Float], preset: MVCLatencyPreset, runs: Int, reset: () -> Void, step: ([Float]) -> [Float],
    ) -> StreamResult {
        let n = preset.chunkSamplesIn
        let steadyFrom = preset.outputLagChunks + (60 + preset.chunkFrames - 1) / preset.chunkFrames
        var rtf: [Double] = []
        var last: [Float] = []
        for run in 0 ... runs {
            reset()
            var times: [Double] = []
            var out: [Float] = []
            out.reserveCapacity(pcm.count * 3)
            var pos = 0
            while pos + n <= pcm.count {
                let t0 = CFAbsoluteTimeGetCurrent()
                let o = step(Array(pcm[pos ..< (pos + n)]))
                times.append((CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
                XCTAssertEqual(o.count, preset.chunkSamplesOut)
                out += o
                pos += n
            }
            if run > 0 {
                rtf.append(AudioMetrics.percentile(Array(times.dropFirst(steadyFrom + 1)), 0.5) / Double(preset.chunkMs))
            }
            last = out
        }
        return StreamResult(out: Array(last[(preset.outputLagChunks * preset.chunkSamplesOut)...]), rtfP50PerRun: rtf)
    }

    private func dist(_ a: [Float], _ ref: [Float]) -> Double {
        let lo = 100 * 480, hi = min(a.count, ref.count) - 20 * 480
        return AudioMetrics.multiResLogSTFTDistance(a, ref, lo: lo, hi: hi)
    }

    private static func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
        var m: Float = 0
        for i in 0 ..< min(a.count, b.count) { m = max(m, abs(a[i] - b[i])) }
        return m
    }

    private func fmt(_ x: Double, _ f: String = "%.3f") -> String { String(format: f, x) }

    func testContentHeadCandidates() throws {
        guard let rootPath = env["MVC_EVAL_ROOT"], FileManager.default.fileExists(atPath: rootPath) else {
            throw XCTSkip("MVC_EVAL_ROOT not set (opt-in evaluation harness)")
        }
        let root = URL(fileURLWithPath: rootPath)
        let refTag = env["MVC_EVAL_REF_TAG"] ?? "v3"
        let runs = max(1, Int(env["MVC_EVAL_RUNS"] ?? "") ?? 2)
        let stage = (env["MVC_EVAL_STAGE"] ?? "AB").uppercased()
        let tags: [String] = env["MVC_EVAL_TAGS"].map {
            $0.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        } ?? ((try? FileManager.default.contentsOfDirectory(atPath: rootPath)) ?? []).filter {
            var isDir: ObjCBool = false
            return FileManager.default.fileExists(atPath: root.appendingPathComponent($0).path, isDirectory: &isDir) && isDir.boolValue
        }.sorted()
        guard let ref = weightSet(root: root, tag: refTag) else { throw XCTSkip("reference set '\(refTag)' missing") }
        let golden = root.appendingPathComponent(refTag).appendingPathComponent("golden_ref.safetensors")
        let (pcm, source) = try loadInput(fallbackGolden: golden)

        // Fixed reference: the reference set's offline@40 ms output through the real engine.
        let refOffline: [Float] = try autoreleasepool {
            let e = MVCEngine()
            try e.loadModels(contentURL: ref.content, rmvpeURL: ref.rmvpe, voiceURLs: ["v": ref.voice], defaultVoice: "v", warmup: false)
            e.updateConfig { $0.noiseGateDb = -200 }
            return e.convertUtterance(pcm, mode: .offline).0
        }
        Memory.clearCache()
        print("[EVAL] input=\(source) \(pcm.count / 16000)s ref=\(refTag) runs=\(runs) stage=\(stage) tags=\(tags.joined(separator: ","))")
        print("[EVAL] A,tag,preset,F,C,L,dist_self_offline40,dist_ref_offline40,rtf_p50_mid,rtf_p50_min,rtf_p50_max")
        print("[EVAL] B,tag,preset,F,C,L,dist_self_offline120,dist_self_offline80,dist_self_offline40,dist_ref_offline40,rtf_p50_mid,rtf_p50_min,rtf_p50_max")

        for tag in tags {
            guard let ws = weightSet(root: root, tag: tag) else {
                print("[EVAL] skip \(tag): missing weights")
                continue
            }
            var engineOut: [Int: [Float]] = [:]
            if stage.contains("A") {
                try autoreleasepool {
                    let e = MVCEngine()
                    try e.loadModels(contentURL: ws.content, rmvpeURL: ws.rmvpe, voiceURLs: ["v": ws.voice], defaultVoice: "v", warmup: true)
                    e.updateConfig { $0.noiseGateDb = -200 }
                    let selfOffline = e.convertUtterance(pcm, mode: .offline).0
                    for p in MVCLatencyPreset.all {
                        e.updateConfig { $0.latencyModeMs = p.latencyMs }
                        let r = stream(pcm, preset: p, runs: runs, reset: { e.reset() }) {
                            e.step($0, padInitial: true, expectedChunkSamples: p.chunkSamplesIn).0
                        }
                        engineOut[p.latencyMs] = r.out
                        let row = [
                            "A", tag, "\(p.latencyMs)", "\(p.chunkFrames)", "\(p.contentLookaheadMs)", "\(p.genLookaheadFrames)",
                            fmt(dist(r.out, selfOffline)), fmt(dist(r.out, refOffline)),
                            fmt(r.rtfMid, "%.4f"), fmt(r.rtfLo, "%.4f"), fmt(r.rtfHi, "%.4f"),
                        ]
                        print("[EVAL] " + row.joined(separator: ","))
                    }
                }
                Memory.clearCache()
            }
            guard stage.contains("B") else { continue }
            try autoreleasepool {
                // Same zScale as MVCEngine so the replica-vs-engine bit-exact check below stays valid.
                let rp = try StreamingPipelineReplica(
                    contentURL: ws.content, rmvpeURL: ws.rmvpe, voiceURL: ws.voice, zScale: MVCV6Vits48MLX.defaultZScale,
                )
                print("[EVAL] \(tag) content heads=\(rp.content.lookaheadsMs) pitch heads=\(rp.rmvpe.lookaheadsMs)")
                let off40 = rp.offline(pcm, contentHeadMs: 40)
                let off80 = rp.content.lookaheadsMs.contains(80) ? rp.offline(pcm, contentHeadMs: 80) : nil
                let off120 = rp.content.lookaheadsMs.contains(120) ? rp.offline(pcm, contentHeadMs: 120) : nil
                for p in [MVCLatencyPreset.ms200, Self.longHead200, MVCLatencyPreset.ms300, Self.longHead300] {
                    guard rp.supports(p) else {
                        print("[EVAL] B,\(tag),\(p.latencyMs),\(p.chunkFrames),\(p.contentLookaheadMs),\(p.genLookaheadFrames),unsupported head")
                        continue
                    }
                    rp.setPreset(p)
                    let r = stream(pcm, preset: p, runs: runs, reset: { rp.reset() }) { rp.step($0) }
                    if MVCLatencyPreset.all.contains(p), let eo = engineOut[p.latencyMs] {
                        // Replica must reproduce the engine exactly on shipped presets.
                        let diff = Self.maxAbsDiff(r.out, eo)
                        print("[EVAL] replica-vs-engine \(tag) \(p.latencyMs)ms max|diff|=\(diff)")
                        XCTAssertEqual(diff, 0, accuracy: 1e-6)
                    }
                    let row = [
                        "B", tag, "\(p.latencyMs)", "\(p.chunkFrames)", "\(p.contentLookaheadMs)", "\(p.genLookaheadFrames)",
                        off120.map { fmt(dist(r.out, $0)) } ?? "-", off80.map { fmt(dist(r.out, $0)) } ?? "-",
                        fmt(dist(r.out, off40)), fmt(dist(r.out, refOffline)),
                        fmt(r.rtfMid, "%.4f"), fmt(r.rtfLo, "%.4f"), fmt(r.rtfHi, "%.4f"),
                    ]
                    print("[EVAL] " + row.joined(separator: ","))
                }
                if let o120 = off120 { print("[EVAL] offline-heads \(tag) d(off120,off40)=\(fmt(dist(o120, off40))) d(off120,ref40)=\(fmt(dist(o120, refOffline)))") }
                if let o80 = off80 { print("[EVAL] offline-heads \(tag) d(off80,off40)=\(fmt(dist(o80, off40))) d(off80,ref40)=\(fmt(dist(o80, refOffline)))") }
                print("[EVAL] offline-heads \(tag) d(off40,ref40)=\(fmt(dist(off40, refOffline)))")
            }
            Memory.clearCache()
        }
    }
}
