import Foundation
import MLX
import MVCInference
import XCTest

/// Opt-in export of streaming conversions as 48 kHz wavs for listening / external scoring (never run in CI).
/// Skips unless `MVC_LISTEN_OUT` and `MVC_EVAL_ROOT` are set.
///
/// Env:
/// - `MVC_EVAL_ROOT`   weight-set root (`<root>/<tag>/{content_student_v3, rmvpe_student, mvc_v6_hybrid_zhezhi_48k}`).
/// - `MVC_LISTEN_IN`   directory of 16 kHz mono 16-bit PCM wavs (default `/tmp/mvc-train/eval_inputs`).
/// - `MVC_LISTEN_OUT`  output root; writes `<out>/<condition>/<input name>.wav` (32-bit float, 48 kHz mono).
/// - `MVC_LISTEN_PITCH` `static` (default): per-clip fixed shift `round(12*log2(285/median F0))` clipped to +-12 st,
///   median = voiced frames of the offline RMVPE student on the input; `auto`: the engine's online 285 Hz policy.
/// - `MVC_LISTEN_CONDITIONS` optional comma-separated subset of condition names.
/// - `MVC_LISTEN_MANIFEST` manifest file name inside the output root (default `manifest.tsv`).
///
/// Streaming runs through `StreamingPipelineReplica` (bit-exact with `MVCEngine` on shipped presets when built
/// with the same zScale, see `ContentHeadCandidateEvalTests`), noise gate off. zScale is the replica default
/// `referenceZScale` (0.66666, the value these packs were produced with), not the app default.
/// Output is realigned by the preset's `outputLagChunks` and cut to exactly 3x the input length
/// (the input is zero-padded so the tail is fully emitted).
final class ListeningPackExportTests: XCTestCase {
    private struct Condition {
        let name: String
        let tag: String
        let preset: MVCLatencyPreset
    }

    private static let conditions: [Condition] = [
        Condition(name: "v3_120ms", tag: "v3", preset: .ms120),
        Condition(name: "v3_200ms", tag: "v3", preset: .ms200),
        Condition(name: "v3_300ms", tag: "v3", preset: .ms300),
        Condition(name: "p1c_120ms", tag: "p1c_best_step4000", preset: .ms120),
        Condition(name: "p1c_200ms_C80", tag: "p1c_best_step4000", preset: ContentHeadCandidateEvalTests.longHead200),
        Condition(name: "p1c_300ms_C120", tag: "p1c_best_step4000", preset: ContentHeadCandidateEvalTests.longHead300),
        // Ablation: keep L = 12 (as v3 200 ms) and lengthen only the content head.
        Condition(name: "p1c_C80_L12", tag: "p1c_best_step4000", preset: MVCLatencyPreset(
            latencyMs: 240, chunkFrames: 4, contentLookaheadMs: 80, genLookaheadFrames: 12,
        )),
        Condition(name: "p1c_C120_L12", tag: "p1c_best_step4000", preset: MVCLatencyPreset(
            latencyMs: 280, chunkFrames: 4, contentLookaheadMs: 120, genLookaheadFrames: 12,
        )),
    ]

    static func readWav16(_ url: URL) throws -> [Float] {
        let d = try Data(contentsOf: url)
        func u32(_ o: Int) -> Int { Int(d[o]) | Int(d[o + 1]) << 8 | Int(d[o + 2]) << 16 | Int(d[o + 3]) << 24 }
        func u16(_ o: Int) -> Int { Int(d[o]) | Int(d[o + 1]) << 8 }
        guard d.count > 12, String(data: d[0 ..< 4], encoding: .ascii) == "RIFF" else {
            throw NSError(domain: "wav", code: 1, userInfo: [NSLocalizedDescriptionKey: "not RIFF: \(url.path)"])
        }
        var off = 12
        var fmtOK = false
        while off + 8 <= d.count {
            let id = String(data: d[off ..< (off + 4)], encoding: .ascii) ?? ""
            let len = u32(off + 4)
            if id == "fmt " {
                fmtOK = u16(off + 8) == 1 && u16(off + 10) == 1 && u32(off + 12) == 16000 && u16(off + 22) == 16
            } else if id == "data" {
                guard fmtOK else { throw NSError(domain: "wav", code: 2, userInfo: [NSLocalizedDescriptionKey: "need 16 kHz mono s16: \(url.path)"]) }
                let n = min(len, d.count - off - 8) / 2
                var out = [Float](repeating: 0, count: n)
                for i in 0 ..< n { out[i] = Float(Int16(bitPattern: UInt16(u16(off + 8 + 2 * i)))) / 32768.0 }
                return out
            }
            off += 8 + len + (len & 1)
        }
        throw NSError(domain: "wav", code: 3, userInfo: [NSLocalizedDescriptionKey: "no data chunk: \(url.path)"])
    }

    static func writeWavF32(_ x: [Float], sampleRate: Int, to url: URL) throws {
        var d = Data()
        func put32(_ v: Int) { var le = UInt32(v).littleEndian; d.append(Data(bytes: &le, count: 4)) }
        func put16(_ v: Int) { var le = UInt16(v).littleEndian; d.append(Data(bytes: &le, count: 2)) }
        let bytes = x.count * 4
        d.append("RIFF".data(using: .ascii)!); put32(36 + bytes)
        d.append("WAVE".data(using: .ascii)!)
        d.append("fmt ".data(using: .ascii)!); put32(16); put16(3); put16(1)
        put32(sampleRate); put32(sampleRate * 4); put16(4); put16(32)
        d.append("data".data(using: .ascii)!); put32(bytes)
        x.withUnsafeBufferPointer { d.append(Data(buffer: $0)) }
        try d.write(to: url)
    }

    static func semitonesTo285(medianHz: Double) -> Double {
        min(max((12.0 * log2(285.0 / medianHz)).rounded(), -12.0), 12.0)
    }

    /// Streams `pcm` (zero-padded so the tail is emitted) and returns the realigned 48 kHz output, 3x input length.
    static func streamAligned(_ rp: StreamingPipelineReplica, _ pcm: [Float]) -> [Float] {
        let p = rp.preset
        let n = p.chunkSamplesIn
        let targetLen = pcm.count * 3
        let shift = p.outputLagChunks * p.chunkSamplesOut
        let need = pcm.count + (p.outputLagChunks + 1) * n
        let padded = pcm + [Float](repeating: 0, count: (need + n - 1) / n * n - pcm.count)
        var out: [Float] = []
        out.reserveCapacity(padded.count * 3)
        var pos = 0
        while pos + n <= padded.count {
            out += rp.step(Array(padded[pos ..< (pos + n)]))
            pos += n
        }
        return Array(out[shift ..< (shift + targetLen)])
    }

    func testExportListeningPack() throws {
        let env = ProcessInfo.processInfo.environment
        guard let outPath = env["MVC_LISTEN_OUT"], let rootPath = env["MVC_EVAL_ROOT"] else {
            throw XCTSkip("MVC_LISTEN_OUT / MVC_EVAL_ROOT not set (opt-in export)")
        }
        let inDir = URL(fileURLWithPath: env["MVC_LISTEN_IN"] ?? "/tmp/mvc-train/eval_inputs")
        let outRoot = URL(fileURLWithPath: outPath)
        let root = URL(fileURLWithPath: rootPath)
        let staticPitch = (env["MVC_LISTEN_PITCH"] ?? "static").lowercased() != "auto"
        let only = env["MVC_LISTEN_CONDITIONS"].map { Set($0.split(separator: ",").map(String.init)) }
        let inputs = try FileManager.default.contentsOfDirectory(atPath: inDir.path)
            .filter { $0.hasSuffix(".wav") }.sorted()
        XCTAssertFalse(inputs.isEmpty)
        let clips = try inputs.map { try (name: $0, pcm: Self.readWav16(inDir.appendingPathComponent($0))) }

        var manifest = "condition\ttag\tF\tC\tL\talgorithmic_ms\tclip\tmedian_f0_hz\tshift_st\tpitch_mode\tpeak\n"
        let conds = Self.conditions.filter { only?.contains($0.name) ?? true }
        XCTAssertFalse(conds.isEmpty, "no condition matches MVC_LISTEN_CONDITIONS")
        for tag in Array(Set(conds.map(\.tag))).sorted() {
            let dir = root.appendingPathComponent(tag)
            let f = { (n: String) in dir.appendingPathComponent(n + ".safetensors") }
            try autoreleasepool {
                let rp = try StreamingPipelineReplica(
                    contentURL: f("content_student_v3"), rmvpeURL: f("rmvpe_student"), voiceURL: f("mvc_v6_hybrid_zhezhi_48k"),
                )
                let medians = clips.map { rp.voicedMedianHz($0.pcm) }
                for c in conds where c.tag == tag {
                    XCTAssertTrue(rp.supports(c.preset), "\(c.name): content heads \(rp.content.lookaheadsMs)")
                    guard rp.supports(c.preset) else { continue }
                    let condDir = outRoot.appendingPathComponent(c.name)
                    try FileManager.default.createDirectory(at: condDir, withIntermediateDirectories: true)
                    rp.setPreset(c.preset)
                    for (i, clip) in clips.enumerated() {
                        let shift: Double? = staticPitch ? medians[i].map(Self.semitonesTo285) ?? 0 : nil
                        rp.setStaticPitchShift(shift)
                        let y = Self.streamAligned(rp, clip.pcm)
                        XCTAssertEqual(y.count, clip.pcm.count * 3)
                        let peak = y.reduce(Float(0)) { max($0, abs($1)) }
                        try Self.writeWavF32(y, sampleRate: MVCConstants.outSR, to: condDir.appendingPathComponent(clip.name))
                        let row: [String] = [
                            c.name, tag, "\(c.preset.chunkFrames)", "\(c.preset.contentLookaheadMs)",
                            "\(c.preset.genLookaheadFrames)", "\(c.preset.algorithmicLatencyMs)", clip.name,
                            medians[i].map { String(format: "%.1f", $0) } ?? "nan",
                            shift.map { String(format: "%+.0f", $0) } ?? "auto", staticPitch ? "static" : "auto",
                            String(format: "%.3f", peak),
                        ]
                        manifest += row.joined(separator: "\t") + "\n"
                        print("[LISTEN] " + row.joined(separator: " "))
                    }
                    rp.setStaticPitchShift(nil)
                }
            }
            Memory.clearCache()
        }
        try manifest.write(to: outRoot.appendingPathComponent(env["MVC_LISTEN_MANIFEST"] ?? "manifest.tsv"), atomically: true, encoding: .utf8)
    }
}
