import Foundation
import MLX
import MVCInference
import XCTest

/// Opt-in Stage 0 attribution export (synthesizer weights / latent noise scale / content features), no training.
/// Skips unless `MVC_S0_OUT` is set. Same 8 clips, same per-clip static pitch shift and wav format as
/// `ListeningPackExportTests`; frontend is the shipped v3 (C40) throughout.
///
/// Env:
/// - `MVC_S0_OUT`        output root (`<out>/<condition>/<clip>.wav`, `<out>/manifest.tsv`, `<out>/checks.txt`).
/// - `MVC_S0_WEIGHTS`    shipped weights dir (default `/tmp/mvc-swift-weights`).
/// - `MVC_S0_VARIANTS`   dir with `mvc_v6_hybrid_z050/z035.safetensors` (default `/tmp/mvc-train/weights_s0`).
///   zScale is applied WITHOUT touching production code: those files are the hybrid voice with the `logs` half of
///   `front.proj_b` shifted by ln(z / 0.66666), i.e. exp(logs) * 0.66666 * z/0.66666 = exp(logs) * z. The replica
///   therefore runs at `MVCV6Vits48MLX.referenceZScale` (0.66666), not the app default `defaultZScale`.
/// - `MVC_S0_TEACHER`    dir of teacher ContentVec features `<clip stem>.npy` (fp32 `[T, 768]`, default
///   `/tmp/mvc-train/teacher_feats`); injected frame-for-frame into the 200 ms stream at the best +-3 frame shift.
/// - `MVC_S0_REF_LISTEN` existing listening pack (default `/tmp/mvc-train/listen`) for the bit-exactness check.
final class SynthesizerAttributionExportTests: XCTestCase {
    private typealias LP = ListeningPackExportTests

    static func readNpyF32(_ url: URL) throws -> [[Float]] {
        let d = try Data(contentsOf: url)
        guard d.count > 10, d[0] == 0x93 else { throw NSError(domain: "npy", code: 1) }
        let major = d[6]
        let hlen = major == 1 ? Int(d[8]) | Int(d[9]) << 8 : Int(d[8]) | Int(d[9]) << 8 | Int(d[10]) << 16 | Int(d[11]) << 24
        let hstart = major == 1 ? 10 : 12
        let header = String(data: d[hstart ..< (hstart + hlen)], encoding: .ascii) ?? ""
        guard header.contains("'<f4'"), header.contains("'fortran_order': False"),
              let open = header.range(of: "'shape': ("), let close = header[open.upperBound...].firstIndex(of: ")")
        else {
            throw NSError(domain: "npy", code: 2, userInfo: [NSLocalizedDescriptionKey: "unsupported npy header: \(header)"])
        }
        let dims = header[open.upperBound ..< close].split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
        guard dims.count == 2 else { throw NSError(domain: "npy", code: 3) }
        let (t, c) = (dims[0], dims[1])
        let body = d[(hstart + hlen)...]
        let flat: [Float] = body.withUnsafeBytes { Array($0.bindMemory(to: Float.self).prefix(t * c)) }
        return (0 ..< t).map { Array(flat[($0 * c) ..< (($0 + 1) * c)]) }
    }

    static func readWavF32(_ url: URL) throws -> [Float] {
        let d = try Data(contentsOf: url)
        return d[44...].withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }

    /// Mean frame cosine of `a[t]` vs `b[t + shift]` over the overlap.
    static func meanCos(_ a: [[Float]], _ b: [[Float]], shift: Int) -> Double {
        var s = 0.0, n = 0
        for t in 0 ..< a.count {
            let u = t + shift
            guard u >= 0, u < b.count else { continue }
            var dot = 0.0, na = 0.0, nb = 0.0
            for k in 0 ..< a[t].count {
                let x = Double(a[t][k]), y = Double(b[u][k])
                dot += x * y; na += x * x; nb += y * y
            }
            s += dot / max(sqrt(na * nb), 1e-12)
            n += 1
        }
        return n > 0 ? s / Double(n) : .nan
    }

    static func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count else { return .infinity }
        var m: Float = 0
        for i in 0 ..< a.count { m = max(m, abs(a[i] - b[i])) }
        return m
    }

    private enum Feature { case student, teacher, studentOffline }

    private struct Condition {
        let name: String
        let voice: URL
        let preset: MVCLatencyPreset
        let feature: Feature
        let note: String
    }

    func testExportStage0() throws {
        let env = ProcessInfo.processInfo.environment
        guard let outPath = env["MVC_S0_OUT"] else { throw XCTSkip("MVC_S0_OUT not set (opt-in export)") }
        let outRoot = URL(fileURLWithPath: outPath)
        let w = URL(fileURLWithPath: env["MVC_S0_WEIGHTS"] ?? "/tmp/mvc-swift-weights")
        let variants = URL(fileURLWithPath: env["MVC_S0_VARIANTS"] ?? "/tmp/mvc-train/weights_s0")
        let teacherDir = URL(fileURLWithPath: env["MVC_S0_TEACHER"] ?? "/tmp/mvc-train/teacher_feats")
        let refListen = URL(fileURLWithPath: env["MVC_S0_REF_LISTEN"] ?? "/tmp/mvc-train/listen")
        let inDir = URL(fileURLWithPath: env["MVC_LISTEN_IN"] ?? "/tmp/mvc-train/eval_inputs")
        let st = { (n: String) in w.appendingPathComponent(n + ".safetensors") }
        let hybrid = st("mvc_v6_hybrid_zhezhi_48k"), pureon = st("mvc_v6_pureon_zhezhi_48k")
        let z050 = variants.appendingPathComponent("mvc_v6_hybrid_z050.safetensors")
        let z035 = variants.appendingPathComponent("mvc_v6_hybrid_z035.safetensors")
        try FileManager.default.createDirectory(at: outRoot, withIntermediateDirectories: true)

        let names = try FileManager.default.contentsOfDirectory(atPath: inDir.path).filter { $0.hasSuffix(".wav") }.sorted()
        let clips = try names.map { try (name: $0, pcm: LP.readWav16(inDir.appendingPathComponent($0))) }
        var checks = ""
        func log(_ s: String) { print("[S0] " + s); checks += s + "\n" }

        // Shared frontend analysis (v3 content + rmvpe; independent of the synthesizer).
        let probe = try StreamingPipelineReplica(contentURL: st("content_student_v3"), rmvpeURL: st("rmvpe_student"), voiceURL: hybrid)
        let medians = clips.map { probe.voicedMedianHz($0.pcm) }
        let shifts = medians.map { $0.map(LP.semitonesTo285) ?? 0 }
        let studentOff = clips.map { probe.offlineStudentFeatures($0.pcm) }
        let teacher = try clips.map { c in
            try Self.readNpyF32(teacherDir.appendingPathComponent((c.name as NSString).deletingPathExtension + ".npy"))
        }
        // Alignment: student(v3 offline, 40 ms head)[t] vs teacher[t + s], s in -3...3, pooled over clips.
        var pooled = [Double](repeating: 0, count: 7)
        for (i, c) in clips.enumerated() {
            let cs = (-3 ... 3).map { Self.meanCos(studentOff[i], teacher[i], shift: $0) }
            for k in 0 ..< 7 { pooled[k] += cs[k] / Double(clips.count) }
            let best = try XCTUnwrap(cs.indices.max { cs[$0] < cs[$1] })
            log("align \(c.name) T_student=\(studentOff[i].count) T_teacher=\(teacher[i].count) best_shift=\(best - 3) cos=" +
                cs.map { String(format: "%.4f", $0) }.joined(separator: ","))
        }
        let bestShift = try XCTUnwrap(pooled.indices.max { pooled[$0] < pooled[$1] }) - 3
        log("align pooled shift -3..3 cos=" + pooled.map { String(format: "%.4f", $0) }.joined(separator: ",") + " -> best_shift=\(bestShift)")
        Memory.clearCache()

        let conditions: [Condition] = [
            Condition(name: "s0_check_hybrid_200", voice: hybrid, preset: .ms200, feature: .student, note: "verification only (not written)"),
            Condition(name: "s0_pureon_200", voice: pureon, preset: .ms200, feature: .student, note: "pureon v6"),
            Condition(name: "s0_pureon_120", voice: pureon, preset: .ms120, feature: .student, note: "pureon v6"),
            Condition(name: "s0_z050_200", voice: z050, preset: .ms200, feature: .student, note: "zScale 0.50"),
            Condition(name: "s0_z035_200", voice: z035, preset: .ms200, feature: .student, note: "zScale 0.35"),
            Condition(name: "s0_teacher_200", voice: hybrid, preset: .ms200, feature: .teacher, note: "teacher ContentVec, shift \(bestShift)"),
            Condition(name: "s0_student_offline_200", voice: hybrid, preset: .ms200, feature: .studentOffline, note: "v3 offline 40 ms features"),
        ]
        var manifest = "condition\tvoice\tF\tC\tL\tfeature\tnote\tclip\tmedian_f0_hz\tshift_st\tpeak\n"
        var checkOut: [String: [Float]] = [:]
        for voice in [hybrid, pureon, z050, z035] {
            try autoreleasepool {
                let rp = try StreamingPipelineReplica(contentURL: st("content_student_v3"), rmvpeURL: st("rmvpe_student"), voiceURL: voice)
                for c in conditions where c.voice == voice {
                    let write = !c.name.hasPrefix("s0_check")
                    let dir = outRoot.appendingPathComponent(c.name)
                    if write { try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true) }
                    rp.setPreset(c.preset)
                    for (i, clip) in clips.enumerated() {
                        rp.setStaticPitchShift(shifts[i])
                        switch c.feature {
                            case .student: rp.contentOverride = nil; rp.contentOverrideShift = 0
                            case .teacher: rp.contentOverride = teacher[i]; rp.contentOverrideShift = bestShift
                            case .studentOffline: rp.contentOverride = studentOff[i]; rp.contentOverrideShift = 0
                        }
                        let y = LP.streamAligned(rp, clip.pcm)
                        XCTAssertEqual(y.count, clip.pcm.count * 3)
                        let refName = c.preset == .ms200 ? "v3_200ms" : "v3_120ms"
                        let ref = try? Self.readWavF32(refListen.appendingPathComponent(refName).appendingPathComponent(clip.name))
                        let diff = ref.map { Self.maxAbsDiff(y, $0) } ?? .nan
                        log("\(c.name) \(clip.name) max|diff| vs \(refName)=\(diff)")
                        if c.name == "s0_check_hybrid_200" { XCTAssertEqual(diff, 0) }
                        if c.feature == .student && c.voice == hybrid { checkOut[clip.name] = y }
                        guard write else { continue }
                        try LP.writeWavF32(y, sampleRate: MVCConstants.outSR, to: dir.appendingPathComponent(clip.name))
                        let peak = y.reduce(Float(0)) { max($0, abs($1)) }
                        manifest += [
                            c.name, voice.lastPathComponent, "\(c.preset.chunkFrames)", "\(c.preset.contentLookaheadMs)",
                            "\(c.preset.genLookaheadFrames)", "\(c.feature)", c.note, clip.name,
                            medians[i].map { String(format: "%.1f", $0) } ?? "nan", String(format: "%+.0f", shifts[i]),
                            String(format: "%.3f", peak),
                        ].joined(separator: "\t") + "\n"
                    }
                    rp.contentOverride = nil
                    rp.setStaticPitchShift(nil)
                }
            }
            Memory.clearCache()
        }
        XCTAssertEqual(checkOut.count, clips.count)
        try manifest.write(to: outRoot.appendingPathComponent("manifest.tsv"), atomically: true, encoding: .utf8)
        try checks.write(to: outRoot.appendingPathComponent("checks.txt"), atomically: true, encoding: .utf8)
    }
}
