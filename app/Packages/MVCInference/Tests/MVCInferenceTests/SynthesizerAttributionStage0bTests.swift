import Foundation
import MLX
import MVCInference
import XCTest

/// Opt-in Stage 0b export: finer zScale sweep and RVC-style kNN feature retrieval (no training).
/// Skips unless `MVC_S0B_OUT` is set. Same 8 clips / static pitch shift / wav format as `ListeningPackExportTests`.
///
/// Env:
/// - `MVC_S0B_OUT`      output root (`<out>/<condition>/<clip>.wav`, `<out>/manifest.tsv`, `<out>/checks.txt`).
/// - `MVC_S0_WEIGHTS`   shipped weights dir (default `/tmp/mvc-swift-weights`).
/// - `MVC_S0_VARIANTS`  zScale variants `mvc_v6_hybrid_zNNN.safetensors` (logs bias shifted by ln(z/0.66666));
///   the replica runs at `MVCV6Vits48MLX.referenceZScale` (0.66666) so these variants stay exact.
/// - `MVC_S0B_BANK`     kNN bank dir (default `/tmp/mvc-train/knn_bank`): `bankA_teacher.npy` `[N,768]` f32,
///   `bank_index.npy` `[N,2]` i32 (clip, frame), `bank_clips.txt`. Bank B (v3 student offline features) is
///   gathered here at exactly the same (clip, frame) indices.
/// - `MVC_S0B_BANK_AUDIO` bank wav dir (default `/tmp/mvc-train/score_pack/zhezhi_wav/zhezhi`).
/// - `MVC_S0_TEACHER`   input-clip teacher features (alignment diagnostics only).
///
/// kNN follows RVC: k = 8 by squared L2, weight = (1 / squared distance)^2 normalised,
/// f' = r * knn(f) + (1 - r) * f with f = v3 student offline 40 ms features; injected at shift 0, zScale unchanged.
final class SynthesizerAttributionStage0bTests: XCTestCase {
    private typealias LP = ListeningPackExportTests
    private typealias S0 = SynthesizerAttributionExportTests

    static func readNpyRaw(_ url: URL, descr: String) throws -> (shape: [Int], body: Data) {
        let d = try Data(contentsOf: url)
        let major = d[6]
        let hlen = major == 1 ? Int(d[8]) | Int(d[9]) << 8 : Int(d[8]) | Int(d[9]) << 8 | Int(d[10]) << 16 | Int(d[11]) << 24
        let hstart = major == 1 ? 10 : 12
        let header = String(data: d[hstart ..< (hstart + hlen)], encoding: .ascii) ?? ""
        guard header.contains("'\(descr)'"), header.contains("'fortran_order': False"),
              let open = header.range(of: "'shape': ("), let close = header[open.upperBound...].firstIndex(of: ")")
        else {
            throw NSError(domain: "npy", code: 2, userInfo: [NSLocalizedDescriptionKey: "unsupported npy header: \(header)"])
        }
        let shape = header[open.upperBound ..< close].split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
        return (shape, Data(d[(hstart + hlen)...]))
    }

    /// RVC-style kNN retrieval of every row of `q` `[T, C]` from `bank` `[N, C]`.
    static func knn(_ q: [[Float]], bank: MLXArray, bankSq: MLXArray, k: Int = 8) -> [[Float]] {
        let c = bank.dim(1)
        var out: [[Float]] = []
        out.reserveCapacity(q.count)
        var start = 0
        while start < q.count {
            let end = min(q.count, start + 256)
            let n = end - start
            let qa = MLXArray(q[start ..< end].flatMap(\.self), [n, c])
            let qSq = (qa * qa).sum(axis: -1, keepDims: true)
            let d2 = maximum(qSq - 2 * matmul(qa, bank.transposed()) + bankSq, MLXArray(Float(0)))
            let idx = argPartition(d2, kth: k - 1, axis: -1)[0..., 0 ..< k]
            let dk = takeAlong(d2, idx, axis: -1)
            var wt = MLX.pow(1 / maximum(dk, MLXArray(Float(1e-8))), 2)
            wt = wt / wt.sum(axis: -1, keepDims: true)
            let nb = bank[idx.flattened()].reshaped([n, k, c])
            let r = (nb * wt.expandedDimensions(axis: -1)).sum(axis: 1)
            eval(r)
            let flat = r.asArray(Float.self)
            for i in 0 ..< n { out.append(Array(flat[(i * c) ..< ((i + 1) * c)])) }
            start = end
        }
        return out
    }

    static func mix(_ a: [[Float]], _ b: [[Float]], r: Float) -> [[Float]] {
        zip(a, b).map { x, y in zip(x, y).map { r * $0 + (1 - r) * $1 } }
    }

    private enum Feature { case student, knnA(Float), knnB(Float) }

    private struct Condition {
        let name: String
        let voice: URL
        let preset: MVCLatencyPreset
        let feature: Feature
        let write: Bool
    }

    func testExportStage0b() throws {
        let env = ProcessInfo.processInfo.environment
        guard let outPath = env["MVC_S0B_OUT"] else { throw XCTSkip("MVC_S0B_OUT not set (opt-in export)") }
        let outRoot = URL(fileURLWithPath: outPath)
        let w = URL(fileURLWithPath: env["MVC_S0_WEIGHTS"] ?? "/tmp/mvc-swift-weights")
        let variants = URL(fileURLWithPath: env["MVC_S0_VARIANTS"] ?? "/tmp/mvc-train/weights_s0")
        let bankDir = URL(fileURLWithPath: env["MVC_S0B_BANK"] ?? "/tmp/mvc-train/knn_bank")
        let bankAudio = URL(fileURLWithPath: env["MVC_S0B_BANK_AUDIO"] ?? "/tmp/mvc-train/score_pack/zhezhi_wav/zhezhi")
        let teacherDir = URL(fileURLWithPath: env["MVC_S0_TEACHER"] ?? "/tmp/mvc-train/teacher_feats")
        let refListen = URL(fileURLWithPath: env["MVC_S0_REF_LISTEN"] ?? "/tmp/mvc-train/listen")
        let inDir = URL(fileURLWithPath: env["MVC_LISTEN_IN"] ?? "/tmp/mvc-train/eval_inputs")
        let st = { (n: String) in w.appendingPathComponent(n + ".safetensors") }
        let zv = { (t: String) in variants.appendingPathComponent("mvc_v6_hybrid_\(t).safetensors") }
        let hybrid = st("mvc_v6_hybrid_zhezhi_48k")
        try FileManager.default.createDirectory(at: outRoot, withIntermediateDirectories: true)

        let names = try FileManager.default.contentsOfDirectory(atPath: inDir.path).filter { $0.hasSuffix(".wav") }.sorted()
        let clips = try names.map { try (name: $0, pcm: LP.readWav16(inDir.appendingPathComponent($0))) }
        var checks = ""
        func log(_ s: String) { print("[S0B] " + s); checks += s + "\n" }

        let probe = try StreamingPipelineReplica(contentURL: st("content_student_v3"), rmvpeURL: st("rmvpe_student"), voiceURL: hybrid)
        let medians = clips.map { probe.voicedMedianHz($0.pcm) }
        let shifts = medians.map { $0.map(LP.semitonesTo285) ?? 0 }
        let studentOff = clips.map { probe.offlineStudentFeatures($0.pcm) }

        // Banks.
        let (aShape, aBody) = try Self.readNpyRaw(bankDir.appendingPathComponent("bankA_teacher.npy"), descr: "<f4")
        let (iShape, iBody) = try Self.readNpyRaw(bankDir.appendingPathComponent("bank_index.npy"), descr: "<i4")
        let n = aShape[0], c = aShape[1]
        XCTAssertEqual(iShape, [n, 2]); XCTAssertEqual(c, MVCConstants.contentDim)
        let aFlat: [Float] = aBody.withUnsafeBytes { Array($0.bindMemory(to: Float.self).prefix(n * c)) }
        let idx: [Int32] = iBody.withUnsafeBytes { Array($0.bindMemory(to: Int32.self).prefix(n * 2)) }
        let bankClips = try String(contentsOf: bankDir.appendingPathComponent("bank_clips.txt"), encoding: .utf8)
            .split(separator: "\n").map(String.init)
        var bFlat = [Float](repeating: 0, count: n * c)
        var row = 0
        for (ci, name) in bankClips.enumerated() {
            guard row < n, Int(idx[row * 2]) <= ci, Int(idx[row * 2]) == ci else { continue }
            let f = autoreleasepool { probe.offlineStudentFeatures((try? LP.readWav16(bankAudio.appendingPathComponent(name))) ?? []) }
            while row < n, Int(idx[row * 2]) == ci {
                let t = min(Int(idx[row * 2 + 1]), f.count - 1)
                for k in 0 ..< c { bFlat[row * c + k] = f[t][k] }
                row += 1
            }
            if ci % 100 == 0 { Memory.clearCache() }
        }
        XCTAssertEqual(row, n, "bank B gathered rows")
        let bankA = MLXArray(aFlat, [n, c]), bankB = MLXArray(bFlat, [n, c])
        let aSq = (bankA * bankA).sum(axis: -1).expandedDimensions(axis: 0)
        let bSq = (bankB * bankB).sum(axis: -1).expandedDimensions(axis: 0)
        eval(bankA, bankB, aSq, bSq)
        log("bank N=\(n) C=\(c) (A teacher from python, B v3 student offline gathered at the same clip/frame indices)")
        let knnA = clips.indices.map { Self.knn(studentOff[$0], bank: bankA, bankSq: aSq) }
        let knnB = clips.indices.map { Self.knn(studentOff[$0], bank: bankB, bankSq: bSq) }

        // Diagnostics: where knn_A(student) lands in time vs the input's own teacher features, and self-similarities.
        var poolA = [Double](repeating: 0, count: 7), poolS = [Double](repeating: 0, count: 7)
        var cosB = 0.0, cosAstu = 0.0
        for i in clips.indices {
            let tea = try S0.readNpyF32(teacherDir.appendingPathComponent((clips[i].name as NSString).deletingPathExtension + ".npy"))
            for s in -3 ... 3 {
                poolA[s + 3] += S0.meanCos(knnA[i], tea, shift: s) / Double(clips.count)
                poolS[s + 3] += S0.meanCos(studentOff[i], tea, shift: s) / Double(clips.count)
            }
            cosB += S0.meanCos(knnB[i], studentOff[i], shift: 0) / Double(clips.count)
            cosAstu += S0.meanCos(knnA[i], studentOff[i], shift: 0) / Double(clips.count)
        }
        let fmt = { (xs: [Double]) in xs.map { String(format: "%.4f", $0) }.joined(separator: ",") }
        log("cos(student[t], teacher_in[t+s]) s=-3..3: " + fmt(poolS))
        log("cos(knnA(student)[t], teacher_in[t+s]) s=-3..3: " + fmt(poolA))
        log(String(format: "cos(knnA(student), student)=%.4f cos(knnB(student), student)=%.4f", cosAstu, cosB))
        Memory.clearCache()

        let p200 = MVCLatencyPreset.ms200, p120 = MVCLatencyPreset.ms120
        let conditions: [Condition] = [
            Condition(name: "s0b_check_hybrid_200", voice: hybrid, preset: p200, feature: .student, write: false),
            Condition(name: "s0b_check_hybrid_120", voice: hybrid, preset: p120, feature: .student, write: false),
            Condition(name: "s0b_knnA_r050_200", voice: hybrid, preset: p200, feature: .knnA(0.50), write: true),
            Condition(name: "s0b_knnA_r075_200", voice: hybrid, preset: p200, feature: .knnA(0.75), write: true),
            Condition(name: "s0b_knnB_r050_200", voice: hybrid, preset: p200, feature: .knnB(0.50), write: true),
            Condition(name: "s0b_knnB_r075_200", voice: hybrid, preset: p200, feature: .knnB(0.75), write: true),
            Condition(name: "s0b_z025_200", voice: zv("z025"), preset: p200, feature: .student, write: true),
            Condition(name: "s0b_z015_200", voice: zv("z015"), preset: p200, feature: .student, write: true),
            Condition(name: "s0b_z005_200", voice: zv("z005"), preset: p200, feature: .student, write: true),
            Condition(name: "s0b_z035_120", voice: zv("z035"), preset: p120, feature: .student, write: true),
            Condition(name: "s0b_z050_120", voice: zv("z050"), preset: p120, feature: .student, write: true),
        ]
        var manifest = "condition\tvoice\tF\tC\tL\tfeature\tclip\tmedian_f0_hz\tshift_st\tpeak\n"
        var voices: [URL] = []
        for cnd in conditions where !voices.contains(cnd.voice) { voices.append(cnd.voice) }
        for voice in voices {
            try autoreleasepool {
                let rp = try StreamingPipelineReplica(contentURL: st("content_student_v3"), rmvpeURL: st("rmvpe_student"), voiceURL: voice)
                for cnd in conditions where cnd.voice == voice {
                    let dir = outRoot.appendingPathComponent(cnd.name)
                    if cnd.write { try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true) }
                    rp.setPreset(cnd.preset)
                    var diffs: [Float] = []
                    for (i, clip) in clips.enumerated() {
                        rp.setStaticPitchShift(shifts[i])
                        rp.contentOverrideShift = 0
                        switch cnd.feature {
                            case .student: rp.contentOverride = nil
                            case let .knnA(r): rp.contentOverride = Self.mix(knnA[i], studentOff[i], r: r)
                            case let .knnB(r): rp.contentOverride = Self.mix(knnB[i], studentOff[i], r: r)
                        }
                        let y = LP.streamAligned(rp, clip.pcm)
                        XCTAssertEqual(y.count, clip.pcm.count * 3)
                        let refName = cnd.preset == p200 ? "v3_200ms" : "v3_120ms"
                        let ref = try? S0.readWavF32(refListen.appendingPathComponent(refName).appendingPathComponent(clip.name))
                        let diff = ref.map { S0.maxAbsDiff(y, $0) } ?? .nan
                        diffs.append(diff)
                        if !cnd.write { XCTAssertEqual(diff, 0) }
                        guard cnd.write else { continue }
                        try LP.writeWavF32(y, sampleRate: MVCConstants.outSR, to: dir.appendingPathComponent(clip.name))
                        let peak = y.reduce(Float(0)) { max($0, abs($1)) }
                        manifest += [
                            cnd.name, voice.lastPathComponent, "\(cnd.preset.chunkFrames)", "\(cnd.preset.contentLookaheadMs)",
                            "\(cnd.preset.genLookaheadFrames)", "\(cnd.feature)", clip.name,
                            medians[i].map { String(format: "%.1f", $0) } ?? "nan", String(format: "%+.0f", shifts[i]),
                            String(format: "%.3f", peak),
                        ].joined(separator: "\t") + "\n"
                    }
                    log("\(cnd.name) max|diff| vs v3_\(cnd.preset.latencyMs)ms min..max = \(diffs.min()!)..\(diffs.max()!)")
                    rp.contentOverride = nil
                    rp.setStaticPitchShift(nil)
                }
            }
            Memory.clearCache()
        }
        try manifest.write(to: outRoot.appendingPathComponent("manifest.tsv"), atomically: true, encoding: .utf8)
        try checks.write(to: outRoot.appendingPathComponent("checks.txt"), atomically: true, encoding: .utf8)
    }
}
