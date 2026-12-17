import Foundation
import MLX
import MVCInference
import XCTest

final class MVCInferenceParityTests: XCTestCase {
    private let weightsDir = URL(fileURLWithPath: "/tmp/mvc-swift-weights")

    func testOnlinePitchTrackerCausal() {
        let tr1 = OnlinePitchTracker(policy: "P2", targetHz: 285.0, pitchOffsetSemitones: 0.0)
        let tr2 = OnlinePitchTracker(policy: "P2", targetHz: 285.0, pitchOffsetSemitones: 0.0)
        let hzA = (0..<60).map { Float(120 + ($0 % 15)) }
        let uvA = [Float](repeating: 1.0, count: 60)
        let cfA = [Float](repeating: 0.9, count: 60)
        var hzB = hzA
        for i in 40..<60 { hzB[i] = 280.0 }
        let outA = tr1.step(hz: hzA, uv: uvA, conf: cfA)
        let outB = tr2.step(hz: hzB, uv: uvA, conf: cfA)
        XCTAssertEqual(Array(outA[0..<40]), Array(outB[0..<40]))
    }

    func testFullPipelineParityAgainstPythonMLXAndBenchmark() throws {
        let goldenURL = weightsDir.appendingPathComponent("golden_ref.safetensors")
        let contentURL = weightsDir.appendingPathComponent("content_student_v3.safetensors")
        let rmvpeURL = weightsDir.appendingPathComponent("rmvpe_student.safetensors")
        let v6URL = weightsDir.appendingPathComponent("mvc_v6_pureon_voice_48k.safetensors")
        guard FileManager.default.fileExists(atPath: goldenURL.path),
              FileManager.default.fileExists(atPath: contentURL.path),
              FileManager.default.fileExists(atPath: rmvpeURL.path),
              FileManager.default.fileExists(atPath: v6URL.path) else {
            throw XCTSkip("Local safetensors golden fixtures not present in /tmp/mvc-swift-weights")
        }

        let g = try MLX.loadArrays(url: goldenURL)
        let w16 = g["w16"]!
        let refMel = g["mel"]!.asType(.float32).asArray(Float.self)
        let refHz = g["hz"]!.asType(.float32).asArray(Float.self)
        let refUV = g["uv"]!.asType(.float32).asArray(Float.self)
        let refPh = g["ph"]!.asType(.float32).asArray(Float.self)
        let refYOff = g["y_off"]!.asType(.float32).asArray(Float.self)
        let refYStream = g["y_stream"]!.asType(.float32).asArray(Float.self)

        // 1. CausalLogMel parity
        let melMod = CausalLogMelMLX()
        let melOut = melMod.forward(w16)
        eval(melOut)
        let melArr = melOut.asType(.float32).asArray(Float.self)
        let melMAE = mae(melArr, refMel)
        print(String(format: "  [Swift vs Python MLX] CausalLogMel MAE = %.3e", melMAE))
        XCTAssertLessThan(melMAE, 1e-4)

        // 2. RMVPEStudent parity
        let rmvpeMod = try RMVPEStudentMLX(safetensorsURL: rmvpeURL)
        let (hzOut, uvOut, _) = rmvpeMod.forwardFromMel(melOut, lookaheadMs: 20)
        eval(hzOut, uvOut)
        let hzArr = hzOut.asType(.float32).asArray(Float.self)
        let uvArr = uvOut.asType(.float32).asArray(Float.self)
        let hzMAE = mae(hzArr, refHz)
        let uvMatch = zip(uvArr, refUV).filter { abs($0 - $1) < 0.1 }.count
        print(String(format: "  [Swift vs Python MLX] RMVPEStudent hz MAE = %.3f Hz, uv match = %d/%d", hzMAE, uvMatch, refUV.count))
        XCTAssertLessThan(hzMAE, 1.0)
        XCTAssertGreaterThanOrEqual(uvMatch, refUV.count - 1)

        // 3. ContentStudent parity
        let contentMod = try ContentStudentMLX(safetensorsURL: contentURL)
        let phOut = contentMod.forwardFromMel(melOut, lookaheadMs: 40)
        eval(phOut)
        let phArr = phOut.asType(.float32).asArray(Float.self)
        let phMAE = mae(phArr, refPh)
        let phCos = cosine(phArr, refPh)
        print(String(format: "  [Swift vs Python MLX] ContentStudent-v3 MAE = %.3e, cos = %.6f", phMAE, phCos))
        XCTAssertLessThan(phMAE, 2e-3)
        XCTAssertGreaterThan(phCos, 0.9999)

        // 4. MVCV6Vits48 Offline & ContPhase Streaming parity
        let v6Mod = try MVCV6Vits48MLX(safetensorsURL: v6URL, voiceName: "pureon")
        let yOff = v6Mod.forward(ph: refPh, f0: refHz, uv: refUV)
        eval(yOff)
        let yOffArr = yOff.asType(.float32).asArray(Float.self)
        let offMAE = mae(yOffArr, refYOff)
        print(String(format: "  [Swift vs Python MLX] MVCV6Vits48 Offline forward MAE = %.3e", offMAE))
        XCTAssertLessThan(offMAE, 2e-3)

        v6Mod.reset()
        var streamOut: [Float] = []
        let dim = MVCConstants.contentDim
        for pos in stride(from: 0, to: 20, by: 2) {
            let phSlice = Array(refPh[(pos * dim)..<((pos + 8) * dim)])
            let f0Slice = Array(refHz[pos..<(pos + 8)])
            let uvSlice = Array(refUV[pos..<(pos + 8)])
            let yChunk = v6Mod.step(phChunk: phSlice, f0Chunk: f0Slice, uvChunk: uvSlice, lookaheadFrames: 6)
            eval(yChunk)
            streamOut.append(contentsOf: yChunk.asType(.float32).asArray(Float.self))
        }
        let streamMAE = mae(streamOut, refYStream)
        print(String(format: "  [Swift vs Python MLX] MVCV6Vits48 ContPhase stream MAE = %.3e", streamMAE))
        XCTAssertLessThan(streamMAE, 2e-3)

        // 5. End-to-End Pure Swift MVCEngine M1 Ultra Latency Benchmark (zero Python!)
        let engine = MVCEngine()
        try engine.loadModels(
            contentURL: contentURL,
            rmvpeURL: rmvpeURL,
            voiceURLs: ["pureon": v6URL],
            defaultVoice: "pureon",
            warmup: true
        )
        let w16Arr = w16.asType(.float32).asArray(Float.self)
        let (offAudio, offMs) = engine.convertUtterance(w16Arr, mode: .offline)
        XCTAssertEqual(offAudio.count, 48000)
        print(String(format: "  [Pure Swift M1 Ultra] Offline 1.0s -> 48kHz: %.1f ms (RTF %.3f)", offMs, offMs / 1000.0))

        // Steady-state benchmark (loop 2s = 100 chunks of 20ms, measure chunks 45..<100 after full 600ms rolling history)
        engine.reset()
        let w2s = w16Arr + w16Arr
        var chunkTimes: [Double] = []
        for pos in stride(from: 0, to: w2s.count - 320, by: 320) {
            let (out, dt) = engine.step(Array(w2s[pos..<(pos + 320)]), padInitial: true)
            XCTAssertEqual(out.count, 960)
            chunkTimes.append(dt)
        }
        let steady = Array(chunkTimes.dropFirst(45)).sorted()
        let p50 = steady[steady.count / 2]
        let p95 = steady[min(steady.count - 1, Int(Double(steady.count) * 0.95))]
        print(String(format: "  [Pure Swift M1 Ultra] Online 20ms chunk (48kHz full pipeline): p50=%.2fms p95=%.2fms RTF=%.3f", p50, p95, p50 / 20.0))
    }

    func testPureSwiftLoRATrainerReducesLossAndMergesCleanly() throws {
        let goldenURL = weightsDir.appendingPathComponent("golden_ref.safetensors")
        let contentURL = weightsDir.appendingPathComponent("content_student_v3.safetensors")
        let rmvpeURL = weightsDir.appendingPathComponent("rmvpe_student.safetensors")
        let baseURL = weightsDir.appendingPathComponent("mvc_v6_pureon_voice_48k.safetensors")
        guard FileManager.default.fileExists(atPath: goldenURL.path),
              FileManager.default.fileExists(atPath: contentURL.path),
              FileManager.default.fileExists(atPath: rmvpeURL.path),
              FileManager.default.fileExists(atPath: baseURL.path) else {
            throw XCTSkip("Local safetensors fixtures not present in /tmp/mvc-swift-weights")
        }

        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("mvc-lora-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        // Write a real 1.0s 48kHz target WAV from golden_ref y_off (scaled gently so target != base)
        let g = try MLX.loadArrays(url: goldenURL)
        let refY = g["y_off"]!.asType(.float32).asArray(Float.self).map { max(-0.95, min(0.95, $0 * 0.85)) }
        let wavURL = tmpDir.appendingPathComponent("clip_01.wav")
        try writeWavPcm16(refY, sampleRate: 48000, to: wavURL)

        var cfg = MVCLoRATrainingConfig()
        cfg.rank = 8
        cfg.alpha = 16.0
        cfg.steps = 12
        cfg.learningRate = 5e-4
        cfg.cropFrames = 64
        cfg.saveMerged = true
        cfg.saveAdapterOnly = true

        let trainer = MVCLoRATrainer()
        var lastStepMs: Double = 0
        let res = try trainer.train(
            audioFiles: [wavURL],
            baseModelURL: baseURL,
            contentURL: contentURL,
            rmvpeURL: rmvpeURL,
            outputDirectory: tmpDir,
            voiceName: "test_speaker",
            config: cfg
        ) { prog in
            if prog.phase == .training { lastStepMs = prog.avgStepMs }
        }

        print(String(format: "  [Pure Swift MLX LoRA] params=%d, loss %.4f -> %.4f, %.1f ms/step, elapsed=%.2fs",
                     res.trainableParamCount, res.initialLoss, res.finalLoss, lastStepMs, res.elapsedSeconds))
        XCTAssertGreaterThan(res.trainableParamCount, 100_000)
        XCTAssertLessThan(res.finalLoss, res.initialLoss)
        let mergedURL = try XCTUnwrap(res.mergedURL)
        let adapterURL = try XCTUnwrap(res.adapterURL)
        XCTAssertTrue(FileManager.default.fileExists(atPath: mergedURL.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: adapterURL.path))

        // Verify lightweight LoRA adapter merges cleanly onto base to match merged .safetensors
        let vMerged = try MVCV6Vits48MLX(safetensorsURL: mergedURL, voiceName: "merged")
        try vMerged.preloadVoice(name: "adapter", url: adapterURL, baseURL: baseURL)

        let refPh = g["ph"]!.asType(.float32).asArray(Float.self)
        let refHz = g["hz"]!.asType(.float32).asArray(Float.self)
        let refUV = g["uv"]!.asType(.float32).asArray(Float.self)
        let y1 = vMerged.forward(ph: refPh, f0: refHz, uv: refUV)
        try vMerged.switchVoice(name: "adapter")
        let y2 = vMerged.forward(ph: refPh, f0: refHz, uv: refUV)
        eval(y1, y2)
        let diff = mae(y1.asType(.float32).asArray(Float.self), y2.asType(.float32).asArray(Float.self))
        print(String(format: "  [Pure Swift MLX LoRA] Merged vs On-the-Fly Adapter MAE = %.3e", diff))
        XCTAssertLessThan(diff, 2e-3)
    }

    private func writeWavPcm16(_ samples: [Float], sampleRate: Int, to url: URL) throws {
        let byteCount = samples.count * 2
        var data = Data(capacity: 44 + byteCount)
        func le<T: FixedWidthInteger>(_ v: T) { var x = v.littleEndian; withUnsafeBytes(of: &x) { data.append(contentsOf: $0) } }
        data.append(contentsOf: "RIFF".utf8); le(UInt32(36 + byteCount))
        data.append(contentsOf: "WAVE".utf8); data.append(contentsOf: "fmt ".utf8)
        le(UInt32(16)); le(UInt16(1)); le(UInt16(1)); le(UInt32(sampleRate))
        le(UInt32(sampleRate * 2)); le(UInt16(2)); le(UInt16(16))
        data.append(contentsOf: "data".utf8); le(UInt32(byteCount))
        for s in samples { le(Int16((max(-1.0, min(1.0, s)) * 32767.0).rounded())) }
        try data.write(to: url)
    }

    private func mae(_ a: [Float], _ b: [Float]) -> Float {
        let n = min(a.count, b.count)
        guard n > 0 else { return .infinity }
        var sum: Double = 0
        for i in 0..<n { sum += abs(Double(a[i]) - Double(b[i])) }
        return Float(sum / Double(n))
    }

    private func cosine(_ a: [Float], _ b: [Float]) -> Float {
        let n = min(a.count, b.count)
        var dot: Double = 0, na: Double = 0, nb: Double = 0
        for i in 0..<n {
            let x = Double(a[i]), y = Double(b[i])
            dot += x * y; na += x * x; nb += y * y
        }
        return Float(dot / max(sqrt(na * nb), 1e-12))
    }
}
