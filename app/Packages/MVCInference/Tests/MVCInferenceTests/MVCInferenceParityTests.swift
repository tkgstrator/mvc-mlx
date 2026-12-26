import AVFoundation
import Foundation
import MLX
import MVCInference
import XCTest

final class MVCInferenceParityTests: XCTestCase {
    private let weightsDir = URL(fileURLWithPath: "/tmp/mvc-swift-weights")

    /// Golden v6 voice: the renamed `mvc_v6_pureon_zhezhi_48k` export reproduces the documented MAEs;
    /// the legacy name is still accepted when present.
    private var goldenVoiceURL: URL {
        let names = ["mvc_v6_pureon_voice_48k", "mvc_v6_pureon_zhezhi_48k"]
        let urls = names.map { weightsDir.appendingPathComponent($0 + ".safetensors") }
        return urls.first { FileManager.default.fileExists(atPath: $0.path) } ?? urls[0]
    }

    func testOnlinePitchTrackerCausal() {
        let tr1 = OnlinePitchTracker(policy: "P2", targetHz: 285.0, pitchOffsetSemitones: 0.0)
        let tr2 = OnlinePitchTracker(policy: "P2", targetHz: 285.0, pitchOffsetSemitones: 0.0)
        let hzA = (0 ..< 60).map { Float(120 + ($0 % 15)) }
        let uvA = [Float](repeating: 1.0, count: 60)
        let cfA = [Float](repeating: 0.9, count: 60)
        var hzB = hzA
        for i in 40 ..< 60 { hzB[i] = 280.0 }
        let outA = tr1.step(hz: hzA, uv: uvA, conf: cfA)
        let outB = tr2.step(hz: hzB, uv: uvA, conf: cfA)
        XCTAssertEqual(Array(outA[0 ..< 40]), Array(outB[0 ..< 40]))
    }

    /// 100% self-contained Pure Swift MLX end-to-end test (zero external weights; runs on CI).
    /// Covers: MVCEngine load, offline 48 kHz convert, streaming 20 ms ContPhase chunks,
    /// multi-format (.wav / .flac / .m4a) LoRA training via MVCLoRATrainer, adapter & merged export,
    /// and merged vs on-the-fly adapter parity.
    func testSelfContainedEndToEndEngineAndLoRATraining() throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("mvc-ci-e2e-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let rmvpeURL = tmpDir.appendingPathComponent("rmvpe_student.safetensors")
        let contentURL = tmpDir.appendingPathComponent("content_student_v3.safetensors")
        let baseURL = tmpDir.appendingPathComponent("mvc_v6_base_48k.safetensors")
        try writeSyntheticRMVPE(to: rmvpeURL)
        try writeSyntheticContent(to: contentURL)
        try writeSyntheticV6(to: baseURL)

        // 1. MVCEngine load + Offline 48 kHz + Streaming 20 ms chunks
        let engine = MVCEngine()
        try engine.loadModels(
            contentURL: contentURL,
            rmvpeURL: rmvpeURL,
            voiceURLs: ["base": baseURL],
            defaultVoice: "base",
            baseVoiceURL: baseURL,
            warmup: false,
        )
        XCTAssertTrue(engine.snapshot().isLoaded)

        let pcm16k = (0 ..< 16000).map { Float(sin(2.0 * Double.pi * 220.0 * Double($0) / 16000.0)) * 0.25 }
        let (offOut, _) = engine.convertUtterance(pcm16k, mode: .offline)
        XCTAssertEqual(offOut.count, 48000)
        XCTAssertTrue(offOut.allSatisfy(\.isFinite))

        engine.reset()
        for c in 0 ..< 5 {
            let slice = Array(pcm16k[(c * 320) ..< ((c + 1) * 320)])
            let (chunkOut, _) = engine.step(slice, padInitial: true)
            XCTAssertEqual(chunkOut.count, 960)
            XCTAssertTrue(chunkOut.allSatisfy(\.isFinite))
        }

        // 2. Multi-format training dataset (.wav + .flac + .m4a)
        let dataDir = tmpDir.appendingPathComponent("clips")
        try FileManager.default.createDirectory(at: dataDir, withIntermediateDirectories: true)
        let target48k = (0 ..< 48000).map { i -> Float in
            let t = Double(i) / 48000.0
            return Float(0.30 * sin(2.0 * Double.pi * 260.0 * t) + 0.12 * sin(2.0 * Double.pi * 520.0 * t))
        }
        let wavURL = dataDir.appendingPathComponent("clip_01.wav")
        let flacURL = dataDir.appendingPathComponent("clip_02.flac")
        let m4aURL = dataDir.appendingPathComponent("clip_03.m4a")
        try writeWavPcm16(target48k, sampleRate: 48000, to: wavURL)
        try writeAudioViaAVAudioFile(target48k, sampleRate: 48000, formatID: kAudioFormatFLAC, to: flacURL)
        try writeAudioViaAVAudioFile(target48k, sampleRate: 48000, formatID: kAudioFormatMPEG4AAC, to: m4aURL)

        var cfg = MVCLoRATrainingConfig()
        cfg.rank = 8
        cfg.alpha = 16.0
        cfg.steps = 4
        cfg.learningRate = 5e-4
        cfg.cropFrames = 32
        cfg.saveMerged = true
        cfg.saveAdapterOnly = true

        let outDir = tmpDir.appendingPathComponent("lora_out")
        let trainer = MVCLoRATrainer()
        var sawTrainingPhase = false
        let res = try trainer.train(
            audioFiles: [wavURL, flacURL, m4aURL],
            baseModelURL: baseURL,
            contentURL: contentURL,
            rmvpeURL: rmvpeURL,
            outputDirectory: outDir,
            voiceName: "ci_voice",
            config: cfg,
        ) { prog in
            if prog.phase == .training { sawTrainingPhase = true }
        }

        XCTAssertTrue(sawTrainingPhase)
        XCTAssertEqual(res.clipCount, 3)
        XCTAssertGreaterThan(res.trainableParamCount, 100_000)
        XCTAssertTrue(res.initialLoss.isFinite && res.finalLoss.isFinite)
        XCTAssertGreaterThan(res.initialLoss, 0)

        let mergedURL = try XCTUnwrap(res.mergedURL)
        let adapterURL = try XCTUnwrap(res.adapterURL)
        XCTAssertTrue(FileManager.default.fileExists(atPath: mergedURL.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: adapterURL.path))

        // 3. Verify merged vs on-the-fly adapter merge parity & MVCEngine hot-load
        let vMerged = try MVCV6Vits48MLX(safetensorsURL: mergedURL, voiceName: "merged")
        try vMerged.preloadVoice(name: "adapter", url: adapterURL, baseURL: baseURL)

        let T = 16
        let ph = [Float](repeating: 0.05, count: T * MVCConstants.contentDim)
        let f0 = [Float](repeating: 240.0, count: T)
        let uv = [Float](repeating: 1.0, count: T)
        let y1 = vMerged.forward(ph: ph, f0: f0, uv: uv)
        try vMerged.switchVoice(name: "adapter")
        let y2 = vMerged.forward(ph: ph, f0: f0, uv: uv)
        eval(y1, y2)
        let diff = mae(y1.asType(.float32).asArray(Float.self), y2.asType(.float32).asArray(Float.self))
        XCTAssertLessThan(diff, 2e-3)

        try engine.preloadVoice(name: "ci_voice", url: adapterURL)
        try engine.switchVoice(name: "ci_voice")
        let (loraOut, _) = engine.convertUtterance(Array(pcm16k.prefix(8000)), mode: .offline)
        XCTAssertEqual(loraOut.count, 24000)
        XCTAssertTrue(loraOut.allSatisfy(\.isFinite))
    }

    private func writeAudioViaAVAudioFile(_ samples: [Float], sampleRate: Int, formatID: AudioFormatID, to url: URL) throws {
        let pcmFmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Double(sampleRate), channels: 1, interleaved: false)!
        let buf = AVAudioPCMBuffer(pcmFormat: pcmFmt, frameCapacity: AVAudioFrameCount(samples.count))!
        buf.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer { src in
            buf.floatChannelData![0].update(from: src.baseAddress!, count: samples.count)
        }
        var settings: [String: Any] = [
            AVFormatIDKey: formatID,
            AVSampleRateKey: Double(sampleRate),
            AVNumberOfChannelsKey: 1,
        ]
        if formatID == kAudioFormatFLAC { settings[AVLinearPCMBitDepthKey] = 24 }
        if formatID == kAudioFormatMPEG4AAC { settings[AVEncoderBitRateKey] = 192_000 }
        let file = try AVAudioFile(forWriting: url, settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
        try file.write(from: buf)
    }

    private func writeSyntheticRMVPE(to url: URL) throws {
        let w = 64
        var t: [String: MLXArray] = [
            "meta.width": MLXArray([Int32(w)]),
            "meta.blocks": MLXArray([Int32(1)]),
            "meta.kernel": MLXArray([Int32(5)]),
            "meta.dilations": MLXArray([Int32(1)]),
            "meta.lookaheads_ms": MLXArray([Int32(20)]),
            "stem.wt": MLXArray.zeros([128, w], dtype: .float16),
            "stem.b": MLXArray.zeros([w], dtype: .float16),
            "stem_norm.w": MLXArray.ones([w], dtype: .float16),
            "stem_norm.b": MLXArray.zeros([w], dtype: .float16),
            "b0.dw.w": MLXArray.zeros([5, w], dtype: .float16),
            "b0.dw.b": MLXArray.zeros([w], dtype: .float16),
            "b0.norm.w": MLXArray.ones([w], dtype: .float16),
            "b0.norm.b": MLXArray.zeros([w], dtype: .float16),
            "b0.pw1.wt": MLXArray.zeros([w, w * 2], dtype: .float16),
            "b0.pw1.b": MLXArray.zeros([w * 2], dtype: .float16),
            "b0.pw2.wt": MLXArray.zeros([w * 2, w], dtype: .float16),
            "b0.pw2.b": MLXArray.zeros([w], dtype: .float16),
            "b0.gamma": MLXArray.ones([w], dtype: .float16),
            "h0.norm.w": MLXArray.ones([w], dtype: .float16),
            "h0.norm.b": MLXArray.zeros([w], dtype: .float16),
            "h0.fc1.wt": MLXArray.zeros([w, w], dtype: .float16),
            "h0.fc1.b": MLXArray.zeros([w], dtype: .float16),
            "h0.fc2.wt": MLXArray.zeros([w, 361], dtype: .float16),
        ]
        // Bias voicing logit positive and bin ~180 (~260 Hz) high so pitch is voiced
        var fc2b = [Float](repeating: -2.0, count: 361)
        fc2b[180] = 4.0
        fc2b[360] = 3.0
        t["h0.fc2.b"] = MLXArray(fc2b).asType(.float16)
        try MLX.save(arrays: t, url: url)
    }

    private func writeSyntheticContent(to url: URL) throws {
        let d = 64
        let t: [String: MLXArray] = [
            "meta.dim": MLXArray([Int32(d)]),
            "meta.blocks": MLXArray([Int32(1)]),
            "meta.heads": MLXArray([Int32(2)]),
            "meta.window": MLXArray([Int32(16)]),
            "meta.pos_kernel": MLXArray([Int32(7)]),
            "meta.n_mels": MLXArray([Int32(128)]),
            "meta.stem_conv2d": MLXArray([Int32(0)]),
            "meta.lookaheads_ms": MLXArray([Int32(20), Int32(40)]),
            "stem.wt": MLXArray.zeros([128, d], dtype: .float16),
            "stem.b": MLXArray.zeros([d], dtype: .float16),
            "stem_norm.w": MLXArray.ones([d], dtype: .float16),
            "stem_norm.b": MLXArray.zeros([d], dtype: .float16),
            "b0.norm_pos.w": MLXArray.ones([d], dtype: .float16),
            "b0.norm_pos.b": MLXArray.zeros([d], dtype: .float16),
            "b0.pos.w": MLXArray.zeros([7, d], dtype: .float16),
            "b0.pos.b": MLXArray.zeros([d], dtype: .float16),
            "b0.norm_attn.w": MLXArray.ones([d], dtype: .float16),
            "b0.norm_attn.b": MLXArray.zeros([d], dtype: .float16),
            "b0.qkv.wt": MLXArray.zeros([d, d * 3], dtype: .float16),
            "b0.qkv.b": MLXArray.zeros([d * 3], dtype: .float16),
            "b0.proj.wt": MLXArray.zeros([d, d], dtype: .float16),
            "b0.proj.b": MLXArray.zeros([d], dtype: .float16),
            "b0.gamma_attn": MLXArray.ones([d], dtype: .float16),
            "b0.norm_ffn.w": MLXArray.ones([d], dtype: .float16),
            "b0.norm_ffn.b": MLXArray.zeros([d], dtype: .float16),
            "b0.fc1.wt": MLXArray.zeros([d, d * 2], dtype: .float16),
            "b0.fc1.b": MLXArray.zeros([d * 2], dtype: .float16),
            "b0.fc2.wt": MLXArray.zeros([d * 2, d], dtype: .float16),
            "b0.fc2.b": MLXArray.zeros([d], dtype: .float16),
            "b0.gamma_ffn": MLXArray.ones([d], dtype: .float16),
            "h0.norm.w": MLXArray.ones([d], dtype: .float16),
            "h0.norm.b": MLXArray.zeros([d], dtype: .float16),
            "h0.fc.wt": MLXArray.zeros([d, 768], dtype: .float16),
            "h0.fc.b": MLXArray.zeros([768], dtype: .float16),
            "h1.norm.w": MLXArray.ones([d], dtype: .float16),
            "h1.norm.b": MLXArray.zeros([d], dtype: .float16),
            "h1.fc.wt": MLXArray.zeros([d, 768], dtype: .float16),
            "h1.fc.b": MLXArray.zeros([768], dtype: .float16),
        ]
        try MLX.save(arrays: t, url: url)
    }

    private func writeSyntheticV6(to url: URL) throws {
        var t: [String: MLXArray] = [
            "meta.sr": MLXArray([Int32(48000)]),
            "meta.hop": MLXArray([Int32(480)]),
            "meta.mrf_modes": MLXArray([Int32(2), Int32(1), Int32(0), Int32(0)]),
            "front.emb_w": MLXArray.zeros([768, 192], dtype: .float32),
            "front.emb_b": MLXArray.zeros([192], dtype: .float32),
            "front.pitch_emb": MLXArray.zeros([256, 192], dtype: .float32),
            "front.proj_w": MLXArray.zeros([192, 384], dtype: .float32),
            "front.proj_b": MLXArray.zeros([384], dtype: .float32),
        ]
        for l in 0 ..< 6 {
            let p = "front.l\(l)."
            t[p + "qkv_w"] = MLXArray.zeros([192, 576], dtype: .float32)
            t[p + "qkv_b"] = MLXArray.zeros([576], dtype: .float32)
            t[p + "o_w"] = MLXArray.zeros([192, 192], dtype: .float32)
            t[p + "o_b"] = MLXArray.zeros([192], dtype: .float32)
            t[p + "rel_k"] = MLXArray.zeros([21, 96], dtype: .float32)
            t[p + "rel_v"] = MLXArray.zeros([21, 96], dtype: .float32)
            t[p + "ln1_g"] = MLXArray.ones([192], dtype: .float32)
            t[p + "ln1_b"] = MLXArray.zeros([192], dtype: .float32)
            t[p + "f1_w"] = MLXArray.zeros([576, 768], dtype: .float32)
            t[p + "f1_b"] = MLXArray.zeros([768], dtype: .float32)
            t[p + "f2_w"] = MLXArray.zeros([2304, 192], dtype: .float32)
            t[p + "f2_b"] = MLXArray.zeros([192], dtype: .float32)
            t[p + "ln2_g"] = MLXArray.ones([192], dtype: .float32)
            t[p + "ln2_b"] = MLXArray.zeros([192], dtype: .float32)
        }
        for fi in 0 ..< 4 {
            let p = "flow.f\(fi)."
            t[p + "pre_w"] = MLXArray.zeros([96, 192], dtype: .float32)
            t[p + "pre_b"] = MLXArray.zeros([192], dtype: .float32)
            t[p + "post_w"] = MLXArray.zeros([192, 96], dtype: .float32)
            t[p + "post_b"] = MLXArray.zeros([96], dtype: .float32)
            for li in 0 ..< 3 {
                t[p + "in_w.\(li)"] = MLXArray.zeros([960, 384], dtype: .float32)
                t[p + "in_b.\(li)"] = MLXArray.zeros([384], dtype: .float32)
                let rsOut = (li == 2) ? 192 : 384
                t[p + "rs_w.\(li)"] = MLXArray.zeros([192, rsOut], dtype: .float32)
                t[p + "rs_b.\(li)"] = MLXArray.zeros([rsOut], dtype: .float32)
            }
        }
        // Decoder (small non-zero weights on pre/up/nz/post so audio & gradients are non-trivial!)
        t["dec.pre_w"] = MLXArray.full([1344, 512], values: MLXArray(Float(0.01)), dtype: .float16)
        t["dec.pre_b"] = MLXArray.zeros([512], dtype: .float16)
        t["dec.post_w"] = MLXArray.full([1, 7, 32], values: MLXArray(Float(0.05)), dtype: .float32)
        t["dec.src_lin"] = MLXArray([Float(1.0), Float(0.0)])

        let stageSpecs: [(ch: Int, inCh: Int, up: Int, nzIn: Int, mode: Int)] = [
            (256, 512, 12, 80, 2),
            (128, 256, 10, 8, 1),
            (64, 128, 2, 4, 0),
            (32, 64, 2, 0, 0),
        ]
        for (si, st) in stageSpecs.enumerated() {
            t["dec.s\(si).up_w"] = MLXArray.full([st.inCh, 2 * st.up * st.ch], values: MLXArray(Float(0.01)), dtype: .float16)
            t["dec.s\(si).up_b"] = MLXArray.zeros([st.ch], dtype: .float16)
            t["dec.s\(si).nz_w"] = st.nzIn > 0
                ? MLXArray.full([st.nzIn, st.ch], values: MLXArray(Float(0.05)), dtype: .float16)
                : MLXArray.full([st.ch], values: MLXArray(Float(0.05)), dtype: .float16)
            t["dec.s\(si).nz_b"] = MLXArray.zeros([st.ch], dtype: .float16)
            if st.mode == 1 {
                for di in 0 ..< 3 {
                    t["dec.s\(si).mrf.d\(di).c1_w"] = MLXArray.zeros([3 * st.ch, 11, st.ch], dtype: .float16)
                    t["dec.s\(si).mrf.d\(di).c1_b"] = MLXArray.zeros([3 * st.ch], dtype: .float16)
                    t["dec.s\(si).mrf.d\(di).c2_w"] = MLXArray.zeros([3 * st.ch, 11, st.ch], dtype: .float16)
                    t["dec.s\(si).mrf.d\(di).c2_b"] = MLXArray.zeros([3 * st.ch], dtype: .float16)
                }
            } else {
                for (bi, k) in [3, 7, 11].enumerated() {
                    for di in 0 ..< 3 {
                        let wArr = (st.mode == 2)
                            ? MLXArray.zeros([k * st.ch, st.ch], dtype: .float16)
                            : MLXArray.zeros([st.ch, k, st.ch], dtype: .float16)
                        t["dec.s\(si).rb\(bi).d\(di).c1_w"] = wArr
                        t["dec.s\(si).rb\(bi).d\(di).c1_b"] = MLXArray.zeros([st.ch], dtype: .float16)
                        t["dec.s\(si).rb\(bi).d\(di).c2_w"] = wArr
                        t["dec.s\(si).rb\(bi).d\(di).c2_b"] = MLXArray.zeros([st.ch], dtype: .float16)
                    }
                }
            }
        }
        try MLX.save(arrays: t, url: url)
    }

    func testFullPipelineParityAgainstPythonMLXAndBenchmark() throws {
        let goldenURL = weightsDir.appendingPathComponent("golden_ref.safetensors")
        let contentURL = weightsDir.appendingPathComponent("content_student_v3.safetensors")
        let rmvpeURL = weightsDir.appendingPathComponent("rmvpe_student.safetensors")
        let v6URL = goldenVoiceURL
        guard FileManager.default.fileExists(atPath: goldenURL.path),
              FileManager.default.fileExists(atPath: contentURL.path),
              FileManager.default.fileExists(atPath: rmvpeURL.path),
              FileManager.default.fileExists(atPath: v6URL.path)
        else {
            throw XCTSkip("Local safetensors golden fixtures not present in /tmp/mvc-swift-weights")
        }

        let g = try MLX.loadArrays(url: goldenURL)
        let w16 = try XCTUnwrap(g["w16"])
        let refMel = try XCTUnwrap(g["mel"]?.asType(.float32).asArray(Float.self))
        let refHz = try XCTUnwrap(g["hz"]?.asType(.float32).asArray(Float.self))
        let refUV = try XCTUnwrap(g["uv"]?.asType(.float32).asArray(Float.self))
        let refPh = try XCTUnwrap(g["ph"]?.asType(.float32).asArray(Float.self))
        let refYOff = try XCTUnwrap(g["y_off"]?.asType(.float32).asArray(Float.self))
        let refYStream = try XCTUnwrap(g["y_stream"]?.asType(.float32).asArray(Float.self))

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
        // Python reference (golden_ref) is generated with the training zScale, not the app default.
        let v6Mod = try MVCV6Vits48MLX(safetensorsURL: v6URL, voiceName: "pureon", zScale: MVCV6Vits48MLX.referenceZScale)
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
            let phSlice = Array(refPh[(pos * dim) ..< ((pos + 8) * dim)])
            let f0Slice = Array(refHz[pos ..< (pos + 8)])
            let uvSlice = Array(refUV[pos ..< (pos + 8)])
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
            warmup: true,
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
            let (out, dt) = engine.step(Array(w2s[pos ..< (pos + 320)]), padInitial: true)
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
        let baseURL = goldenVoiceURL
        guard FileManager.default.fileExists(atPath: goldenURL.path),
              FileManager.default.fileExists(atPath: contentURL.path),
              FileManager.default.fileExists(atPath: rmvpeURL.path),
              FileManager.default.fileExists(atPath: baseURL.path)
        else {
            throw XCTSkip("Local safetensors fixtures not present in /tmp/mvc-swift-weights")
        }

        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("mvc-lora-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        // Write a real 1.0s 48kHz target WAV from golden_ref y_off (scaled gently so target != base)
        let g = try MLX.loadArrays(url: goldenURL)
        let refY = try XCTUnwrap(g["y_off"]?.asType(.float32).asArray(Float.self).map { max(-0.95, min(0.95, $0 * 0.85)) })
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
            config: cfg,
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

        let refPh = try XCTUnwrap(g["ph"]?.asType(.float32).asArray(Float.self))
        let refHz = try XCTUnwrap(g["hz"]?.asType(.float32).asArray(Float.self))
        let refUV = try XCTUnwrap(g["uv"]?.asType(.float32).asArray(Float.self))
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
        func le(_ v: some FixedWidthInteger) { var x = v.littleEndian; withUnsafeBytes(of: &x) { data.append(contentsOf: $0) } }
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
        for i in 0 ..< n { sum += abs(Double(a[i]) - Double(b[i])) }
        return Float(sum / Double(n))
    }

    private func cosine(_ a: [Float], _ b: [Float]) -> Float {
        let n = min(a.count, b.count)
        var dot: Double = 0, na: Double = 0, nb: Double = 0
        for i in 0 ..< n {
            let x = Double(a[i]), y = Double(b[i])
            dot += x * y; na += x * x; nb += y * y
        }
        return Float(dot / max(sqrt(na * nb), 1e-12))
    }
}
