import Foundation
import MLX
@_spi(Testing) import MVCInference
import XCTest

/// Opt-in `MVCLoRATrainer` improvements: speaker-bias LR, gradient accumulation, EMA, voiced crops, log-mel loss, Stage 0 MRF.
final class LoRAV2ImprovementsTests: XCTestCase {
    private var urls: SyntheticFixtures.URLs!
    private var base: URL!
    private var clip: URL!

    override func setUpWithError() throws {
        urls = try SyntheticFixtures.make()
        // The shared fixture zeroes every MRF kernel, which makes all Stage 0 gradients vanish (c1 and c2 multiply each other).
        var arrays = SyntheticFixtures.v6()
        var rng = SyntheticFixtures.RNG(71)
        for key in stage0Keys { arrays[key] = SyntheticFixtures.rnd(arrays[key]!.shape, 0.02, &rng) }
        base = urls.dir.appendingPathComponent("v6_stage0.safetensors")
        try MLX.save(arrays: arrays, url: base)
        clip = urls.dir.appendingPathComponent("clip.wav")
        try writeWav48k(SyntheticFixtures.speechLike(seconds: 1.5), to: clip) // 150 frames, so crops have room to move
    }

    override func tearDownWithError() throws { if let urls { try? FileManager.default.removeItem(at: urls.dir) } }

    // MARK: Helpers

    private var stage0Keys: [String] {
        (0 ..< 3).flatMap { b in (0 ..< 3).flatMap { d in ["c1_w", "c2_w"].map { "dec.s0.rb\(b).d\(d).\($0)" } } }.sorted()
    }

    private func writeWav48k(_ pcm16k: [Float], to url: URL) throws {
        let byteCount = pcm16k.count * 3 * 2
        var data = Data(capacity: 44 + byteCount)
        func le(_ v: some FixedWidthInteger) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        data.append(contentsOf: "RIFF".utf8); le(UInt32(36 + byteCount))
        data.append(contentsOf: "WAVEfmt ".utf8)
        le(UInt32(16)); le(UInt16(1)); le(UInt16(1)); le(UInt32(48000)); le(UInt32(96000)); le(UInt16(2)); le(UInt16(16))
        data.append(contentsOf: "data".utf8); le(UInt32(byteCount))
        for s in pcm16k { for _ in 0 ..< 3 { le(Int16((max(-1, min(1, s)) * 32767).rounded())) } }
        try data.write(to: url)
    }

    private func train(
        _ name: String, _ configure: (inout MVCLoRATrainingConfig) -> Void,
    ) throws -> (result: MVCLoRATrainingResult, losses: [Float]) {
        var cfg = MVCLoRATrainingConfig()
        cfg.rank = 4
        cfg.alpha = 8
        cfg.steps = 4
        cfg.learningRate = 1e-3
        cfg.cropFrames = 32
        configure(&cfg)
        var losses: [Float] = []
        let result = try MVCLoRATrainer().train(
            audioFiles: [clip], baseModelURL: base, contentURL: urls.content, rmvpeURL: urls.rmvpe,
            outputDirectory: urls.dir.appendingPathComponent(name), voiceName: "spk", config: cfg,
        ) { if $0.phase == .training { losses.append($0.loss) } }
        XCTAssertEqual(losses.count, cfg.steps, "progress keeps counting optimizer steps")
        XCTAssertTrue(losses.allSatisfy(\.isFinite), "\(name): \(losses)")
        return (result, losses)
    }

    private func enableEverything(_ cfg: inout MVCLoRATrainingConfig) {
        cfg.trainSpeakerBiases = true
        cfg.speakerBiasLRMultiplier = 8
        cfg.gradAccumSteps = 2
        cfg.emaDecay = 0.98
        cfg.voicedCropPriority = 0.8
        cfg.melLossWeight = 2.0
        cfg.includeStage0MRF = true
    }

    private func adapter(_ run: (result: MVCLoRATrainingResult, losses: [Float])) throws -> [String: MLXArray] {
        try MLX.loadArrays(url: XCTUnwrap(run.result.adapterURL))
    }

    private func maxDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        MLX.abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    private func biasMagnitude(_ tensors: [String: MLXArray]) -> Float {
        tensors.filter { $0.key.hasPrefix("lora_bias.") }.values
            .reduce(Float(0)) { $0 + MLX.abs($1.asType(.float32)).sum().item(Float.self) }
    }

    // MARK: Config & key selection

    func testDefaultsAreNeutral() {
        let cfg = MVCLoRATrainingConfig()
        XCTAssertFalse(cfg.trainSpeakerBiases)
        XCTAssertEqual(cfg.speakerBiasLRMultiplier, 1)
        XCTAssertEqual(cfg.gradAccumSteps, 1)
        XCTAssertEqual(cfg.emaDecay, 0)
        XCTAssertEqual(cfg.voicedCropPriority, 0)
        XCTAssertEqual(cfg.melLossWeight, 0)
        XCTAssertFalse(cfg.includeStage0MRF)
        XCTAssertEqual(cfg.steps, 400)
        XCTAssertEqual(cfg.learningRate, 2e-4)
    }

    func testRecommendedV2Recipe() {
        let cfg = MVCLoRATrainingConfig.recommendedV2
        XCTAssertEqual(cfg.rank, 16)
        XCTAssertEqual(cfg.alpha, 32)
        XCTAssertEqual(cfg.steps, 200)
        XCTAssertEqual(cfg.learningRate, 2.5e-4)
        XCTAssertEqual(cfg.weightDecay, 1e-4)
        XCTAssertEqual(cfg.cropFrames, 96)
        XCTAssertEqual(cfg.gradClipNorm, 2)
        XCTAssertTrue(cfg.trainSpeakerBiases)
        XCTAssertEqual(cfg.speakerBiasLRMultiplier, 10)
        XCTAssertEqual(cfg.gradAccumSteps, 4)
        XCTAssertEqual(cfg.emaDecay, 0.98)
        XCTAssertEqual(cfg.voicedCropPriority, 0.8)
        XCTAssertEqual(cfg.melLossWeight, 3)
        XCTAssertFalse(cfg.includeStage0MRF)
    }

    func testStage0MRFIsOptInAndAddsExactlyTheEighteen2DKernels() {
        let weights = SyntheticFixtures.v6()
        let standard = Set(MVCLoRATrainer.selectLoRATargetKeys(from: weights))
        let extended = Set(MVCLoRATrainer.selectLoRATargetKeys(from: weights, includeStage0MRF: true))
        XCTAssertEqual(standard.count, 63)
        XCTAssertEqual(extended.count, 81)
        XCTAssertEqual(extended.subtracting(standard).sorted(), stage0Keys)
    }

    // MARK: Full-feature run

    func testAllFeaturesTogetherTrainAndMergeInParity() throws {
        let full = try train("full", enableEverything)
        let unit = try train("unit") { enableEverything(&$0); $0.speakerBiasLRMultiplier = 1 }
        let tensors = try adapter(full)
        XCTAssertGreaterThan(try biasMagnitude(adapter(unit)), 0)
        XCTAssertGreaterThan(biasMagnitude(tensors), try biasMagnitude(adapter(unit)))

        let loraKeys = tensors.keys.filter { $0.hasPrefix("lora.") && $0.hasSuffix(".A") }.map { String($0.dropFirst(5).dropLast(2)) }
        let biasKeys = tensors.keys.filter { $0.hasPrefix("lora_bias.") }.map { String($0.dropFirst(10)) }
        XCTAssertEqual(loraKeys.count, 81)
        XCTAssertEqual(biasKeys.count, 13)
        for key in stage0Keys {
            XCTAssertGreaterThan(try MLX.abs(XCTUnwrap(tensors["lora.\(key).B"]?.asType(.float32))).max().item(Float.self), 0, "\(key) must have trained")
        }

        let merged = try MVCV6Vits48MLX.loadWeights(url: XCTUnwrap(full.result.mergedURL)).p
        let viaAdapter = try MVCV6Vits48MLX.loadWeights(url: XCTUnwrap(full.result.adapterURL), baseURL: base).p
        for key in biasKeys { XCTAssertEqual(try maxDiff(XCTUnwrap(merged[key]), XCTUnwrap(viaAdapter[key])), 0, "bias \(key) must match exactly") }
        for key in loraKeys { XCTAssertLessThan(try maxDiff(XCTUnwrap(merged[key]), XCTUnwrap(viaAdapter[key])), 1e-3, key) }
    }

    // MARK: Individual features

    func testAccumulatedLossIsTheMeanOfItsMicroBatches() throws {
        // With a zero learning rate the parameters never move, so both runs evaluate the same four micro-batches.
        let single = try train("single") { $0.learningRate = 0 }.losses
        let accumulated = try train("accumulated") { $0.learningRate = 0; $0.gradAccumSteps = 2; $0.steps = 2 }.losses
        XCTAssertEqual(accumulated[0], (single[0] + single[1]) / 2, accuracy: 1e-4)
        XCTAssertEqual(accumulated[1], (single[2] + single[3]) / 2, accuracy: 1e-4)
    }

    func testEMAChangesOnlyTheSavedWeights() throws {
        let live = try train("live") { _ in }
        let ema = try train("ema") { $0.emaDecay = 0.98 }
        XCTAssertEqual(live.losses, ema.losses, "the EMA must not feed back into training")
        let key = "lora.dec.pre_w.B"
        let liveB = try XCTUnwrap(adapter(live)[key]), emaB = try XCTUnwrap(adapter(ema)[key])
        XCTAssertGreaterThan(maxDiff(liveB, emaB), 0)
        XCTAssertGreaterThan(MLX.abs(emaB.asType(.float32)).max().item(Float.self), 0)
    }

    func testMelLossAddsAPositiveTermAndReachesTheGradients() throws {
        let plain = try train("plain") { _ in }
        let mel = try train("mel") { $0.melLossWeight = 2 }
        XCTAssertGreaterThan(mel.losses[0], plain.losses[0])
        let key = "lora.dec.pre_w.B"
        XCTAssertGreaterThan(try maxDiff(XCTUnwrap(adapter(mel)[key]), XCTUnwrap(adapter(plain)[key])), 0)
    }

    // MARK: Voiced-priority sampler

    private func uniform(_ seed: UInt64) -> () -> Double {
        var rng = SyntheticFixtures.RNG(seed)
        return { min((Double(rng.next()) + 1) / 2, 1 - 1e-9) }
    }

    func testSamplerPrefersVoicedWindowsAndStaysInBounds() {
        // Frames 0..<200 silent, 200..<300 voiced speech.
        let uv = (0 ..< 300).map { Float($0 >= 200 ? 1 : 0) }
        let wav = (0 ..< (300 * 480)).map { i -> Float in i / 480 >= 200 ? 0.2 * sinf(Float(i) * 0.03) : 0 }
        let sampler = VoicedCropSampler(clips: [(uv: uv, wav48: wav)])
        let next = uniform(3)
        func meanVoiced(_ starts: [Int]) -> Double {
            starts.reduce(0.0) { $0 + Double(uv[$1 ..< ($1 + 50)].reduce(0, +)) / 50 } / Double(starts.count)
        }
        let sampled = (0 ..< 500).map { _ in sampler.sample(cropFrames: 50, priority: 0.8, nextUniform: next).start }
        let random = (0 ..< 500).map { _ in Int(next() * 251) }
        XCTAssertTrue(sampled.allSatisfy { (0 ... 250).contains($0) })
        XCTAssertGreaterThan(meanVoiced(sampled), meanVoiced(random) + 0.25)
    }

    func testSamplerFallsBackToUniformOnSilenceAndHandlesShortClips() {
        let silent = VoicedCropSampler(clips: [(uv: [Float](repeating: 0, count: 100), wav48: [Float](repeating: 0, count: 48000))])
        let next = uniform(9)
        let starts = (0 ..< 400).map { _ in silent.sample(cropFrames: 60, priority: 0.8, nextUniform: next).start }
        XCTAssertTrue(starts.allSatisfy { (0 ... 40).contains($0) })
        XCTAssertEqual(Double(starts.reduce(0, +)) / 400, 20, accuracy: 3, "ties keep the first uniform candidate")
        XCTAssertEqual(silent.sample(cropFrames: 100, priority: 1, nextUniform: next).start, 0)
        XCTAssertEqual(silent.sample(cropFrames: 500, priority: 1, nextUniform: next).start, 0)
    }
}
