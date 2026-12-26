import Foundation
import MLX
import MVCInference
import XCTest

/// Multi-base provenance: header-only reader, dual provenance written by the trainer, strict SHA-256 verification on load,
/// folded speaker-bias LoRA, and per-voice base resolution / fault isolation in `MVCEngine.loadModels`.
final class MultiBaseProvenanceTests: XCTestCase {
    private var urls: SyntheticFixtures.URLs!
    private var dir: URL { urls.dir }

    override func setUpWithError() throws { urls = try SyntheticFixtures.make() }
    override func tearDownWithError() throws { if let urls { try? FileManager.default.removeItem(at: urls.dir) } }

    // MARK: Helpers

    private func writeWav(_ samples: [Float], to url: URL) throws {
        let byteCount = samples.count * 2
        var data = Data(capacity: 44 + byteCount)
        func le(_ v: some FixedWidthInteger) { var x = v.littleEndian; withUnsafeBytes(of: &x) { data.append(contentsOf: $0) } }
        data.append(contentsOf: "RIFF".utf8); le(UInt32(36 + byteCount))
        data.append(contentsOf: "WAVE".utf8); data.append(contentsOf: "fmt ".utf8)
        le(UInt32(16)); le(UInt16(1)); le(UInt16(1)); le(UInt32(48000))
        le(UInt32(48000 * 2)); le(UInt16(2)); le(UInt16(16))
        data.append(contentsOf: "data".utf8); le(UInt32(byteCount))
        for s in samples { le(Int16((max(-1, min(1, s)) * 32767).rounded())) }
        try data.write(to: url)
    }

    /// Trains a tiny adapter on the synthetic base.
    private func train(biases: Bool, base: URL? = nil, steps: Int = 3) throws -> MVCLoRATrainingResult {
        let wav = dir.appendingPathComponent("clip.wav")
        let pcm16 = SyntheticFixtures.speechLike(seconds: 0.8)
        let pcm48 = (0 ..< (pcm16.count * 3)).map { pcm16[$0 / 3] }
        try writeWav(pcm48, to: wav)
        var cfg = MVCLoRATrainingConfig()
        cfg.rank = 4
        cfg.alpha = 8
        cfg.steps = steps
        cfg.learningRate = 5e-3
        cfg.cropFrames = 32
        cfg.trainSpeakerBiases = biases
        return try MVCLoRATrainer().train(
            audioFiles: [wav], baseModelURL: base ?? urls.v6, contentURL: urls.content, rmvpeURL: urls.rmvpe,
            outputDirectory: dir.appendingPathComponent(biases ? "out_bias" : "out"), voiceName: "spk", config: cfg,
        )
    }

    /// Hand-built adapter (rank 2) on the synthetic base with the given provenance.
    private func makeAdapter(
        name: String, baseSHA: [UInt8]? = nil, baseName: String? = nil, metadataSHA: String? = nil, biasDelta: Float? = nil,
    ) throws -> URL {
        var t: [String: MLXArray] = [
            "meta.lora_rank": MLXArray(Int32(2)), "meta.lora_alpha": MLXArray(Float(4)),
            "lora.front.emb_w.A": MLXArray.ones([768, 2], dtype: .float16) * Float(0.01),
            "lora.front.emb_w.B": MLXArray.ones([2, 192], dtype: .float16) * Float(0.01),
        ]
        if let baseSHA { t[SafetensorsHeader.sha256TensorKey] = SafetensorsHeader.sha256Tensor(baseSHA) }
        if let baseName { t[SafetensorsHeader.baseModelTensorKey] = SafetensorsHeader.utf8Tensor(baseName) }
        if let biasDelta { t["lora_bias.dec.pre_b"] = MLXArray.ones([512], dtype: .float16) * biasDelta }
        var md = ["format": "mvc_v6_lora"]
        if let metadataSHA { md["base_sha256"] = metadataSHA }
        let url = dir.appendingPathComponent(name)
        try MLX.save(arrays: t, metadata: md, url: url)
        return url
    }

    private func otherBase(named: String) throws -> URL {
        var arrays = SyntheticFixtures.v6()
        arrays["front.emb_b"] = MLXArray.ones([192], dtype: .float32) * Float(0.123) // differs from urls.v6
        let url = dir.appendingPathComponent(named)
        try MLX.save(arrays: arrays, url: url)
        return url
    }

    // MARK: SafetensorsHeader

    func testHeaderParsesMetadataAndKeysWithoutPayload() throws {
        let u = dir.appendingPathComponent("meta.safetensors")
        try MLX.save(arrays: ["a": MLXArray.zeros([4, 4]), "meta.lora_rank": MLXArray(Int32(8))], metadata: ["k": "v", "base_model": "x.safetensors"], url: u)
        let info = try SafetensorsHeader.inspect(url: u)
        XCTAssertEqual(info.metadata["k"], "v")
        XCTAssertEqual(info.metadata["base_model"], "x.safetensors")
        XCTAssertEqual(info.tensorKeys, ["a", "meta.lora_rank"])
        XCTAssertTrue(info.isLoRAAdapter)
        XCTAssertEqual(info.tensors["a"]?.shape, [4, 4])
        let plain = try SafetensorsHeader.inspect(url: urls.v6)
        XCTAssertFalse(plain.isLoRAAdapter)
        XCTAssertTrue(plain.tensorKeys.contains("dec.src_lin"))
    }

    func testHeaderRejectsMalformedAndOversized() throws {
        let trunc = dir.appendingPathComponent("trunc.safetensors")
        try Data([1, 2, 3]).write(to: trunc)
        XCTAssertThrowsError(try SafetensorsHeader.inspect(url: trunc))

        var huge = Data()
        var n = UInt64(SafetensorsHeader.maxHeaderBytes + 1).littleEndian
        withUnsafeBytes(of: &n) { huge.append(contentsOf: $0) }
        huge.append(Data(count: 16))
        let big = dir.appendingPathComponent("big.safetensors")
        try huge.write(to: big)
        XCTAssertThrowsError(try SafetensorsHeader.inspect(url: big)) {
            XCTAssertEqual($0 as? SafetensorsHeaderError, .oversizedHeader(SafetensorsHeader.maxHeaderBytes + 1))
        }

        var bad = Data()
        var len = UInt64(5).littleEndian
        withUnsafeBytes(of: &len) { bad.append(contentsOf: $0) }
        bad.append(contentsOf: "[1,2]".utf8)
        let badURL = dir.appendingPathComponent("bad.safetensors")
        try bad.write(to: badURL)
        XCTAssertThrowsError(try SafetensorsHeader.inspect(url: badURL))
    }

    func testSHA256MatchesCryptoKitAndCacheInvalidates() throws {
        let u = dir.appendingPathComponent("blob.bin")
        try Data("hello".utf8).write(to: u)
        let hex = try SafetensorsHeader.sha256Hex(url: u)
        XCTAssertEqual(hex, "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824")
        XCTAssertEqual(try SafetensorsHeader.sha256Hex(url: u), hex) // cache hit
        XCTAssertEqual(try SafetensorsHeader.hexString(SafetensorsHeader.sha256Digest(url: u)), hex)
        // Same size, different content, forced distinct mtime -> cache must not return the stale digest.
        try Data("HELLO".utf8).write(to: u)
        try FileManager.default.setAttributes([.modificationDate: Date().addingTimeInterval(100)], ofItemAtPath: u.path)
        XCTAssertNotEqual(try SafetensorsHeader.sha256Hex(url: u), hex)
    }

    func testSHA256TensorRoundTripAndHex() throws {
        let digest = try SafetensorsHeader.sha256Digest(url: urls.v6)
        let t = SafetensorsHeader.sha256Tensor(digest)
        XCTAssertEqual(t.dtype, .uint8)
        XCTAssertEqual(SafetensorsHeader.decodeSHA256Tensor(t), digest)
        XCTAssertEqual(SafetensorsHeader.bytes(fromHex: SafetensorsHeader.hexString(digest)), digest)
        XCTAssertNil(SafetensorsHeader.decodeSHA256Tensor(MLXArray.zeros([31], dtype: .uint8)))
        XCTAssertEqual(SafetensorsHeader.decodeUTF8Tensor(SafetensorsHeader.utf8Tensor("mvc_v6_base_48k.safetensors")), "mvc_v6_base_48k.safetensors")
    }

    // MARK: Trainer dual provenance + strict verification

    func testTrainerWritesDualProvenanceAndLoadVerifiesIt() throws {
        let res = try train(biases: false)
        let adapter = try XCTUnwrap(res.adapterURL)
        let merged = try XCTUnwrap(res.mergedURL)
        let baseSHA = try SafetensorsHeader.sha256Hex(url: urls.v6)

        let info = try SafetensorsHeader.inspect(url: adapter)
        XCTAssertEqual(info.metadata["base_model"], "v6.safetensors")
        XCTAssertEqual(info.metadata["base_sha256"], baseSHA)
        XCTAssertTrue(info.tensorKeys.contains("meta.base_sha256_u8"))
        XCTAssertTrue(info.tensorKeys.contains("meta.base_model_utf8"))
        // Array-only round trip (MLX.loadArrays discards metadata) still exposes provenance.
        let arrays = try MLX.loadArrays(url: adapter)
        XCTAssertEqual(try SafetensorsHeader.hexString(XCTUnwrap(SafetensorsHeader.decodeSHA256Tensor(XCTUnwrap(arrays["meta.base_sha256_u8"])))), baseSHA)
        XCTAssertEqual(try SafetensorsHeader.decodeUTF8Tensor(XCTUnwrap(arrays["meta.base_model_utf8"])), "v6.safetensors")
        XCTAssertEqual(try SafetensorsHeader.provenance(of: adapter).baseSHA256s, [baseSHA])
        XCTAssertEqual(try SafetensorsHeader.inspect(url: merged).metadata["base_sha256"], baseSHA)

        // Matching base loads.
        XCTAssertNoThrow(try MVCV6Vits48MLX.loadWeights(url: adapter, baseURL: urls.v6))
        // Wrong base (same shapes, different bytes, even when renamed to the original filename) throws explicitly.
        let wrong = try otherBase(named: "v6_renamed.safetensors")
        XCTAssertThrowsError(try MVCV6Vits48MLX.loadWeights(url: adapter, baseURL: wrong)) { err in
            guard case let .provenanceMismatch(_, expectedBase, expected, _, actual)? = err as? MVCAdapterBaseError else {
                return XCTFail("expected provenanceMismatch, got \(err)")
            }
            XCTAssertEqual(expectedBase, "v6.safetensors")
            XCTAssertEqual(expected, baseSHA)
            XCTAssertNotEqual(expected, actual)
            XCTAssertTrue(err.localizedDescription.contains("refusing to merge"))
        }
        // Missing base file / nil base.
        XCTAssertThrowsError(try MVCV6Vits48MLX.loadWeights(url: adapter, baseURL: dir.appendingPathComponent("nope.safetensors")))
        XCTAssertThrowsError(try MVCV6Vits48MLX.loadWeights(url: adapter, baseURL: nil))
        // Caller-supplied expected SHA is enforced too.
        XCTAssertThrowsError(try MVCV6Vits48MLX.loadWeights(url: adapter, baseURL: urls.v6, expectedBaseSHA256: String(repeating: "0", count: 64)))
        XCTAssertNoThrow(try MVCV6Vits48MLX.loadWeights(url: adapter, baseURL: urls.v6, expectedBaseSHA256: baseSHA.uppercased()))
    }

    func testTensorOnlyProvenanceIsEnforcedAndLegacyAdapterLoads() throws {
        let sha = try SafetensorsHeader.sha256Digest(url: urls.v6)
        let good = try makeAdapter(name: "tensor_only.safetensors", baseSHA: sha)
        XCTAssertNoThrow(try MVCV6Vits48MLX.loadWeights(url: good, baseURL: urls.v6))
        let wrong = try otherBase(named: "other.safetensors")
        XCTAssertThrowsError(try MVCV6Vits48MLX.loadWeights(url: good, baseURL: wrong))

        // Header-metadata-only provenance is enforced as well.
        let mdOnly = try makeAdapter(name: "md_only.safetensors", metadataSHA: String(repeating: "ab", count: 32))
        XCTAssertThrowsError(try MVCV6Vits48MLX.loadWeights(url: mdOnly, baseURL: urls.v6))

        // Legacy adapter (no provenance at all) keeps loading exactly as before.
        let legacy = try makeAdapter(name: "legacy.safetensors")
        XCTAssertNoThrow(try MVCV6Vits48MLX.loadWeights(url: legacy, baseURL: urls.v6))
        XCTAssertThrowsError(try MVCV6Vits48MLX.loadWeights(url: legacy, baseURL: nil))
        // Adapter-only primary voice via init(baseURL:).
        XCTAssertNoThrow(try MVCV6Vits48MLX(safetensorsURL: legacy, voiceName: "a", baseURL: urls.v6))
    }

    // MARK: Folded speaker-bias LoRA

    func testSpeakerBiasDeltaIsAppliedAndLegacyAdapterUnchanged() throws {
        let plain = try makeAdapter(name: "plain.safetensors")
        let withBias = try makeAdapter(name: "bias.safetensors", biasDelta: 0.25)
        let base = try MLX.loadArrays(url: urls.v6)
        let a = try MVCV6Vits48MLX.loadWeights(url: plain, baseURL: urls.v6)
        let b = try MVCV6Vits48MLX.loadWeights(url: withBias, baseURL: urls.v6)
        let baseBias = try XCTUnwrap(base["dec.pre_b"]?.asType(.float32))
        XCTAssertEqual(try MLX.abs(XCTUnwrap(a.p["dec.pre_b"]?.asType(.float32)) - baseBias).max().item(Float.self), 0, accuracy: 1e-7)
        XCTAssertEqual(try (XCTUnwrap(b.p["dec.pre_b"]?.asType(.float32)) - baseBias).mean().item(Float.self), 0.25, accuracy: 1e-3)
        XCTAssertEqual(b.p["dec.pre_b"]?.dtype, base["dec.pre_b"]?.dtype)
    }

    func testSelectSpeakerBiasKeysMatchesTheThirteenFoldedBiases() {
        let keys = MVCLoRATrainer.selectSpeakerBiasKeys(from: SyntheticFixtures.v6())
        XCTAssertEqual(keys.count, 13)
        XCTAssertEqual(keys.filter { $0.hasPrefix("flow.f") }.count, 12)
        XCTAssertTrue(keys.contains("dec.pre_b"))
    }

    func testTrainSpeakerBiasesMergedMatchesAdapterAndDefaultIsOff() throws {
        XCTAssertFalse(MVCLoRATrainingConfig().trainSpeakerBiases)
        let off = try train(biases: false)
        let on = try train(biases: true)
        XCTAssertEqual(on.trainableParamCount - off.trainableParamCount, 12 * 384 + 512, "flow.in_b are 384-d, dec.pre_b 512-d")

        let offKeys = try SafetensorsHeader.inspect(url: XCTUnwrap(off.adapterURL)).tensorKeys
        XCTAssertTrue(offKeys.filter { $0.hasPrefix("lora_bias.") }.isEmpty, "default must not emit lora_bias.*")
        let adapter = try XCTUnwrap(on.adapterURL)
        let onKeys = try SafetensorsHeader.inspect(url: adapter).tensorKeys
        XCTAssertEqual(onKeys.filter { $0.hasPrefix("lora_bias.") }.count, 13)
        let deltas = try MLX.loadArrays(url: adapter).filter { $0.key.hasPrefix("lora_bias.") }
        XCTAssertTrue(deltas.values.contains { MLX.abs($0.asType(.float32)).max().item(Float.self) > 0 }, "bias deltas must have trained")

        // merged (folded) vs adapter + base: identical weights, hence identical audio.
        let merged = try MVCV6Vits48MLX.loadWeights(url: XCTUnwrap(on.mergedURL))
        let viaAdapter = try MVCV6Vits48MLX.loadWeights(url: adapter, baseURL: urls.v6)
        // The merged file folds the SAME f16-rounded delta the adapter stores, and both add it in fp32 before casting to the
        // base dtype, so the 13 folded speaker biases are BIT-EXACT. The low-rank weights differ only by the adapter's f16
        // storage of A/B (pre-existing: the merged file uses the fp32 trained A/B, the adapter the f16-rounded copy), hence
        // the looser tolerance for everything else.
        let biasKeys = MVCLoRATrainer.selectSpeakerBiasKeys(from: merged.p)
        XCTAssertEqual(biasKeys.count, 13)
        for k in biasKeys {
            let d = try MLX.abs(XCTUnwrap(merged.p[k]?.asType(.float32)) - XCTUnwrap(viaAdapter.p[k]?.asType(.float32))).max().item(Float.self)
            XCTAssertEqual(d, 0, "folded bias \(k) must match exactly")
        }
        var worstOther: Float = 0
        for k in merged.sortedKeys where !biasKeys.contains(k) {
            let d = try MLX.abs(XCTUnwrap(merged.p[k]?.asType(.float32)) - XCTUnwrap(viaAdapter.p[k]?.asType(.float32))).max().item(Float.self)
            worstOther = max(worstOther, d)
        }
        XCTAssertLessThan(worstOther, 1e-3, "FP16 A/B storage tolerance of the low-rank weights")

        let vm = try MVCV6Vits48MLX(safetensorsURL: XCTUnwrap(on.mergedURL), voiceName: "merged")
        try vm.preloadVoice(name: "adapter", url: adapter, baseURL: urls.v6)
        let ph = (0 ..< (40 * 768)).map { Float(sin(Double($0) * 0.013)) * 0.3 }
        let f0 = [Float](repeating: 220, count: 40), uv = [Float](repeating: 1, count: 40)
        let y1 = vm.forward(ph: ph, f0: f0, uv: uv).asType(.float32).asArray(Float.self)
        try vm.switchVoice(name: "adapter")
        let y2 = vm.forward(ph: ph, f0: f0, uv: uv).asType(.float32).asArray(Float.self)
        let mae = zip(y1, y2).reduce(Float(0)) { $0 + abs($1.0 - $1.1) } / Float(max(1, y1.count))
        XCTAssertLessThan(mae, 1e-4)
        // The bias deltas actually change the voice relative to bias-off training from the same seed.
        let plainMerged = try MVCV6Vits48MLX.loadWeights(url: XCTUnwrap(off.mergedURL))
        XCTAssertGreaterThan(try MLX.abs(XCTUnwrap(merged.p["dec.pre_b"]?.asType(.float32)) - XCTUnwrap(plainMerged.p["dec.pre_b"]?.asType(.float32))).max().item(Float.self), 0)
    }

    // MARK: Engine per-voice bases + fault isolation

    func testEnginePerVoiceBasesAndFaultIsolatedSkippedVoices() throws {
        let sha = try SafetensorsHeader.sha256Digest(url: urls.v6)
        let ok = try makeAdapter(name: "ok.safetensors", baseSHA: sha)
        let legacy = try makeAdapter(name: "legacy_adapter.safetensors")
        let wrongBase = try otherBase(named: "jp_like.safetensors")
        let missing = dir.appendingPathComponent("mvc_v6_base_48k.safetensors") // not installed

        let e = MVCEngine()
        let report = try e.loadModels(
            contentURL: urls.content, rmvpeURL: urls.rmvpe,
            voiceURLs: ["base": urls.v6, "ok": ok, "legacy_a": legacy, "bad": ok],
            defaultVoice: "base",
            voiceBaseURLs: ["ok": urls.v6, "legacy_a": missing, "bad": wrongBase],
            warmup: false,
        )
        XCTAssertEqual(report.activeVoice, "base")
        XCTAssertEqual(Set(report.loadedVoices), ["base", "ok"])
        XCTAssertEqual(Set(report.skippedVoices.keys), ["legacy_a", "bad"])
        XCTAssertTrue(try XCTUnwrap(report.skippedVoices["bad"]?.contains("refusing to merge")))
        XCTAssertTrue(try XCTUnwrap(report.skippedVoices["legacy_a"]?.contains("mvc_v6_base_48k.safetensors")))
        XCTAssertEqual(e.skippedVoices, report.skippedVoices)
        XCTAssertEqual(e.snapshot().voices, ["base", "ok"])
        XCTAssertNoThrow(try e.switchVoice(name: "ok"))
        XCTAssertThrowsError(try e.switchVoice(name: "bad"))
    }

    func testEnginePrimaryAdapterOnlyVoiceResolvesBaseViaVoiceBaseURLs() throws {
        let adapter = try makeAdapter(name: "only.safetensors", baseSHA: SafetensorsHeader.sha256Digest(url: urls.v6))
        let e = MVCEngine()
        let report = try e.loadModels(
            contentURL: urls.content, rmvpeURL: urls.rmvpe, voiceURLs: ["only": adapter], defaultVoice: "only",
            voiceBaseURLs: ["only": urls.v6], warmup: false,
        )
        XCTAssertEqual(report.activeVoice, "only")
        XCTAssertTrue(report.skippedVoices.isEmpty)
        XCTAssertEqual(e.snapshot().activeVoice, "only")
    }

    func testEngineFallsBackToLoadableVoiceWhenPreferredPrimaryIsSkippedAndThrowsWhenNoneLoad() throws {
        let adapter = try makeAdapter(name: "a.safetensors")
        let e = MVCEngine()
        let report = try e.loadModels(
            contentURL: urls.content, rmvpeURL: urls.rmvpe, voiceURLs: ["a": adapter, "base": urls.v6], defaultVoice: "a",
            voiceBaseURLs: ["a": dir.appendingPathComponent("absent.safetensors")], warmup: false,
        )
        XCTAssertEqual(report.activeVoice, "base")
        XCTAssertNotNil(report.skippedVoices["a"])

        let e2 = MVCEngine()
        XCTAssertThrowsError(try e2.loadModels(contentURL: urls.content, rmvpeURL: urls.rmvpe, voiceURLs: ["a": adapter], warmup: false))
    }

    func testLegacyBaseVoiceURLStillBindsAdaptersWithoutPerVoiceBase() throws {
        let adapter = try makeAdapter(name: "lg.safetensors")
        let e = MVCEngine()
        let report = try e.loadModels(
            contentURL: urls.content, rmvpeURL: urls.rmvpe, voiceURLs: ["base": urls.v6, "lg": adapter],
            defaultVoice: "base", baseVoiceURL: urls.v6, warmup: false,
        )
        XCTAssertEqual(Set(report.loadedVoices), ["base", "lg"])
    }

    // MARK: Review fixes

    /// Hand-written safetensors file from a raw JSON header + payload (for malformed-header tests).
    private func rawSafetensors(_ name: String, header: String, payload: Data = Data(count: 64)) throws -> URL {
        var d = Data()
        var n = UInt64(header.utf8.count).littleEndian
        withUnsafeBytes(of: &n) { d.append(contentsOf: $0) }
        d.append(contentsOf: header.utf8)
        d.append(payload)
        let u = dir.appendingPathComponent(name)
        try d.write(to: u)
        return u
    }

    // C1: no implicit primary-as-base fallback
    func testNoImplicitPrimaryAsBaseFallback() throws {
        let adapter = try makeAdapter(name: "nobind.safetensors") // legacy adapter, no provenance
        let e = MVCEngine()
        let report = try e.loadModels(
            contentURL: urls.content, rmvpeURL: urls.rmvpe, voiceURLs: ["base": urls.v6, "nobind": adapter],
            defaultVoice: "base", warmup: false, // NO baseVoiceURL, NO voiceBaseURLs
        )
        XCTAssertEqual(report.loadedVoices, ["base"])
        XCTAssertNotNil(report.skippedVoices["nobind"], "adapter without an explicit binding must be skipped, not merged on the primary voice")
        XCTAssertEqual(report.skippedKinds["nobind"], .missingBase)
        // preloadVoice has no implicit fallback either (engine loaded without a shared base).
        XCTAssertThrowsError(try e.preloadVoice(name: "nobind", url: adapter)) {
            guard case .baseRequired? = $0 as? MVCAdapterBaseError else { return XCTFail("expected baseRequired, got \($0)") }
        }
        // A successful explicit preload clears the stale skip record.
        try e.preloadVoice(name: "nobind", url: adapter, baseURL: urls.v6)
        XCTAssertNil(e.skippedVoices["nobind"])
        XCTAssertNil(e.skippedVoiceKinds["nobind"])
    }

    func testAllVoicesFailingReportsEveryReason() throws {
        let a = try makeAdapter(name: "a.safetensors")
        let b = try makeAdapter(name: "b.safetensors", baseSHA: [UInt8](repeating: 9, count: 32))
        let e = MVCEngine()
        XCTAssertThrowsError(try e.loadModels(
            contentURL: urls.content, rmvpeURL: urls.rmvpe, voiceURLs: ["a": a, "b": b],
            voiceBaseURLs: ["a": dir.appendingPathComponent("nope.safetensors"), "b": urls.v6], warmup: false,
        )) { err in
            guard let e = err as? MVCNoLoadableVoiceError else { return XCTFail("got \(err)") }
            XCTAssertEqual(Set(e.skippedVoices.keys), ["a", "b"])
            XCTAssertEqual(e.skippedKinds["a"], .missingBase)
            XCTAssertEqual(e.skippedKinds["b"], .baseMismatch)
        }
    }

    // C2: reserved output names
    func testReservedOutputNamesNeverCollideWithCatalogBases() throws {
        let out = dir.appendingPathComponent("weights")
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        let base = out.appendingPathComponent("mvc_v6_base_48k.safetensors")
        try FileManager.default.copyItem(at: urls.v6, to: base)
        for label in ["base", "BASE", "base_jp", "Base JP", "content_student_v3", "rmvpe_student", "spk"] {
            let stem = MVCLoRATrainer.resolveOutputStem(voiceName: label, rank: 16, outputDirectory: out, baseModelURL: base)
            let f = MVCLoRATrainer.outputFilenames(stem: stem, rank: 16)
            for name in [f.adapter, f.merged] {
                XCTAssertFalse(MVCBaseCatalog.reservedFilenames.contains(name.lowercased()), "\(label) -> \(name)")
                XCTAssertNotEqual(name.lowercased(), base.lastPathComponent.lowercased())
            }
        }
        XCTAssertEqual(MVCLoRATrainer.resolveOutputStem(voiceName: "base", rank: 16, outputDirectory: out, baseModelURL: base), "base_voice")
        XCTAssertEqual(MVCLoRATrainer.resolveOutputStem(voiceName: "base_jp", rank: 16, outputDirectory: out, baseModelURL: base), "base_jp_voice")
        XCTAssertEqual(MVCLoRATrainer.resolveOutputStem(voiceName: "spk", rank: 16, outputDirectory: out, baseModelURL: base), "spk")
        // The training base under a NON-catalog name (and via a symlink) is protected as well.
        let weird = out.appendingPathComponent("mvc_v6_weird_48k.safetensors")
        try FileManager.default.copyItem(at: urls.v6, to: weird)
        let link = dir.appendingPathComponent("linkdir/base_link.safetensors")
        try FileManager.default.createDirectory(at: link.deletingLastPathComponent(), withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: weird)
        XCTAssertEqual(MVCLoRATrainer.resolveOutputStem(voiceName: "weird", rank: 16, outputDirectory: out, baseModelURL: link), "weird_voice")
    }

    func testTrainingWithLabelBaseNeverOverwritesTheBaseModel() throws {
        let out = dir.appendingPathComponent("out_base_label")
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        let base = out.appendingPathComponent("mvc_v6_base_48k.safetensors")
        try FileManager.default.copyItem(at: urls.v6, to: base)
        let before = try SafetensorsHeader.sha256Hex(url: base)
        let wav = dir.appendingPathComponent("clip.wav")
        let pcm16 = SyntheticFixtures.speechLike(seconds: 0.8)
        try writeWav((0 ..< (pcm16.count * 3)).map { pcm16[$0 / 3] }, to: wav)
        var cfg = MVCLoRATrainingConfig()
        cfg.rank = 4; cfg.alpha = 8; cfg.steps = 2; cfg.learningRate = 5e-3; cfg.cropFrames = 32
        let res = try MVCLoRATrainer().train(
            audioFiles: [wav], baseModelURL: base, contentURL: urls.content, rmvpeURL: urls.rmvpe,
            outputDirectory: out, voiceName: "base", config: cfg,
        )
        XCTAssertEqual(try SafetensorsHeader.sha256Hex(url: base), before, "the base model must be untouched")
        XCTAssertEqual(res.mergedURL?.lastPathComponent, "mvc_v6_base_voice_48k.safetensors")
        XCTAssertEqual(res.adapterURL?.lastPathComponent, "mvc_v6_base_voice_lora_r4.safetensors")
    }

    // C3: malformed declared provenance is never downgraded to legacy
    func testMalformedProvenanceIsRejectedNotDowngradedToLegacy() throws {
        func adapter(_ name: String, _ extra: [String: MLXArray], md: [String: String] = ["format": "mvc_v6_lora"]) throws -> URL {
            var t: [String: MLXArray] = [
                "meta.lora_rank": MLXArray(Int32(2)), "meta.lora_alpha": MLXArray(Float(4)),
                "lora.front.emb_w.A": MLXArray.ones([768, 2], dtype: .float16) * Float(0.01),
                "lora.front.emb_w.B": MLXArray.ones([2, 192], dtype: .float16) * Float(0.01),
            ]
            for (k, v) in extra { t[k] = v }
            let u = dir.appendingPathComponent(name)
            try MLX.save(arrays: t, metadata: md, url: u)
            return u
        }
        func expectMalformed(_ u: URL, _ why: String, file: StaticString = #filePath, line: UInt = #line) {
            XCTAssertThrowsError(try MVCV6Vits48MLX.loadWeights(url: u, baseURL: urls.v6), why, file: file, line: line) {
                guard case .malformedProvenance? = $0 as? MVCAdapterBaseError else {
                    return XCTFail("\(why): expected malformedProvenance, got \($0)", file: file, line: line)
                }
            }
        }
        try expectMalformed(adapter("sha31.safetensors", [SafetensorsHeader.sha256TensorKey: MLXArray([UInt8](repeating: 1, count: 31), [31])]), "31-byte SHA tensor")
        try expectMalformed(adapter("sha33.safetensors", [SafetensorsHeader.sha256TensorKey: MLXArray([UInt8](repeating: 1, count: 33), [33])]), "33-byte SHA tensor")
        try expectMalformed(adapter("shaf32.safetensors", [SafetensorsHeader.sha256TensorKey: MLXArray.zeros([32], dtype: .float32)]), "wrong dtype")
        try expectMalformed(adapter("mdhex.safetensors", [:], md: ["base_sha256": "xyz"]), "non-hex metadata")
        try expectMalformed(adapter("mdshort.safetensors", [:], md: ["base_sha256": String(repeating: "a", count: 63)]), "63 hex chars")
        let sha = try SafetensorsHeader.sha256Digest(url: urls.v6)
        try expectMalformed(adapter("disagree.safetensors", [SafetensorsHeader.sha256TensorKey: SafetensorsHeader.sha256Tensor(sha)],
                                    md: ["base_sha256": String(repeating: "a", count: 64)]), "metadata/tensor disagree")
        try expectMalformed(adapter("badname.safetensors", [:], md: ["base_model": "../etc/passwd"]), "path-like base name")
        try expectMalformed(adapter("badutf.safetensors", [SafetensorsHeader.baseModelTensorKey: MLXArray([UInt8]([0xFF, 0xFE, 0xFD]), [3])]), "invalid UTF-8 base name")
        // Valid forms still load.
        XCTAssertNoThrow(try MVCV6Vits48MLX.loadWeights(
            url: adapter("ok_both.safetensors", [SafetensorsHeader.sha256TensorKey: SafetensorsHeader.sha256Tensor(sha)],
                         md: ["base_sha256": SafetensorsHeader.hexString(sha).uppercased() == "" ? "" : SafetensorsHeader.hexString(sha)]),
            baseURL: urls.v6,
        ))
        // Caller-supplied malformed expected digest is rejected too.
        let good = try makeAdapter(name: "good.safetensors", baseSHA: sha)
        XCTAssertThrowsError(try MVCV6Vits48MLX.loadWeights(url: good, baseURL: urls.v6, expectedBaseSHA256: "nothex"))
    }

    // C4: file identity
    func testSHACacheResolvesSymlinksConsistentlyAndFileIdentityDetectsChange() throws {
        let real = dir.appendingPathComponent("real.bin")
        try Data("hello".utf8).write(to: real)
        let link = dir.appendingPathComponent("link.bin")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: real)
        let viaLink = try SafetensorsHeader.sha256Hex(url: link)
        XCTAssertEqual(viaLink, try SafetensorsHeader.sha256Hex(url: real))
        let id1 = try FileIdentity.of(link)
        XCTAssertEqual(id1, try FileIdentity.of(real), "symlink and target share one identity")
        // Replace the TARGET behind the link (same size): the digest must follow it.
        try Data("HELLO".utf8).write(to: real)
        try FileManager.default.setAttributes([.modificationDate: Date().addingTimeInterval(500)], ofItemAtPath: real.path)
        XCTAssertNotEqual(try FileIdentity.of(link), id1)
        XCTAssertNotEqual(try SafetensorsHeader.sha256Hex(url: link), viaLink)
        XCTAssertFalse(try FileIdentity.of(dir).isRegularFile)
    }

    // M2: filename-only provenance whitelist
    func testFilenameOnlyProvenanceIsRestrictedToKnownCatalogBases() throws {
        let merged = dir.appendingPathComponent("mvc_v6_somebody_48k.safetensors")
        try FileManager.default.copyItem(at: urls.v6, to: merged)
        let named = try makeAdapterWithName("fn.safetensors", name: "mvc_v6_somebody_48k.safetensors")
        XCTAssertThrowsError(try MVCV6Vits48MLX.loadWeights(url: named, baseURL: merged)) {
            guard case .baseNameMismatch? = $0 as? MVCAdapterBaseError else { return XCTFail("got \($0)") }
        }
        // Known catalog filename + exactly that file name -> loads.
        let known = dir.appendingPathComponent(MVCBaseCatalog.legacyFilename)
        try FileManager.default.copyItem(at: urls.v6, to: known)
        let knownAdapter = try makeAdapterWithName("fn_known.safetensors", name: MVCBaseCatalog.legacyFilename)
        XCTAssertNoThrow(try MVCV6Vits48MLX.loadWeights(url: knownAdapter, baseURL: known))
        // ...but not onto a differently named file.
        XCTAssertThrowsError(try MVCV6Vits48MLX.loadWeights(url: knownAdapter, baseURL: merged))
    }

    private func makeAdapterWithName(_ file: String, name: String) throws -> URL {
        let u = dir.appendingPathComponent(file)
        try MLX.save(arrays: [
            "meta.lora_rank": MLXArray(Int32(2)), "meta.lora_alpha": MLXArray(Float(4)),
            "lora.front.emb_w.A": MLXArray.ones([768, 2], dtype: .float16) * Float(0.01),
            "lora.front.emb_w.B": MLXArray.ones([2, 192], dtype: .float16) * Float(0.01),
            SafetensorsHeader.baseModelTensorKey: SafetensorsHeader.utf8Tensor(name),
        ], metadata: ["base_model": name], url: u)
        return u
    }

    // M3: structurally corrupt but parseable weights
    func testCorruptButParseableWeightsThrowCleanly() throws {
        func save(_ name: String, _ mutate: (inout [String: MLXArray]) -> Void) throws -> URL {
            var t = SyntheticFixtures.v6()
            mutate(&t)
            let u = dir.appendingPathComponent(name)
            try MLX.save(arrays: t, url: u)
            return u
        }
        func expectInvalid(_ u: URL, _ why: String, file: StaticString = #filePath, line: UInt = #line) {
            XCTAssertThrowsError(try MVCV6Vits48MLX.loadWeights(url: u), why, file: file, line: line) {
                guard $0 is MVCWeightsError else { return XCTFail("\(why): got \($0)", file: file, line: line) }
            }
        }
        try expectInvalid(save("src1.safetensors") { $0["dec.src_lin"] = MLXArray([Float(1)]) }, "src_lin with 1 scalar")
        try expectInvalid(save("srcnan.safetensors") { $0["dec.src_lin"] = MLXArray([Float.nan, Float(0)]) }, "NaN src_lin")
        try expectInvalid(save("modes3.safetensors") { $0["meta.mrf_modes"] = MLXArray([Int32(2), Int32(1), Int32(0)]) }, "3 mrf modes")
        try expectInvalid(save("modes9.safetensors") { $0["meta.mrf_modes"] = MLXArray([Int32(2), Int32(1), Int32(0), Int32(9)]) }, "mode id 9")
        try expectInvalid(save("nokey.safetensors") { $0.removeValue(forKey: "flow.f2.post_w") }, "missing required key")
        try expectInvalid(save("nomrf.safetensors") { $0.removeValue(forKey: "dec.s1.mrf.d1.c2_w") }, "missing grouped-MRF key")

        // Adapter structure: rank/alpha validity and matrix / bias dimensions.
        func adapter(_ name: String, rank: Float = 2, alpha: Float = 4, a: [Int] = [768, 2], b: [Int] = [2, 192], bias: Int? = nil) throws -> URL {
            var t: [String: MLXArray] = [
                "meta.lora_rank": MLXArray(rank), "meta.lora_alpha": MLXArray(alpha),
                "lora.front.emb_w.A": MLXArray.zeros(a, dtype: .float16), "lora.front.emb_w.B": MLXArray.zeros(b, dtype: .float16),
            ]
            if let bias { t["lora_bias.dec.pre_b"] = MLXArray.zeros([bias], dtype: .float16) }
            let u = dir.appendingPathComponent(name)
            try MLX.save(arrays: t, url: u)
            return u
        }
        func expectAdapterInvalid(_ u: URL, _ why: String, file: StaticString = #filePath, line: UInt = #line) {
            XCTAssertThrowsError(try MVCV6Vits48MLX.loadWeights(url: u, baseURL: urls.v6), why, file: file, line: line) {
                guard $0 is MVCWeightsError else { return XCTFail("\(why): got \($0)", file: file, line: line) }
            }
        }
        try expectAdapterInvalid(adapter("r0.safetensors", rank: 0), "rank 0")
        try expectAdapterInvalid(adapter("rnan.safetensors", rank: Float.nan), "NaN rank")
        try expectAdapterInvalid(adapter("ainf.safetensors", alpha: Float.infinity), "inf alpha")
        try expectAdapterInvalid(adapter("aneg.safetensors", alpha: -1), "negative alpha")
        try expectAdapterInvalid(adapter("adim.safetensors", a: [700, 2]), "A rows != base in-dim")
        try expectAdapterInvalid(adapter("bdim.safetensors", b: [3, 192]), "A cols != B rows")
        try expectAdapterInvalid(adapter("bdim2.safetensors", b: [2, 100]), "B cols != base out-dim")
        try expectAdapterInvalid(adapter("bias.safetensors", bias: 7), "bias length mismatch")
        XCTAssertNoThrow(try MVCV6Vits48MLX.loadWeights(url: adapter("fine.safetensors", bias: 512), baseURL: urls.v6))
        // A LoRA adapter used as a "base" is refused.
        let a1 = try adapter("asbase.safetensors")
        XCTAssertThrowsError(try MVCV6Vits48MLX.loadWeights(url: a1, baseURL: a1))
    }

    // M4: strict numeric JSON in headers
    func testHeaderRejectsBadShapesOffsetsAndSpanMismatch() throws {
        func tensor(_ shape: String, _ offs: String, dtype: String = "U8") -> String {
            "{\"t\":{\"dtype\":\"\(dtype)\",\"shape\":\(shape),\"data_offsets\":\(offs)}}"
        }
        let bad: [(String, String)] = [
            ("bool_shape", tensor("[true]", "[0,1]")),
            ("frac_shape", tensor("[1.5]", "[0,2]")),
            ("neg_shape", tensor("[-1]", "[0,1]")),
            ("str_shape", tensor("[\"4\"]", "[0,4]")),
            ("bool_off", tensor("[1]", "[false,1]")),
            ("frac_off", tensor("[1]", "[0,1.0e0]")),
            ("neg_off", tensor("[1]", "[-1,0]")),
            ("span", tensor("[4]", "[0,5]")),
            ("span_f32", tensor("[4]", "[0,4]", dtype: "F32")),
            ("dtype", tensor("[1]", "[0,1]", dtype: "NOPE")),
            ("overflow", tensor("[9223372036854775807,9223372036854775807]", "[0,1]")),
            ("beyond", tensor("[200]", "[0,200]")),
            ("offs3", tensor("[1]", "[0,1,2]")),
        ]
        for (n, h) in bad {
            let u = try rawSafetensors("\(n).safetensors", header: h)
            XCTAssertThrowsError(try SafetensorsHeader.inspect(url: u), n) {
                XCTAssertTrue($0 is SafetensorsHeaderError, "\(n): \($0)")
            }
        }
        let good = try rawSafetensors("good.safetensors", header: tensor("[4]", "[0,4]"))
        XCTAssertEqual(try SafetensorsHeader.inspect(url: good).tensors["t"]?.shape, [4])
        // Non-string declared provenance metadata is rejected rather than ignored.
        let md = try rawSafetensors("mdnum.safetensors", header: "{\"__metadata__\":{\"base_sha256\":123},\"t\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}")
        XCTAssertThrowsError(try SafetensorsHeader.inspect(url: md))
        // Oversized provenance tensors are bounded before any materialisation.
        let big = try rawSafetensors("bigprov.safetensors", header: "{\"meta.base_model_utf8\":{\"dtype\":\"U8\",\"shape\":[8192],\"data_offsets\":[0,8192]}}", payload: Data(count: 8192))
        let info = try SafetensorsHeader.inspect(url: big)
        XCTAssertThrowsError(try SafetensorsHeader.provenance(of: info, url: big))
    }

    // M8: validated base
    func testIsUsableBaseRejectsCorruptTruncatedAndAdapterFiles() throws {
        XCTAssertTrue(SafetensorsHeader.isUsableBase(url: urls.v6))
        let junk = dir.appendingPathComponent("junk.safetensors")
        try Data(repeating: 3, count: 1024).write(to: junk)
        XCTAssertFalse(SafetensorsHeader.isUsableBase(url: junk))
        XCTAssertFalse(SafetensorsHeader.isUsableBase(url: dir.appendingPathComponent("absent.safetensors")))
        XCTAssertFalse(SafetensorsHeader.isUsableBase(url: dir), "a directory is not a regular file")
        XCTAssertFalse(try SafetensorsHeader.isUsableBase(url: makeAdapter(name: "ad.safetensors")), "adapter is not a base")
        let partial = dir.appendingPathComponent("partial.safetensors")
        let full = try Data(contentsOf: urls.v6)
        try full.prefix(full.count / 2).write(to: partial)
        XCTAssertFalse(SafetensorsHeader.isUsableBase(url: partial), "truncated download")
        try MLX.save(arrays: ["x": MLXArray.zeros([2])], url: dir.appendingPathComponent("nokeys.safetensors"))
        XCTAssertFalse(SafetensorsHeader.isUsableBase(url: dir.appendingPathComponent("nokeys.safetensors")))
    }
}
