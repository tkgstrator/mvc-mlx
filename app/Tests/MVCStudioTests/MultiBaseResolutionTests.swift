import Foundation
import MVCInference
import XCTest
@testable import MVCStudio

/// Multi-base migration at the app layer: 3-tier adapter base resolution, trainer base whitelist, required-only downloads,
/// non-blocking setup for legacy installs, and active-profile target F0 sync before `applyConfig()`.
final class MultiBaseResolutionTests: XCTestCase {
    private var dir: URL!
    private let legacy = BaseModelCatalog.legacyBaseFilename
    private let jp = BaseModelCatalog.japaneseBaseFilename

    override func setUpWithError() throws {
        dir = FileManager.default.temporaryDirectory.appendingPathComponent("mvc-multibase-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws { try? FileManager.default.removeItem(at: dir) }

    // MARK: Fixtures

    /// Minimal raw `.safetensors` writer (the app test bundle links MVCInference, not MLX).
    private struct RawTensor {
        var dtype: String
        var shape: [Int]
        var bytes: Data
        static func f32(_ v: [Float], shape: [Int]? = nil) -> RawTensor {
            RawTensor(dtype: "F32", shape: shape ?? [v.count], bytes: v.withUnsafeBufferPointer { Data(buffer: $0) })
        }
        static func i32(_ v: [Int32]) -> RawTensor { RawTensor(dtype: "I32", shape: [v.count], bytes: v.withUnsafeBufferPointer { Data(buffer: $0) }) }
        static func u8(_ v: [UInt8], shape: [Int]? = nil) -> RawTensor { RawTensor(dtype: "U8", shape: shape ?? [v.count], bytes: Data(v)) }
        static func zeros(_ shape: [Int]) -> RawTensor { f32([Float](repeating: 0, count: shape.reduce(1, *)), shape: shape) }
    }

    private func writeSafetensors(_ url: URL, _ tensors: [String: RawTensor], metadata: [String: String] = [:]) throws {
        var header: [String: Any] = [:]
        if !metadata.isEmpty { header["__metadata__"] = metadata }
        var payload = Data()
        for k in tensors.keys.sorted() {
            let t = tensors[k]!
            header[k] = ["dtype": t.dtype, "shape": t.shape, "data_offsets": [payload.count, payload.count + t.bytes.count]] as [String: Any]
            payload.append(t.bytes)
        }
        let json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        var out = Data()
        var n = UInt64(json.count).littleEndian
        withUnsafeBytes(of: &n) { out.append(contentsOf: $0) }
        out.append(json)
        out.append(payload)
        try out.write(to: url)
    }

    /// A header-valid v6 base (every required key present with tiny payloads), distinct bytes per `seed`.
    @discardableResult
    private func writeBase(_ name: String, seed: Float) throws -> URL {
        let url = dir.appendingPathComponent(name)
        var t: [String: RawTensor] = [:]
        for k in SafetensorsHeader.requiredBaseKeys { t[k] = .zeros([2]) }
        t["dec.src_lin"] = .f32([1, 0])
        t["meta.mrf_modes"] = .i32([2, 1, 0, 0])
        t["front.pad"] = .f32([Float](repeating: seed, count: 64))
        try writeSafetensors(url, t)
        return url
    }

    @discardableResult
    private func writeFrontends() throws -> (URL, URL) {
        let c = dir.appendingPathComponent(BaseModelCatalog.contentFrontendFilename)
        let r = dir.appendingPathComponent(BaseModelCatalog.pitchFrontendFilename)
        try Data(repeating: 1, count: 4096).write(to: c)
        try Data(repeating: 2, count: 4096).write(to: r)
        return (c, r)
    }

    @discardableResult
    private func writeAdapter(_ name: String, baseSHA: [UInt8]? = nil, baseName: String? = nil) throws -> URL {
        var t: [String: RawTensor] = ["meta.lora_rank": .i32([2]), "meta.lora_alpha": .f32([4]),
                                      "lora.x.A": .zeros([2, 2]), "lora.x.B": .zeros([2, 2])]
        if let baseSHA { t["meta.base_sha256_u8"] = .u8(baseSHA) }
        if let baseName { t["meta.base_model_utf8"] = .u8([UInt8](baseName.utf8)) }
        var md = ["format": "mvc_v6_lora"]
        if let baseSHA { md["base_sha256"] = SafetensorsHeader.hexString(baseSHA) }
        if let baseName { md["base_model"] = baseName }
        let url = dir.appendingPathComponent(name)
        try writeSafetensors(url, t, metadata: md)
        return url
    }

    private func resolve(_ url: URL, profileBase: String? = nil) -> AdapterBaseBinding {
        AdapterBaseResolver.resolve(voiceURL: url, profileBaseFilename: profileBase, weightsDirectory: dir)
    }

    // MARK: 3-tier resolution

    func testTier1ArtifactProvenanceBeatsProfileAndBindsBySHAThenFilename() throws {
        let legacyURL = try writeBase(legacy, seed: 1)
        let jpURL = try writeBase(jp, seed: 9)
        let jpSHA = try SafetensorsHeader.sha256Digest(url: jpURL)
        let adapter = try writeAdapter("mvc_v6_new_lora_r16.safetensors", baseSHA: jpSHA, baseName: jp)
        // A (wrong) profile claim must be ignored when the artifact carries its own provenance.
        XCTAssertEqual(resolve(adapter, profileBase: legacy), .base(jpURL))

        // SHA match wins even if the recorded filename is stale (base renamed on disk).
        let renamed = try writeAdapter("renamed_lora.safetensors", baseSHA: try SafetensorsHeader.sha256Digest(url: legacyURL), baseName: "old_name.safetensors")
        XCTAssertEqual(resolve(renamed), .base(legacyURL))

        // Named base present but with different bytes -> returned so the loader throws the explicit mismatch error.
        let drifted = try writeAdapter("drift_lora.safetensors", baseSHA: [UInt8](repeating: 7, count: 32), baseName: jp)
        XCTAssertEqual(resolve(drifted), .base(jpURL))
        XCTAssertThrowsError(try MVCV6Vits48MLX.loadWeights(url: drifted, baseURL: jpURL))
    }

    func testTier1MissingRecordedBaseIsUnresolvedNeverSubstituted() throws {
        try writeBase(legacy, seed: 1) // only legacy installed
        let adapter = try writeAdapter("jp_lora.safetensors", baseSHA: [UInt8](repeating: 3, count: 32), baseName: jp)
        guard case .unresolved(let reason) = resolve(adapter) else { return XCTFail("must not bind to the legacy base") }
        XCTAssertTrue(reason.contains(jp))
    }

    func testTier2TrustedProfileBaseAndUntrustedNameRejected() throws {
        let jpURL = try writeBase(jp, seed: 9)
        try writeBase(legacy, seed: 1)
        let adapter = try writeAdapter("unmarked_lora.safetensors")
        XCTAssertEqual(resolve(adapter, profileBase: jp), .base(jpURL))
        guard case .unresolved = resolve(adapter, profileBase: "../evil.safetensors") else { return XCTFail("unknown/untrusted base name must be rejected") }
        guard case .unresolved = resolve(adapter, profileBase: "some_merged_lora_48k.safetensors") else { return XCTFail("merged voice is not a base") }
    }

    func testTier3ProfileLessLegacyAdapterBindsStrictlyToLegacyBaseNeverJP() throws {
        let legacyURL = try writeBase(legacy, seed: 1)
        try writeBase(jp, seed: 9)
        let adapter = try writeAdapter("mvc_v6_old_lora_r8.safetensors")
        XCTAssertEqual(resolve(adapter), .base(legacyURL))

        // Without the legacy base the adapter is unresolved even though a JP base is installed.
        try FileManager.default.removeItem(at: legacyURL)
        guard case .unresolved(let reason) = resolve(adapter) else { return XCTFail("must not fall back to JP base") }
        XCTAssertTrue(reason.contains(legacy))
    }

    func testFullVoicesNeedNoBase() throws {
        let full = try writeBase("mvc_v6_voice_48k.safetensors", seed: 5)
        XCTAssertEqual(resolve(full), .selfContained)
    }

    func testLoadPlanBindsProfileBackedAndDiscoveredAdaptersIndependently() throws {
        let legacyURL = try writeBase(legacy, seed: 1)
        let jpURL = try writeBase(jp, seed: 9)
        try writeFrontends()
        try writeAdapter("mvc_v6_scan_only_lora_r16.safetensors")                         // profile-less legacy
        try writeAdapter("mvc_v6_new_lora_r16.safetensors", baseSHA: try SafetensorsHeader.sha256Digest(url: jpURL), baseName: jp)
        let profileAdapter = try writeAdapter("elsewhere.safetensors")
        let profile = VoiceModelProfile(serverKey: "elsewhere_voice", label: "E", checkpointPath: profileAdapter.path, baseModelFilename: jp)

        let plan = VoiceLoadPlan.build(directory: dir, profiles: [profile])
        XCTAssertEqual(plan.voiceBaseURLs["scan_only_lora_r16"], legacyURL)
        XCTAssertEqual(plan.voiceBaseURLs["new_lora_r16"], jpURL)
        XCTAssertEqual(plan.voiceBaseURLs["elsewhere_voice"], jpURL)
        XCTAssertNotNil(plan.voiceURLs["base_48k"], "bases are listed as voices too (self-contained)")
        XCTAssertTrue(plan.skipped.isEmpty)
        XCTAssertNil(plan.voiceURLs["content_student_v3"])

        // Legacy base removed -> only the legacy adapter is excluded; JP-bound voices still load.
        try FileManager.default.removeItem(at: legacyURL)
        let plan2 = VoiceLoadPlan.build(directory: dir, profiles: [profile])
        XCTAssertEqual(Set(plan2.skipped.keys), ["scan_only_lora_r16"])
        XCTAssertNotNil(plan2.voiceURLs["new_lora_r16"])
        XCTAssertNil(plan2.voiceURLs["scan_only_lora_r16"])
    }

    // MARK: Trainer base whitelist

    @MainActor
    func testTrainingBaseIsWhitelistedAndNeverAMergedLoRA() throws {
        let vm = StudioViewModel()
        try writeAdapter("mvc_v6_x_lora_r16.safetensors")
        try writeBase("mvc_v6_custom_48k.safetensors", seed: 4) // a merged LoRA voice: looks like a full model
        XCTAssertNil(vm.resolveTrainingBase(in: dir), "no catalog base installed -> refuse")

        let legacyURL = try writeBase(legacy, seed: 1)
        XCTAssertEqual(vm.resolveTrainingBase(in: dir), legacyURL)
        let jpURL = try writeBase(jp, seed: 9)
        XCTAssertEqual(vm.resolveTrainingBase(in: dir), jpURL, "JP base preferred when installed")
    }

    // MARK: Downloader

    @MainActor
    func testDownloadMissingRequiredSkipsOptionalItems() throws {
        let manifest = """
        {"schema_version":1,"updated_at":"2026-01-01","models":[
         {"id":"req","name":"R","filename":"req.safetensors","subtitle":"","size_hint":"1 MB","license":"MIT","category":"base","required":true,"hf_repo":null,"hf_path":null,"url":"file:///nonexistent/req.safetensors","sha256":null},
         {"id":"opt","name":"O","filename":"opt.safetensors","subtitle":"","size_hint":"1 MB","license":"MIT","category":"base","required":false,"hf_repo":null,"hf_path":null,"url":"file:///nonexistent/opt.safetensors","sha256":null}
        ]}
        """
        let cache = dir.appendingPathComponent("models.cache.json")
        try Data(manifest.utf8).write(to: cache)
        let mgr = ModelDownloadManager(weightsDirectory: dir, manifestCacheURL: cache)
        XCTAssertEqual(mgr.items.map(\.id), ["req", "opt"])
        mgr.downloadMissingRequired()
        XCTAssertTrue(mgr.states["req"]?.isDownloading == true)
        XCTAssertFalse(mgr.states["opt"]?.isDownloading == true, "optional/legacy item must not be fetched")
        mgr.cancel(itemID: "req")
        mgr.downloadAllMissing()
        XCTAssertTrue(mgr.states["opt"]?.isDownloading == true, "explicit 'get all' still includes optional items")
        mgr.cancel(itemID: "req"); mgr.cancel(itemID: "opt")
    }

    func testKnownBaseFilenamesPriorityAndFallbackCatalogRequiresOnlyJapaneseBase() {
        XCTAssertEqual(BaseModelCatalog.knownBaseFilenames, ["mvc_v6_base_jp_48k.safetensors", "mvc_v6_base_48k.safetensors"])
        let bases = BaseModelCatalog.fallbackItems.filter { $0.category == "base" }
        XCTAssertEqual(bases.map(\.filename), BaseModelCatalog.knownBaseFilenames)
        XCTAssertEqual(bases.map(\.required), [true, false], "fresh installs fetch only the JP base; legacy stays optional")
    }

    func testFallbackCatalogMatchesRepositoryManifest() throws {
        let root = URL(fileURLWithPath: #filePath) // <root>/app/Tests/MVCStudioTests/<file>
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let manifest = try JSONDecoder().decode(ModelManifest.self, from: Data(contentsOf: root.appendingPathComponent("models.json")))
        XCTAssertEqual(manifest.models, BaseModelCatalog.fallbackItems)
    }

    @MainActor
    func testStudioTrainsWithRecommendedLoRARecipeByDefault() {
        XCTAssertEqual(StudioViewModel().loraConfig, .recommendedV2)
    }

    // MARK: Non-blocking migration

    private func manifestJSON() -> String {
        """
        {"schema_version":1,"updated_at":"2026-01-01","models":[
         {"id":"mvc_v6_base_jp_48k","name":"JP","filename":"\(jp)","subtitle":"","size_hint":"77.0 MB","license":"MIT","category":"base","required":true,"hf_repo":null,"hf_path":null,"url":"https://example.invalid/jp","sha256":null},
         {"id":"mvc_v6_base_48k","name":"Legacy","filename":"\(legacy)","subtitle":"","size_hint":"77.0 MB","license":"MIT","category":"base","required":false,"hf_repo":null,"hf_path":null,"url":"https://example.invalid/l","sha256":null},
         {"id":"content_student_v3","name":"C","filename":"content_student_v3.safetensors","subtitle":"","size_hint":"1","license":"MIT","category":"frontend","required":true,"hf_repo":null,"hf_path":null,"url":"https://example.invalid/c","sha256":null},
         {"id":"rmvpe_student","name":"R","filename":"rmvpe_student.safetensors","subtitle":"","size_hint":"1","license":"MIT","category":"frontend","required":true,"hf_repo":null,"hf_path":null,"url":"https://example.invalid/r","sha256":null}
        ]}
        """
    }

    /// Real `StudioViewModel.needsInitialSetup` with an injected downloader whose catalog newly REQUIRES the JP base while
    /// only the legacy base + both frontends are installed.
    @MainActor
    func testNeedsInitialSetupMigrationLegacyInstallWithNewRequiredJPBase() throws {
        let cache = dir.appendingPathComponent("cache.json")
        try Data(manifestJSON().utf8).write(to: cache)
        let mgr = ModelDownloadManager(weightsDirectory: dir, manifestCacheURL: cache)
        let vm = StudioViewModel(downloader: mgr)
        vm.isEngineLoaded = false; vm.didSkipInitialSetup = false; vm.isRunningInitialSetup = false
        XCTAssertEqual(vm.downloader.missingRequiredCount, 3)
        XCTAssertTrue(vm.needsInitialSetup, "nothing installed -> setup")

        try writeBase(legacy, seed: 1)
        try writeFrontends()
        mgr.refreshInstalledStates()
        XCTAssertEqual(mgr.missingRequiredCount, 1, "only the new JP base is missing")
        XCTAssertFalse(vm.needsInitialSetup, "legacy base + frontends must not trap the user in setup")
        XCTAssertTrue(vm.isNewBaseModelAvailable, "drives the non-blocking upgrade banner")

        // A CORRUPT legacy base is not an installed base: setup is required again.
        try Data(repeating: 9, count: 4096).write(to: dir.appendingPathComponent(legacy))
        mgr.refreshInstalledStates()
        XCTAssertFalse(mgr.hasAnyInstalledBaseModel)
        XCTAssertTrue(vm.needsInitialSetup)

        try writeBase(legacy, seed: 1)
        try writeBase(jp, seed: 9)
        mgr.refreshInstalledStates()
        XCTAssertFalse(vm.needsInitialSetup)
        XCTAssertFalse(vm.isNewBaseModelAvailable)
    }

    @MainActor
    func testFreshInstallWithNothingStillNeedsSetupAndFrontendsAloneAreNotEnough() throws {
        let vm = StudioViewModel()
        vm.isEngineLoaded = false; vm.didSkipInitialSetup = false; vm.isRunningInitialSetup = false
        vm.downloader.setWeightsDirectory(dir)
        XCTAssertTrue(vm.needsInitialSetup)
        try writeFrontends()
        vm.downloader.refreshInstalledStates()
        XCTAssertTrue(vm.needsInitialSetup, "frontends without any base cannot run the engine")
        try writeBase(legacy, seed: 1)
        vm.downloader.refreshInstalledStates()
        XCTAssertFalse(vm.needsInitialSetup)
    }

    // MARK: targetHz sync before applyConfig

    @MainActor
    func testActiveProfileTargetHzAndPitchSyncedBeforeApplyConfig() {
        let vm = StudioViewModel()
        vm.profiles = [VoiceModelProfile(serverKey: "base_jp_48k", label: "JP", targetHz: 230, defaultPitchSemitones: 2)]
        vm.activeVoiceKey = "base_jp_48k"
        vm.targetHz = LiveDefaults.targetHz
        vm.pitchSemitones = 0
        vm.syncActiveProfileSettings()
        XCTAssertEqual(vm.targetHz, 230)
        XCTAssertEqual(vm.pitchSemitones, 2)
        vm.applyConfig()
        let cfg = vm.engine.snapshot().config
        XCTAssertEqual(cfg.targetHz, 230)
        XCTAssertEqual(cfg.pitchSemitones, 2)

        vm.activeVoiceKey = "unknown"
        vm.targetHz = 111
        vm.syncActiveProfileSettings()
        XCTAssertEqual(vm.targetHz, 111, "no matching profile -> live values untouched")
    }

    // MARK: skipped voices surface

    @MainActor
    func testSkippedVoicesAreSurfacedAsNonBlockingToastAndLog() {
        let vm = StudioViewModel()
        vm.profiles = [VoiceModelProfile(serverKey: "old", label: "Old Voice")]
        vm.reportSkippedVoices(["old": "needs legacy base"], kinds: ["old": .missingBase])
        XCTAssertEqual(vm.skippedVoices, ["old": "needs legacy base"])
        XCTAssertTrue(vm.logLines.contains { $0.contains("Skipped voice 'old'") })
        XCTAssertNil(vm.alert, "must not raise a blocking alert")
        vm.reportSkippedVoices([:])
        XCTAssertTrue(vm.skippedVoices.isEmpty)
    }

    // MARK: Review fixes (C1 / C3 / M1 / M2 / M5 / M8 / M9)

    func testCorruptAdapterHeaderIsUnresolvedNeverSelfContained() throws {
        try writeBase(legacy, seed: 1)
        let junk = dir.appendingPathComponent("mvc_v6_junk.safetensors")
        try Data(repeating: 0xAB, count: 256).write(to: junk)
        guard case .unresolved = resolve(junk) else { return XCTFail("unreadable header must be .unresolved, not .selfContained") }
        let plan = VoiceLoadPlan.build(directory: dir, profiles: [])
        XCTAssertNil(plan.voiceURLs["junk"])
        XCTAssertEqual(plan.skippedKinds["junk"], .invalidFile)
    }

    func testMalformedDeclaredProvenanceIsUnresolved() throws {
        try writeBase(legacy, seed: 1)
        // 31-byte SHA tensor: declared but malformed -> must NOT be treated as a provenance-less legacy adapter.
        let url = dir.appendingPathComponent("bad_sha_lora.safetensors")
        try writeSafetensors(url, ["meta.lora_rank": .i32([2]), "meta.lora_alpha": .f32([4]),
                                   "lora.x.A": .zeros([2, 2]), "lora.x.B": .zeros([2, 2]),
                                   "meta.base_sha256_u8": .u8([UInt8](repeating: 1, count: 31))])
        guard case .unresolved = resolve(url) else { return XCTFail("malformed provenance must be unresolved") }
        XCTAssertEqual(AdapterBaseResolver.resolveDetailed(voiceURL: url, profileBaseFilename: nil, weightsDirectory: dir).kind, .invalidFile)
    }

    func testFilenameOnlyProvenanceCannotPointAtAMergedVoice() throws {
        try writeBase(legacy, seed: 1)
        try writeBase("mvc_v6_my_merged_48k.safetensors", seed: 5) // looks like a full model, is NOT a catalog base
        let adapter = try writeAdapter("fn_only_lora.safetensors", baseName: "mvc_v6_my_merged_48k.safetensors")
        guard case .unresolved = resolve(adapter) else { return XCTFail("filename-only provenance must be restricted to known bases") }
        // A known base filename (no SHA) is accepted.
        let ok = try writeAdapter("fn_known_lora.safetensors", baseName: legacy)
        XCTAssertEqual(resolve(ok), .base(dir.appendingPathComponent(legacy)))
        // Renamed bases are accepted only when the SHA-256 verifies.
        let renamedBase = try writeBase("renamed_base.safetensors", seed: 7)
        let withSHA = try writeAdapter("renamed_sha_lora.safetensors", baseSHA: try SafetensorsHeader.sha256Digest(url: renamedBase), baseName: "renamed_base.safetensors")
        XCTAssertEqual(resolve(withSHA), .base(renamedBase))
        let wrongSHA = try writeAdapter("renamed_wrong_lora.safetensors", baseSHA: [UInt8](repeating: 4, count: 32), baseName: "renamed_base.safetensors")
        guard case .unresolved = resolve(wrongSHA) else { return XCTFail("renamed base with wrong SHA must be refused") }
    }

    func testCorruptBaseIsNeverBoundAndTrainingBaseFallsBackToValidLegacy() throws {
        let legacyURL = try writeBase(legacy, seed: 1)
        try Data(repeating: 7, count: 4096).write(to: dir.appendingPathComponent(jp)) // corrupt JP
        XCTAssertEqual(BaseModelCatalog.firstUsableKnownBase(in: dir), legacyURL)
        let adapter = try writeAdapter("jp_lora.safetensors", baseSHA: [UInt8](repeating: 3, count: 32), baseName: jp)
        guard case .unresolved(let reason) = resolve(adapter) else { return XCTFail("corrupt JP base must not be bound") }
        XCTAssertTrue(reason.contains(jp))
        XCTAssertEqual(AdapterBaseResolver.resolveDetailed(voiceURL: adapter, profileBaseFilename: nil, weightsDirectory: dir).kind, .invalidFile)
        // An adapter file is not a base either.
        try writeAdapter(jp)
        XCTAssertEqual(BaseModelCatalog.firstUsableKnownBase(in: dir), legacyURL)
    }

    func testDuplicateProfileKeysLastWinsAsAUnitAndSymlinksDeduplicate() throws {
        let jpURL = try writeBase(jp, seed: 9)
        let legacyURL = try writeBase(legacy, seed: 1)
        let a1 = try writeAdapter("elsewhere_a.safetensors")
        let a2 = try writeAdapter("elsewhere_b.safetensors")
        // Same key twice: the first claims JP, the second claims legacy. The LAST (checkpoint + provenance) wins as a unit.
        let p1 = VoiceModelProfile(serverKey: "dup", label: "1", checkpointPath: a1.path, baseModelFilename: jp)
        let p2 = VoiceModelProfile(serverKey: "dup", label: "2", checkpointPath: a2.path, baseModelFilename: legacy)
        var plan = VoiceLoadPlan.build(directory: dir, profiles: [p1, p2])
        XCTAssertEqual(plan.voiceURLs["dup"], a2)
        XCTAssertEqual(plan.voiceBaseURLs["dup"], legacyURL, "must not inherit the stale JP provenance of the first profile")
        // Swapped order -> swapped result (deterministic last-wins).
        plan = VoiceLoadPlan.build(directory: dir, profiles: [p2, p1])
        XCTAssertEqual(plan.voiceURLs["dup"], a1)
        XCTAssertEqual(plan.voiceBaseURLs["dup"], jpURL)

        // A symlink alias of a scan-discovered file registered under another key is loaded ONCE (the profile owns it).
        let scanned = try writeAdapter("mvc_v6_scanned_lora_r8.safetensors")
        let alias = dir.appendingPathComponent("alias_elsewhere/alias.safetensors")
        try FileManager.default.createDirectory(at: alias.deletingLastPathComponent(), withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(at: alias, withDestinationURL: scanned)
        let owner = VoiceModelProfile(serverKey: "owner", label: "O", checkpointPath: alias.path, baseModelFilename: jp)
        let plan2 = VoiceLoadPlan.build(directory: dir, profiles: [owner])
        XCTAssertNil(plan2.voiceURLs["scanned_lora_r8"], "same physical file must not be registered twice")
        XCTAssertEqual(plan2.voiceBaseURLs["owner"], jpURL)
    }

    func testVoiceLoadPlanCanBeBuiltOffTheMainActor() async throws {
        try writeBase(legacy, seed: 1)
        try writeAdapter("mvc_v6_bg_lora_r8.safetensors")
        let d = dir!
        let plan = await Task.detached { VoiceLoadPlan.build(directory: d, profiles: []) }.value
        XCTAssertNotNil(plan.voiceBaseURLs["bg_lora_r8"])
    }

    @MainActor
    func testSkipToastsDistinguishMissingMismatchAndCorrupt() {
        let vm = StudioViewModel()
        vm.reportSkippedVoices(
            ["a": "x", "b": "y", "c": "z"],
            kinds: ["a": .missingBase, "b": .baseMismatch, "c": .invalidFile]
        )
        let msgs = vm.toasts.visible.map(\.message) + vm.toasts.pending.map(\.message)
        XCTAssertEqual(msgs.count, 3)
        XCTAssertTrue(msgs.contains { $0.contains("見つからない") })
        XCTAssertTrue(msgs.contains { $0.contains("一致しない") })
        XCTAssertTrue(msgs.contains { $0.contains("破損") })
        vm.clearSkippedVoice("a")
        XCTAssertNil(vm.skippedVoices["a"], "a recovered voice leaves skippedVoices")
    }

    @MainActor
    func testActivatingAProfileSyncsPublishedAndEngineSettingsTogether() {
        let vm = StudioViewModel()
        let p = VoiceModelProfile(serverKey: "v", label: "V", targetHz: 245, defaultPitchSemitones: -3)
        vm.profiles = [p]
        vm.skippedVoices = ["v": "stale"]
        vm.adoptActiveProfile(p)
        XCTAssertEqual(vm.activeVoiceKey, "v")
        XCTAssertEqual(vm.targetHz, 245)
        XCTAssertEqual(vm.pitchSemitones, -3)
        let cfg = vm.engine.snapshot().config
        XCTAssertEqual(cfg.targetHz, 245)
        XCTAssertEqual(cfg.pitchSemitones, -3)
        XCTAssertNil(vm.skippedVoices["v"])
        // Same-key reload with changed values re-syncs both sides.
        var p2 = p; p2.targetHz = 260
        vm.profiles = [p2]
        vm.adoptActiveProfile(p2)
        XCTAssertEqual(vm.targetHz, 260)
        XCTAssertEqual(vm.engine.snapshot().config.targetHz, 260)
    }
}
