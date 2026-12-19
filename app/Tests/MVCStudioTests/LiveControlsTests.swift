import MVCInference
import XCTest
@testable import MVCStudio

final class LiveControlsTests: XCTestCase {
    // MARK: LiveMetricsSampler

    @MainActor
    func testSamplerThrottlesAndAveragesWindow() {
        var now: TimeInterval = 100
        let sampler = LiveMetricsSampler(publishInterval: 0.5, clock: { now })

        // First sample publishes immediately.
        sampler.record(computeMs: 10, chunkMs: 20)
        XCTAssertEqual(sampler.computeMs, 10, accuracy: 1e-9)

        // Within the window nothing changes, however wild the per-chunk values are.
        for ms in [2.0, 30.0, 4.0, 8.0] {
            now += 0.02
            sampler.record(computeMs: ms, chunkMs: 20)
            XCTAssertEqual(sampler.computeMs, 10, accuracy: 1e-9)
        }

        // Window elapses: mean (and peak) of the accumulated samples is published.
        now += 0.5
        sampler.record(computeMs: 6, chunkMs: 20)
        XCTAssertEqual(sampler.computeMs, (2 + 30 + 4 + 8 + 6) / 5.0, accuracy: 1e-9)
        XCTAssertEqual(sampler.peakComputeMs, 30, accuracy: 1e-9)
        XCTAssertEqual(sampler.rtf, (2 + 30 + 4 + 8 + 6) / 5.0 / 20.0, accuracy: 1e-9)
    }

    @MainActor
    func testSamplerPublishCountIsBounded() {
        var now: TimeInterval = 0
        let sampler = LiveMetricsSampler(publishInterval: 0.5, clock: { now })
        var publishes = 0
        let sub = sampler.objectWillChange.sink { publishes += 1 }
        for _ in 0..<500 {        // 10 s of 20 ms chunks
            now += 0.02
            sampler.record(computeMs: 12, chunkMs: 20)
        }
        withExtendedLifetime(sub) {}
        // ≈ 2 Hz over 10 s, not 50 Hz (each publish may fire up to 3 willChange events).
        XCTAssertLessThan(publishes, 80)
    }

    @MainActor
    func testSamplerResetAndFlush() {
        var now: TimeInterval = 0
        let sampler = LiveMetricsSampler(publishInterval: 10, clock: { now })
        sampler.record(computeMs: 5, chunkMs: 20)
        now += 1
        sampler.record(computeMs: 15, chunkMs: 20)
        XCTAssertEqual(sampler.computeMs, 5, accuracy: 1e-9)
        sampler.flush()
        XCTAssertEqual(sampler.computeMs, 15, accuracy: 1e-9)
        sampler.reset()
        XCTAssertEqual(sampler.computeMs, 0)
        XCTAssertEqual(sampler.rtf, 0)
    }

    // MARK: Level ring / envelope

    func testLevelRingOrderAndWrap() {
        var ring = LevelRing(capacity: 4)
        for v in 1...6 { ring.push(Float(v)) }
        XCTAssertEqual((0..<4).map { ring.value(at: $0) }, [3, 4, 5, 6])
        ring.clear()
        XCTAssertEqual((0..<4).map { ring.value(at: $0) }, [0, 0, 0, 0])
    }

    func testEnvelopeLogScalingAndAttackRelease() {
        XCTAssertEqual(LevelEnvelope.normalized(peak: 0), 0, accuracy: 1e-6)
        XCTAssertEqual(LevelEnvelope.normalized(peak: 1.0), 1, accuracy: 1e-6)         // clamps above ceiling
        let speech = LevelEnvelope.normalized(peak: 0.1)                                // −20 dBFS
        XCTAssertGreaterThan(speech, 0.55)
        XCTAssertLessThan(speech, 0.8)                                                  // not saturated

        var env = LevelEnvelope()
        let up = env.update(peak: 0.5)
        XCTAssertGreaterThan(up, 0.5)                                                   // fast attack
        let down = env.update(peak: 0)
        XCTAssertGreaterThan(down, up * 0.8)                                            // slow release
        XCTAssertLessThan(down, up)
    }

    @MainActor
    func testWaveformModelPushes() {
        let model = LiveWaveformModel()
        model.pushOutput([Float](repeating: 0.3, count: 960))
        XCTAssertGreaterThan(model.output.value(at: LiveWaveformModel.historyChunks - 1), 0.4)
        XCTAssertEqual(model.input.value(at: LiveWaveformModel.historyChunks - 1), 0)
        model.clear()
        XCTAssertEqual(model.output.value(at: LiveWaveformModel.historyChunks - 1), 0)
    }

    // MARK: Defaults / reset

    func testDefaultsComeFromEngineConfig() {
        let cfg = MVCEngineConfig()
        XCTAssertEqual(LiveDefaults.latencyModeMs, cfg.latencyModeMs)
        XCTAssertEqual(LiveDefaults.pitchSemitones, cfg.pitchSemitones)
        XCTAssertEqual(LiveDefaults.noiseGateDb, cfg.noiseGateDb)
        XCTAssertTrue(LiveDefaults.latencyModesMs.contains(LiveDefaults.latencyModeMs))
    }

    @MainActor
    func testResetLiveControlsRestoresDefaultsAndAppliesConfig() {
        let vm = StudioViewModel()
        XCTAssertTrue(vm.isAllLiveControlsDefault)

        vm.latencyModeMs = 80
        vm.pitchSemitones = 4.5
        vm.noiseGateDb = -30
        vm.audio.monitorGain = 0.2
        XCTAssertFalse(vm.isAllLiveControlsDefault)
        for c in LiveControl.allCases { XCTAssertFalse(vm.isLiveControlDefault(c)) }

        vm.resetLiveControl(.pitch)
        XCTAssertTrue(vm.isLiveControlDefault(.pitch))
        XCTAssertFalse(vm.isLiveControlDefault(.latency))

        vm.resetAllLiveControlsToDefault()
        XCTAssertTrue(vm.isAllLiveControlsDefault)
        XCTAssertEqual(vm.latencyModeMs, LiveDefaults.latencyModeMs)
        XCTAssertEqual(vm.noiseGateDb, LiveDefaults.noiseGateDb)
        XCTAssertEqual(vm.audio.monitorGain, LiveDefaults.monitorGain, accuracy: 1e-6)
        let cfg = vm.engine.snapshot().config
        XCTAssertEqual(cfg.latencyModeMs, LiveDefaults.latencyModeMs)
        XCTAssertEqual(cfg.noiseGateDb, LiveDefaults.noiseGateDb)
    }

    // MARK: Voice kind

    func testVoiceProfileLoRADetection() throws {
        XCTAssertFalse(VoiceModelProfile(serverKey: "base_48k", label: "Base", archBadge: "v6 48k").isLoRA)
        XCTAssertTrue(VoiceModelProfile(serverKey: "a", label: "A", archBadge: "LoRA r16").isLoRA)
        XCTAssertTrue(VoiceModelProfile(serverKey: "b", label: "B", checkpointPath: "/w/mvc_v6_b_lora_r8.safetensors").isLoRA)
        XCTAssertTrue(VoiceModelProfile(serverKey: "c", label: "C", baseModelFilename: "mvc_v6_base_48k.safetensors").isLoRA)

        // Legacy profiles.json without the new key still decodes.
        let legacy = VoiceModelProfile(serverKey: "old", label: "Old")
        var json = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(legacy)) as? [String: Any])
        json.removeValue(forKey: "baseModelFilename")
        let decoded = try JSONDecoder().decode(VoiceModelProfile.self, from: JSONSerialization.data(withJSONObject: json))
        XCTAssertNil(decoded.baseModelFilename)
    }
}
