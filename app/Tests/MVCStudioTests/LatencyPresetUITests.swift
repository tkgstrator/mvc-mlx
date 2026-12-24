import MVCInference
import XCTest
@testable import MVCStudio

/// App-layer coverage for the 80…300 ms latency presets (T4): preset list, applyConfig snap +
/// live reconfigure, stale-chunk dropping in the pump path, tile / caption semantics.
/// No microphone or CoreAudio device is needed: the pump is driven through `enqueueInput`.
final class LatencyPresetUITests: XCTestCase {
    // MARK: Preset list / defaults

    func testPresetListAndDefaultMatchEngine() {
        XCTAssertEqual(LiveDefaults.latencyModesMs, MVCLatencyPreset.supportedLatencyMs)
        XCTAssertEqual(LiveDefaults.latencyModesMs, [80, 100, 120, 200, 300])
        XCTAssertEqual(LiveDefaults.latencyModeMs, MVCLatencyPreset.defaultLatencyMs)
        XCTAssertEqual(LiveDefaults.latencyModeMs, 120)
        XCTAssertEqual(LiveDefaults.latencyModesMs.filter { LiveDefaults.latencyPreset(for: $0).isExperimental }, [300])
    }

    @MainActor
    func testResetToDefaultFromEveryPreset() {
        let vm = StudioViewModel()
        for ms in LiveDefaults.latencyModesMs where ms != LiveDefaults.latencyModeMs {
            vm.latencyModeMs = ms
            vm.applyConfig()
            XCTAssertFalse(vm.isLiveControlDefault(.latency))
            XCTAssertEqual(vm.audio.chunkSamplesIn, LiveDefaults.latencyPreset(for: ms).chunkSamplesIn)

            vm.resetLiveControl(.latency)
            XCTAssertTrue(vm.isLiveControlDefault(.latency))
            XCTAssertEqual(vm.engine.snapshot().config.latencyModeMs, 120)
            XCTAssertEqual(vm.audio.chunkSamplesIn, 320)
        }
        vm.latencyModeMs = 300
        vm.applyConfig()
        vm.resetAllLiveControlsToDefault()
        XCTAssertTrue(vm.isAllLiveControlsDefault)
        XCTAssertEqual(vm.audio.chunkSamplesIn, 320)
    }

    // MARK: applyConfig snap + reconfigure

    @MainActor
    func testApplyConfigSnapsUnknownKeyToNearestPreset() {
        let vm = StudioViewModel()
        vm.latencyModeMs = 130
        vm.applyConfig()
        XCTAssertEqual(vm.latencyModeMs, 120)

        vm.latencyModeMs = 250 // tie -> higher-latency preset
        vm.applyConfig()
        XCTAssertEqual(vm.latencyModeMs, 300)
        XCTAssertEqual(vm.engine.snapshot().config.latencyModeMs, 300)
        XCTAssertEqual(vm.audio.chunkSamplesIn, 960)

        vm.latencyModeMs = 10_000
        vm.applyConfig()
        XCTAssertEqual(vm.latencyModeMs, 300)
    }

    @MainActor
    func testPresetChangeReconfiguresLiveAudioButPitchAndGateDoNot() {
        let vm = StudioViewModel()
        let audio = vm.audio
        audio.bindEngineWithoutAudioIO(vm.engine)
        audio.isRunning = true
        defer { audio.isRunning = false }
        XCTAssertEqual(audio.chunkSamplesIn, 320)

        // Sub-chunk input stays pending (no pump).
        audio.enqueueInput([Float](repeating: 0.01, count: 100))
        XCTAssertEqual(audio.pendingSampleCount, 100)
        vm.latencyHistoryMs = [10, 11, 12]
        audio.metrics.setDisplay(computeMs: 9, rtf: 0.45)

        // Pitch / gate / bypass-free changes: no reconfigure, nothing cleared.
        vm.pitchSemitones = 3
        vm.applyConfig()
        vm.noiseGateDb = -40
        vm.applyConfig()
        XCTAssertEqual(audio.chunkSamplesIn, 320)
        XCTAssertEqual(audio.pendingSampleCount, 100)
        XCTAssertEqual(vm.latencyHistoryMs, [10, 11, 12])
        XCTAssertEqual(audio.metrics.computeMs, 9)

        // Same chunk size (120 -> 80 keeps F = 2): no reconfigure either.
        vm.latencyModeMs = 80
        vm.applyConfig()
        XCTAssertEqual(audio.chunkSamplesIn, 320)
        XCTAssertEqual(audio.pendingSampleCount, 100)
        XCTAssertEqual(vm.latencyHistoryMs, [10, 11, 12])

        // 200 ms: 40 ms chunks -> pending cleared, size updated, history + metrics restarted.
        vm.latencyModeMs = 200
        vm.applyConfig()
        XCTAssertEqual(audio.chunkSamplesIn, 640)
        XCTAssertEqual(audio.pendingSampleCount, 0)
        XCTAssertTrue(vm.latencyHistoryMs.isEmpty)
        XCTAssertEqual(audio.metrics.computeMs, 0)
        let cfg = vm.engine.snapshot().config
        XCTAssertEqual(cfg.latencyModeMs, 200)
        XCTAssertEqual(cfg.pitchSemitones, 3, accuracy: 1e-9)
        XCTAssertEqual(cfg.noiseGateDb, -40, accuracy: 1e-9)
    }

    @MainActor
    func testPresetChosenBeforeLoadIsKeptByEngine() {
        let vm = StudioViewModel()
        XCTAssertFalse(vm.engine.snapshot().isLoaded)
        vm.latencyModeMs = 200
        vm.applyConfig()
        let snap = vm.engine.snapshot()
        XCTAssertEqual(snap.config.latencyModeMs, 200)
        XCTAssertEqual(snap.chunkSamplesIn, 640)
        // Re-applying the same state (what loadEngineIfAvailable does after loading) is a no-op.
        vm.latencyHistoryMs = [5]
        vm.applyConfig()
        XCTAssertEqual(vm.latencyHistoryMs, [5])
        XCTAssertEqual(vm.audio.chunkSamplesIn, 640)
    }

    // MARK: Pump path / stale chunk

    @MainActor
    private func waitUntilIdle(_ audio: LiveAudioEngine, timeout: TimeInterval = 5) async {
        let deadline = Date().addingTimeInterval(timeout)
        while audio.inflight && Date() < deadline {
            try? await Task.sleep(nanoseconds: 2_000_000)
        }
        XCTAssertFalse(audio.inflight, "pump did not finish")
    }

    @MainActor
    func testPumpProcessesMatchingChunk() async {
        let engine = MVCEngine() // unloaded: steps through the bypass/upsample path
        let audio = LiveAudioEngine()
        audio.bindEngineWithoutAudioIO(engine)
        var latencies: [Double] = []
        audio.onChunkLatency = { latencies.append($0) }
        audio.isRunning = true
        defer { audio.isRunning = false }

        audio.enqueueInput([Float](repeating: 0.1, count: 320))
        XCTAssertTrue(audio.inflight)
        await waitUntilIdle(audio)
        XCTAssertEqual(audio.droppedStaleChunks, 0)
        XCTAssertEqual(latencies.count, 1)
        XCTAssertEqual(engine.snapshot().totalChunks, 1)
    }

    @MainActor
    func testStaleChunkIsDroppedWithoutMetricsOrStateChange() async {
        let engine = MVCEngine()
        let audio = LiveAudioEngine()
        audio.bindEngineWithoutAudioIO(engine)
        XCTAssertEqual(audio.chunkSamplesIn, 320)
        var latencies: [Double] = []
        audio.onChunkLatency = { latencies.append($0) }
        audio.isRunning = true
        defer { audio.isRunning = false }

        // The engine switched to 200 ms (640-sample chunks) but the audio path still cuts 320-sample
        // chunks: exactly the state of a chunk that was in flight across a preset switch.
        engine.updateConfig { $0.latencyModeMs = 200 }
        audio.enqueueInput([Float](repeating: 0.1, count: 320))
        await waitUntilIdle(audio)

        XCTAssertEqual(audio.droppedStaleChunks, 1)
        XCTAssertTrue(latencies.isEmpty)
        XCTAssertEqual(audio.metrics.computeMs, 0)
        XCTAssertEqual(audio.waveform.output.value(at: LiveWaveformModel.historyChunks - 1), 0)
        XCTAssertEqual(engine.snapshot().totalChunks, 0, "stale chunk must not touch engine state")

        // After the reconfigure the next correctly-sized chunk flows normally.
        audio.reconfigureChunk(engine.snapshot().chunkSamplesIn)
        audio.enqueueInput([Float](repeating: 0.1, count: 640))
        await waitUntilIdle(audio)
        XCTAssertEqual(audio.droppedStaleChunks, 1)
        XCTAssertEqual(latencies.count, 1)
        XCTAssertEqual(engine.snapshot().totalChunks, 1)
    }

    /// A result computed for a session that has since ended (reconfigure here; stop/start uses the same
    /// counter) must neither play, record metrics, nor clear the NEW session's `inflight` flag.
    @MainActor
    func testResultFromEndedSessionIsIgnoredAndLeavesInflightAlone() async {
        let engine = MVCEngine()
        let audio = LiveAudioEngine()
        audio.bindEngineWithoutAudioIO(engine)
        var latencies: [Double] = []
        audio.onChunkLatency = { latencies.append($0) }
        audio.isRunning = true
        defer { audio.isRunning = false }

        audio.enqueueInput([Float](repeating: 0.1, count: 320))   // dispatches a 320-sample chunk
        XCTAssertTrue(audio.inflight)
        audio.reconfigureChunk(320)                                // session ends while it is in flight
        XCTAssertFalse(audio.inflight, "reconfigure frees the pump for the new session")

        // New session immediately dispatches its own chunk before the old completion lands.
        audio.enqueueInput([Float](repeating: 0.1, count: 320))
        XCTAssertTrue(audio.inflight)
        await waitUntilIdle(audio)

        XCTAssertGreaterThanOrEqual(audio.droppedStaleChunks, 1, "old completion must be discarded")
        XCTAssertEqual(latencies.count, 1, "only the new session's chunk is reported")
        XCTAssertFalse(audio.inflight)
    }

    func testStaleResultClassification() {
        XCTAssertTrue(LiveAudioEngine.isStaleChunkResult([], computeMs: 0))
        XCTAssertFalse(LiveAudioEngine.isStaleChunkResult([], computeMs: 0.3))
        XCTAssertFalse(LiveAudioEngine.isStaleChunkResult([0], computeMs: 0))
    }

    // MARK: Tile / caption semantics

    func testEstimatedLatencyTile() {
        for preset in MVCLatencyPreset.all {
            XCTAssertEqual(
                LatencyDisplay.estimatedLatencyMs(preset: preset, isRunning: false, smoothedComputeMs: 17),
                Double(preset.algorithmicLatencyMs)
            )
            XCTAssertEqual(
                LatencyDisplay.estimatedLatencyMs(preset: preset, isRunning: true, smoothedComputeMs: 17),
                Double(preset.algorithmicLatencyMs) + 17
            )
        }
        XCTAssertEqual(MVCLatencyPreset.ms200.chunkMs, 40)
        XCTAssertEqual(MVCLatencyPreset.ms300.chunkMs, 60)
    }

    func testCaptionsAreFactualAndMarkExperimental() {
        for preset in MVCLatencyPreset.all {
            let text = LatencyDisplay.caption(for: preset)
            XCTAssertTrue(text.hasPrefix("\(preset.latencyMs) ms: チャンク \(preset.chunkMs) ms"), text)
            XCTAssertTrue(text.contains("生成先読み \(preset.genLookaheadFrames * 10) ms"), text)
            XCTAssertFalse(text.contains("高音質"), text)
            XCTAssertEqual(LatencyDisplay.showsMonitoringCaution(preset), preset.latencyMs >= 200)
        }
        XCTAssertEqual(
            LatencyDisplay.caption(for: .ms200),
            "200 ms: チャンク 40 ms + 特徴先読み 40 ms + 生成先読み 120 ms。遅延と引き換えにオフライン変換に近づきます"
        )
        XCTAssertTrue(MVCLatencyPreset.ms300.isExperimental)
        XCTAssertFalse(MVCLatencyPreset.ms200.isExperimental)
    }
}
