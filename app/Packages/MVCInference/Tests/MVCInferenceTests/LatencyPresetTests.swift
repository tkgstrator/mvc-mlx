import Foundation
import MLX
import MVCInference
import XCTest

/// T2: latency presets on synthetic (CI-runnable) weights.
final class LatencyPresetTests: XCTestCase {
    private var urls: SyntheticFixtures.URLs!
    private var engine: MVCEngine!

    override func setUpWithError() throws {
        urls = try SyntheticFixtures.make()
        engine = try SyntheticFixtures.engine(urls)
    }

    override func tearDownWithError() throws {
        if let urls { try? FileManager.default.removeItem(at: urls.dir) }
        engine = nil
    }

    private func configure(_ ms: Int, gateDb: Double = -200, hangoverMs: Int = 240) {
        engine.updateConfig {
            $0.latencyModeMs = ms
            $0.noiseGateDb = gateDb
            $0.gateHangoverMs = hangoverMs
        }
        engine.reset()
    }

    /// Streams `pcm` chunk by chunk (live path, padInitial = true).
    private func live(_ pcm: [Float], chunk: Int) -> [[Float]] {
        var outs: [[Float]] = []
        var pos = 0
        while pos + chunk <= pcm.count {
            outs.append(engine.step(Array(pcm[pos ..< (pos + chunk)]), padInitial: true).0)
            pos += chunk
        }
        return outs
    }

    func testPresetTableGeometry() {
        XCTAssertEqual(MVCLatencyPreset.supportedLatencyMs, [80, 100, 120, 200, 300])
        XCTAssertEqual(MVCLatencyPreset.defaultLatencyMs, 120)
        XCTAssertEqual(MVCEngineConfig().latencyModeMs, 120)
        let expected: [(ms: Int, f: Int, c: Int, l: Int, lag: Int)] = [
            (80, 2, 20, 4, 3), (100, 2, 40, 4, 4), (120, 2, 40, 6, 5), (200, 4, 40, 12, 4), (300, 6, 40, 20, 4),
        ]
        for e in expected {
            var cfg = MVCEngineConfig()
            cfg.latencyModeMs = e.ms
            XCTAssertEqual(cfg.chunkFrames, e.f)
            XCTAssertEqual(cfg.chunkSamplesIn, e.f * 160)
            XCTAssertEqual(cfg.chunkMs, e.f * 10)
            XCTAssertEqual(cfg.frontendLookaheadMs, e.c)
            XCTAssertEqual(cfg.pitchLookaheadMs, 20, "v6/LoRA are trained with the 20 ms pitch head")
            XCTAssertEqual(cfg.genLookaheadFrames, e.l)
            XCTAssertEqual(cfg.algorithmicLatencyMs, e.ms, "label must equal 10F + max(heads) + 10L")
            XCTAssertEqual(cfg.preset.outputLagFrames % cfg.chunkFrames, 0)
            XCTAssertEqual(cfg.preset.outputLagChunks, e.lag)
        }
        XCTAssertTrue(MVCLatencyPreset.ms300.isExperimental)
        XCTAssertFalse(MVCLatencyPreset.all.dropLast().contains { $0.isExperimental })
    }

    func testUnknownLatencySnapsToNearestPreset() {
        let cases: [(Int, Int)] = [(0, 80), (79, 80), (90, 100), (110, 120), (150, 120), (160, 200), (199, 200), (250, 300), (5000, 300)]
        for (input, want) in cases {
            XCTAssertEqual(MVCLatencyPreset.nearest(to: input).latencyMs, want, "nearest(\(input))")
        }
        let snap = engine.updateConfig { $0.latencyModeMs = 230 }
        XCTAssertEqual(snap.config.latencyModeMs, 200)
        XCTAssertEqual(snap.chunkSamplesIn, 640)
        XCTAssertEqual(engine.snapshot().chunkSamplesIn, 640)
        XCTAssertEqual(engine.updateConfig { $0.latencyModeMs = 120 }.chunkSamplesIn, 320)
    }

    /// Every preset: exact initial padding (outputLagChunks all-zero chunks), then non-zero finite audio
    /// of exactly F*480 samples per step, running long enough to enter the compiled steady state.
    func testAllPresetsExactPaddingThenSteadyAudio() {
        let pcm = SyntheticFixtures.speechLike(seconds: 2.4)
        for preset in MVCLatencyPreset.all {
            configure(preset.latencyMs)
            let outs = live(pcm, chunk: preset.chunkSamplesIn)
            let lag = preset.outputLagChunks
            for (i, o) in outs.enumerated() {
                XCTAssertEqual(o.count, preset.chunkSamplesOut, "\(preset.latencyMs) ms step \(i) length")
                XCTAssertTrue(o.allSatisfy(\.isFinite), "\(preset.latencyMs) ms step \(i) finite")
                if i < lag {
                    XCTAssertTrue(o.allSatisfy { $0 == 0 }, "\(preset.latencyMs) ms: step \(i) must be pure padding")
                } else {
                    XCTAssertGreaterThan(AudioMetrics.rms(o[...]), 1e-4, "\(preset.latencyMs) ms: step \(i) must carry audio")
                }
            }
            let committed = (outs.count - lag) * preset.chunkFrames
            XCTAssertGreaterThanOrEqual(committed, 120 + 60, "must pass pastFrames (60) into the compiled path")
        }
    }

    /// Stream output must be sample-aligned with offline, and its distance to offline must hold or improve as
    /// the generator lookahead grows (100 -> 120 -> 200 -> 300 all use the offline 40 ms content head).
    func testStreamOfflineConsistencyHoldsAsLookaheadGrows() throws {
        let pcm = SyntheticFixtures.speechLike(seconds: 3.0)
        configure(120)
        let offline = engine.convertUtterance(pcm, mode: .offline).0
        let lo = 80 * 480, hi = offline.count - 30 * 480
        var dists: [Int: Double] = [:]
        for ms in [100, 120, 200, 300] {
            configure(ms)
            let stream = engine.convertUtterance(pcm, mode: .stream).0
            XCTAssertEqual(stream.count, offline.count)
            let aligned = AudioMetrics.mae(Array(stream[lo ..< hi]), Array(offline[lo ..< hi]))
            let early = AudioMetrics.mae(Array(stream[(lo + 480) ..< hi]), Array(offline[lo ..< (hi - 480)]))
            let late = AudioMetrics.mae(Array(stream[lo ..< (hi - 480)]), Array(offline[(lo + 480) ..< hi]))
            XCTAssertLessThan(aligned, 0.5 * min(early, late), "\(ms) ms stream must be frame-aligned with offline")
            dists[ms] = AudioMetrics.multiResLogSTFTDistance(stream, offline, lo: lo, hi: hi)
            try print(String(format: "  [synthetic] %d ms stream-vs-offline: mae=%.3e (±1 frame %.3e/%.3e) logSTFT=%.3f dB",
                             ms, aligned, early, late, XCTUnwrap(dists[ms])))
        }
        let order = [100, 120, 200, 300]
        for (a, b) in zip(order, order.dropFirst()) {
            XCTAssertLessThanOrEqual(try XCTUnwrap(dists[b]), try XCTUnwrap(dists[a]) * 1.02 + 1e-6, "\(b) ms must not be farther from offline than \(a) ms")
        }
    }

    /// Offline conversion uses the fixed training frontend (content 40 ms / pitch 20 ms) for every live preset.
    func testOfflineIndependentOfLiveLatencyMode() throws {
        let pcm = SyntheticFixtures.speechLike(seconds: 1.0)
        var ref: [Float]?
        for ms in MVCLatencyPreset.supportedLatencyMs {
            configure(ms)
            let y = engine.convertUtterance(pcm, mode: .offline).0
            if let ref { XCTAssertEqual(y, ref, "offline output changed with live preset \(ms) ms") } else { ref = y }
        }
        // Sensitivity: the fixture's 20 ms and 40 ms content heads really differ, so the check above is meaningful.
        let content = try ContentStudentMLX(safetensorsURL: urls.content)
        let mel = CausalLogMelMLX().forward(MLXArray(pcm, [1, pcm.count]))
        let d = AudioMetrics.mae(
            content.forwardFromMel(mel, lookaheadMs: 20).asType(.float32).asArray(Float.self),
            content.forwardFromMel(mel, lookaheadMs: 40).asType(.float32).asArray(Float.self),
        )
        XCTAssertGreaterThan(d, 1e-3)
    }

    /// E4: a stale chunk cut for a different preset is dropped without touching any state.
    func testMismatchedExpectedChunkSamplesIsANoOp() {
        let pcm = SyntheticFixtures.speechLike(seconds: 1.2)
        configure(120)
        let ref = live(pcm, chunk: 320)
        engine.reset()
        var got: [[Float]] = []
        var pos = 0
        while pos + 320 <= pcm.count {
            let before = engine.snapshot().totalChunks
            let stale = engine.step(Array(pcm[pos ..< min(pcm.count, pos + 640)]), padInitial: true, expectedChunkSamples: 640)
            XCTAssertTrue(stale.0.isEmpty)
            XCTAssertEqual(stale.1, 0)
            XCTAssertEqual(engine.snapshot().totalChunks, before, "stale chunk must not count")
            got.append(engine.step(Array(pcm[pos ..< (pos + 320)]), padInitial: true, expectedChunkSamples: 320).0)
            pos += 320
        }
        XCTAssertEqual(got, ref, "interleaved stale chunks must not perturb the stream")
    }

    func testStreamingIsDeterministic() {
        let pcm = SyntheticFixtures.speechLike(seconds: 1.5)
        for ms in [120, 200] {
            configure(ms)
            let a = engine.convertUtterance(pcm, mode: .stream).0
            let b = engine.convertUtterance(pcm, mode: .stream).0
            XCTAssertEqual(a, b, "\(ms) ms convertUtterance(.stream) must be bit-identical on rerun")
            configure(ms)
            let la = live(pcm, chunk: MVCLatencyPreset.nearest(to: ms).chunkSamplesIn)
            engine.reset()
            let lb = live(pcm, chunk: MVCLatencyPreset.nearest(to: ms).chunkSamplesIn)
            XCTAssertEqual(la, lb, "\(ms) ms live stream must be bit-identical after reset()")
        }
    }
}
