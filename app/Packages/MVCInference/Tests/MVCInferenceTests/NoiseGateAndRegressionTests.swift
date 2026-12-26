import Foundation
import MLX
import MVCInference
import XCTest

/// T2: delay-compensated noise gate (E2) and latent-bug regressions (E3a/b/d) on synthetic weights.
final class NoiseGateAndRegressionTests: XCTestCase {
    private var urls: SyntheticFixtures.URLs!

    override func setUpWithError() throws {
        urls = try SyntheticFixtures.make()
    }

    override func tearDownWithError() throws {
        if let urls { try? FileManager.default.removeItem(at: urls.dir) }
    }

    // MARK: - E2 noise gate

    /// 0.48 s near-silence, 0.96 s speech burst, 0.96 s near-silence. Boundaries are multiples of 960
    /// input samples so they fall on chunk boundaries for every preset (F = 2, 4, 6).
    private let burstStart = 8 * 960
    private let burstEnd = 24 * 960

    private func burstSignal() -> [Float] {
        let n = 40 * 960
        let speech = SyntheticFixtures.speechLike(seconds: Double(n) / 16000.0, seed: 9)
        var g = SyntheticFixtures.RNG(3)
        return (0 ..< n).map { i in (i >= burstStart && i < burstEnd) ? speech[i] : 1e-4 * g.next() }
    }

    private func setGate(_ e: MVCEngine, ms: Int, db: Double, hangoverMs: Int) {
        e.updateConfig {
            $0.latencyModeMs = ms
            $0.noiseGateDb = db
            $0.gateHangoverMs = hangoverMs
        }
        e.reset()
    }

    /// For every preset and for a zero AND the default hangover: all output that carries burst input is passed
    /// untouched (end of phrase NOT clipped), the onset is opened exactly at the burst's first output sample
    /// (only the 24-sample anti-click ramp), and the gate still closes in the silence afterwards.
    func testGateIsDelayCompensatedForAllPresets() throws {
        let e = try SyntheticFixtures.engine(urls)
        let pcm = burstSignal()
        let ramp = 24
        let lo = burstStart * 3, hi = burstEnd * 3
        for preset in MVCLatencyPreset.all {
            setGate(e, ms: preset.latencyMs, db: -200, hangoverMs: 240)
            let open = e.convertUtterance(pcm, mode: .stream).0
            XCTAssertGreaterThan(AudioMetrics.rms(open[(hi - 4800) ..< hi]), 1e-3, "phrase end must carry audio")
            for hang in [0, 240] {
                setGate(e, ms: preset.latencyMs, db: -50, hangoverMs: hang)
                let gated = e.convertUtterance(pcm, mode: .stream).0
                let tag = "\(preset.latencyMs) ms / hangover \(hang) ms"
                XCTAssertEqual(gated.count, open.count)
                // The gate starts open (as before E2): the first `ramp` samples are the anti-click fade-out.
                XCTAssertTrue(gated[ramp ..< lo].allSatisfy { $0 == 0 }, "\(tag): pre-onset silence must stay gated")
                XCTAssertEqual(Array(gated[(lo + ramp) ..< hi]), Array(open[(lo + ramp) ..< hi]),
                               "\(tag): burst (incl. its last \(preset.algorithmicLatencyMs) ms) must pass unclipped")
                for i in 1 ..< ramp {
                    XCTAssertEqual(gated[lo + i], open[lo + i] * Float(i) / Float(ramp - 1), accuracy: 1e-7, "\(tag): onset ramp")
                }
                // Hangover is exact (chunk-aligned for every preset): the silent tail is passed for precisely
                // `hang` ms of output time, then the gate closes (24-sample fade, then true silence).
                let closeAt = hi + hang * 48
                XCTAssertEqual(Array(gated[hi ..< closeAt]), Array(open[hi ..< closeAt]),
                               "\(tag): tail must be passed for exactly the hangover")
                XCTAssertTrue(gated[(closeAt + ramp)...].allSatisfy { $0 == 0 }, "\(tag): gate must close right after the hangover")
            }
        }
    }

    /// Same guarantee on the live path (`step`, padInitial): input chunk k is carried by output step k + lag.
    func testLiveGateTailNotClippedForAllPresets() throws {
        let e = try SyntheticFixtures.engine(urls)
        let pcm = burstSignal()
        for preset in MVCLatencyPreset.all {
            let n = preset.chunkSamplesIn
            func run(_ db: Double) -> [[Float]] {
                setGate(e, ms: preset.latencyMs, db: db, hangoverMs: 0)
                return stride(from: 0, to: pcm.count - n + 1, by: n).map { e.step(Array(pcm[$0 ..< ($0 + n)])).0 }
            }
            let open = run(-200)
            let gated = run(-50)
            let lag = preset.outputLagChunks
            let firstBurst = burstStart / n, lastBurst = burstEnd / n - 1
            for k in (firstBurst + 1) ... lastBurst {
                XCTAssertEqual(gated[k + lag], open[k + lag], "\(preset.latencyMs) ms: burst chunk \(k) muted/altered")
            }
            XCTAssertGreaterThan(AudioMetrics.rms(open[lastBurst + lag][...]), 1e-3)
            XCTAssertTrue(gated[lastBurst + lag + 2].allSatisfy { $0 == 0 }, "\(preset.latencyMs) ms: gate must close")
            XCTAssertTrue(gated[firstBurst + lag - 1].allSatisfy { $0 == 0 }, "\(preset.latencyMs) ms: no early open")
        }
    }

    // MARK: - E3a StepKey / E3b crossfade clamp

    private func v6Call(_ v6: MVCV6Vits48MLX, F: Int, L: Int, xfMs: Double) -> MLXArray {
        let n = F + L
        let y = v6.step(
            phChunk: (0 ..< (n * MVCConstants.contentDim)).map { Float(($0 % 97) - 48) * 0.002 },
            f0Chunk: [Float](repeating: 220, count: n),
            uvChunk: [Float](repeating: 1, count: n),
            lookaheadFrames: L, crossfadeMs: xfMs,
        )
        eval(y)
        return y
    }

    /// Compiled-graph cache must key on the output slice geometry: after F2/L6/5 ms reaches the compiled
    /// steady state, F1/L7/15 ms (same totalFrames / crop start) used to reuse the F2 graph and emit 960 samples.
    func testStepKeyIncludesOutputGeometry() throws {
        for crop in [true, false] {
            let v6 = try MVCV6Vits48MLX(safetensorsURL: urls.v6, voiceName: "v", cropStages: crop)
            for _ in 0 ..< 40 { _ = v6Call(v6, F: 2, L: 6, xfMs: 5) }
            XCTAssertEqual(v6Call(v6, F: 2, L: 6, xfMs: 5).dim(1), 960)
            XCTAssertEqual(v6Call(v6, F: 1, L: 7, xfMs: 15).dim(1), 480, "cropStages=\(crop)")
            XCTAssertEqual(v6Call(v6, F: 4, L: 4, xfMs: 5).dim(1), 1920, "cropStages=\(crop)")
            XCTAssertEqual(v6Call(v6, F: 2, L: 6, xfMs: 5).dim(1), 960, "cropStages=\(crop)")
        }
    }

    /// A crossfade longer than one fresh chunk used to crash (broadcast (1,480) vs (1,720)).
    func testCrossfadeLongerThanFreshChunkIsClamped() throws {
        let v6 = try MVCV6Vits48MLX(safetensorsURL: urls.v6, voiceName: "v")
        for i in 0 ..< 70 {
            let y = v6Call(v6, F: 1, L: 7, xfMs: 15)
            XCTAssertEqual(y.dim(1), 480, "step \(i)")
            XCTAssertTrue(y.asArray(Float.self).allSatisfy(\.isFinite))
        }
        // Geometry change with a longer stored tail than the new fade also stays in bounds.
        XCTAssertEqual(v6Call(v6, F: 2, L: 6, xfMs: 5).dim(1), 960)
        XCTAssertEqual(v6Call(v6, F: 1, L: 7, xfMs: 15).dim(1), 480)
    }

    // MARK: - E3d head resolution

    /// A missing head resolves to the largest available head below the request, and the frame delay is
    /// taken from the RESOLVED head (so a request equals an explicit request for the resolved head).
    func testHeadFallbackUsesResolvedDelay() throws {
        let alt = try SyntheticFixtures.make(rmvpeHeads: [0, 40], contentHeads: [20, 40])
        defer { try? FileManager.default.removeItem(at: alt.dir) }
        let rmvpe = try RMVPEStudentMLX(safetensorsURL: alt.rmvpe)
        let content = try ContentStudentMLX(safetensorsURL: alt.content)
        XCTAssertEqual(rmvpe.resolvedLookaheadMs(atMost: 20), 0)
        XCTAssertEqual(rmvpe.resolvedLookaheadMs(atMost: 40), 40)
        XCTAssertEqual(content.resolvedLookaheadMs(atMost: 30), 20)
        XCTAssertEqual(content.resolvedLookaheadMs(atMost: 10), 20, "below every head -> smallest head")

        let pcm = SyntheticFixtures.speechLike(seconds: 0.5)
        let mel = CausalLogMelMLX().forward(MLXArray(pcm, [1, pcm.count]))
        func streamHz(_ ms: Int) -> [Float] {
            var st = rmvpe.initState()
            var out: [Float] = []
            for t in stride(from: 0, to: mel.dim(1), by: 2) {
                let (hz, _, _) = rmvpe.stepFromMel(mel[0..., t ..< min(mel.dim(1), t + 2), 0...], state: &st, lookaheadMs: ms)
                out += hz.asArray(Float.self)
            }
            return out + rmvpe.flush(state: &st, lookaheadMs: ms).0.asArray(Float.self)
        }
        XCTAssertEqual(streamHz(20), streamHz(0), "20 ms request must run the 0 ms head with 0 delay")
        XCTAssertEqual(rmvpe.forwardFromMel(mel, lookaheadMs: 20).0.asArray(Float.self),
                       rmvpe.forwardFromMel(mel, lookaheadMs: 0).0.asArray(Float.self))
        XCTAssertEqual(content.forwardFromMel(mel, lookaheadMs: 30).asType(.float32).asArray(Float.self),
                       content.forwardFromMel(mel, lookaheadMs: 20).asType(.float32).asArray(Float.self))
    }
}
