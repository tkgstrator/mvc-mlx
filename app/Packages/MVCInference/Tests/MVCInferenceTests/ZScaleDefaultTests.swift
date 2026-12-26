import Foundation
import MLX
import MVCInference
import XCTest

/// Per-instance latent noise scale (`z_p = m + exp(logs) * n * zScale`) of `MVCV6Vits48MLX`.
/// The app default (`defaultZScale` = 0.35) differs from the training / Python reference value
/// (`referenceZScale` = 0.66666); see docs/EXPERIMENTS.md.
final class ZScaleDefaultTests: XCTestCase {
    private var urls: SyntheticFixtures.URLs!

    override func setUpWithError() throws {
        urls = try SyntheticFixtures.make()
    }

    override func tearDownWithError() throws {
        if let urls { try? FileManager.default.removeItem(at: urls.dir) }
    }

    // MARK: - Synthetic weights (no external files)

    private struct Inputs {
        let ph: [Float]
        let f0: [Float]
        let uv: [Float]
    }

    private static func inputs(frames n: Int) -> Inputs {
        Inputs(
            ph: (0 ..< (n * MVCConstants.contentDim)).map { Float(($0 % 97) - 48) * 0.002 },
            f0: (0 ..< n).map { 200 + Float($0 % 11) * 3 },
            uv: [Float](repeating: 1, count: n),
        )
    }

    private static func floats(_ y: MLXArray) -> [Float] {
        eval(y)
        return y.asType(.float32).asArray(Float.self)
    }

    /// Streams `steps` chunks of F + L frames (past the 600 ms history, i.e. through the compiled graph).
    private static func stream(_ v6: MVCV6Vits48MLX, steps: Int, F: Int = 2, L: Int = 6) -> [[Float]] {
        let x = inputs(frames: F + L)
        return (0 ..< steps).map { _ in
            floats(v6.step(phChunk: x.ph, f0Chunk: x.f0, uvChunk: x.uv, lookaheadFrames: L))
        }
    }

    private static func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
        precondition(a.count == b.count)
        return zip(a, b).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
    }

    func testDefaultZScaleIsInferenceDefault() throws {
        XCTAssertEqual(MVCV6Vits48MLX.defaultZScale, 0.35)
        XCTAssertEqual(MVCV6Vits48MLX.referenceZScale, 0.66666)
        let v6 = try MVCV6Vits48MLX(safetensorsURL: urls.v6, voiceName: "v")
        XCTAssertEqual(v6.zScale, MVCV6Vits48MLX.defaultZScale)
        let ref = try MVCV6Vits48MLX(safetensorsURL: urls.v6, voiceName: "v", zScale: MVCV6Vits48MLX.referenceZScale)
        XCTAssertEqual(ref.zScale, MVCV6Vits48MLX.referenceZScale)
    }

    func testZScaleChangesOutputAndReferenceIsDeterministic() throws {
        let x = Self.inputs(frames: 24)
        let def = try MVCV6Vits48MLX(safetensorsURL: urls.v6, voiceName: "v")
        let refA = try MVCV6Vits48MLX(safetensorsURL: urls.v6, voiceName: "v", zScale: MVCV6Vits48MLX.referenceZScale)
        let refB = try MVCV6Vits48MLX(safetensorsURL: urls.v6, voiceName: "v", zScale: MVCV6Vits48MLX.referenceZScale)

        let yDef = Self.floats(def.forward(ph: x.ph, f0: x.f0, uv: x.uv))
        let yA = Self.floats(refA.forward(ph: x.ph, f0: x.f0, uv: x.uv))
        let yA2 = Self.floats(refA.forward(ph: x.ph, f0: x.f0, uv: x.uv))
        let yB = Self.floats(refB.forward(ph: x.ph, f0: x.f0, uv: x.uv))
        XCTAssertTrue(yDef.allSatisfy(\.isFinite) && yA.allSatisfy(\.isFinite))
        XCTAssertEqual(yA, yA2, "reference zScale offline forward must be deterministic")
        XCTAssertEqual(yA, yB, "two reference-zScale instances must agree")
        let offDiff = Self.maxAbsDiff(yDef, yA)
        print("  [zScale] synthetic offline max|diff| default vs reference = \(offDiff)")
        XCTAssertGreaterThan(offDiff, 1e-5, "zScale must affect the offline output")
    }

    /// Compiled steady-state graphs are per instance: interleaving two instances with different zScale must give
    /// exactly what each instance produces on its own (no cross-instance compile-cache sharing).
    func testCompiledStreamingUsesInstanceZScale() throws {
        let steps = 70 // > pastFrames / F = 30 -> compiled path for the last ~40 steps
        let soloDef = try Self.stream(MVCV6Vits48MLX(safetensorsURL: urls.v6, voiceName: "v"), steps: steps)
        let soloRef = try Self.stream(
            MVCV6Vits48MLX(safetensorsURL: urls.v6, voiceName: "v", zScale: MVCV6Vits48MLX.referenceZScale), steps: steps,
        )

        let def = try MVCV6Vits48MLX(safetensorsURL: urls.v6, voiceName: "v")
        let ref = try MVCV6Vits48MLX(safetensorsURL: urls.v6, voiceName: "v", zScale: MVCV6Vits48MLX.referenceZScale)
        var maxDefRef: Float = 0
        for i in 0 ..< steps {
            let a = Self.stream(def, steps: 1)[0]
            let b = Self.stream(ref, steps: 1)[0]
            XCTAssertEqual(a, soloDef[i], "default instance step \(i)")
            XCTAssertEqual(b, soloRef[i], "reference instance step \(i)")
            maxDefRef = max(maxDefRef, Self.maxAbsDiff(a, b))
        }
        print("  [zScale] synthetic streaming max|diff| default vs reference = \(maxDefRef)")
        XCTAssertGreaterThan(maxDefRef, 1e-5, "zScale must affect the compiled streaming output")
    }

    // MARK: - Real shipped weights (local only, read-only)

    /// `defaultZScale` on the shipped hybrid voice must reproduce the Stage 0 `mvc_v6_hybrid_z035` variant
    /// (logs bias shifted by ln(0.35 / 0.66666)) run at `referenceZScale`, i.e. what was listened to and scored.
    func testDefaultZScaleMatchesStage0BiasShiftedVariant() throws {
        let env = ProcessInfo.processInfo.environment
        let w = URL(fileURLWithPath: env["MVC_S0_WEIGHTS"] ?? "/tmp/mvc-swift-weights")
        let variants = URL(fileURLWithPath: env["MVC_S0_VARIANTS"] ?? "/tmp/mvc-train/weights_s0")
        let hybrid = w.appendingPathComponent("mvc_v6_hybrid_zhezhi_48k.safetensors")
        let z035 = variants.appendingPathComponent("mvc_v6_hybrid_z035.safetensors")
        let golden = w.appendingPathComponent("golden_ref.safetensors")
        for u in [hybrid, z035, golden] where !FileManager.default.fileExists(atPath: u.path) {
            throw XCTSkip("missing local fixture \(u.path)")
        }

        let g = try MLX.loadArrays(url: golden)
        let ph = try XCTUnwrap(g["ph"]?.asType(.float32).asArray(Float.self))
        let hz = try XCTUnwrap(g["hz"]?.asType(.float32).asArray(Float.self))
        let uv = try XCTUnwrap(g["uv"]?.asType(.float32).asArray(Float.self))

        let vDef = try MVCV6Vits48MLX(safetensorsURL: hybrid, voiceName: "hybrid")
        let vVar = try MVCV6Vits48MLX(safetensorsURL: z035, voiceName: "z035", zScale: MVCV6Vits48MLX.referenceZScale)
        let vOld = try MVCV6Vits48MLX(safetensorsURL: hybrid, voiceName: "hybrid", zScale: MVCV6Vits48MLX.referenceZScale)

        let yDef = Self.floats(vDef.forward(ph: ph, f0: hz, uv: uv))
        let yVar = Self.floats(vVar.forward(ph: ph, f0: hz, uv: uv))
        let yOld = Self.floats(vOld.forward(ph: ph, f0: hz, uv: uv))
        let offDiff = Self.maxAbsDiff(yDef, yVar)
        let offVsOld = Self.maxAbsDiff(yDef, yOld)

        // Streaming over the golden clip, looped to reach the compiled steady state (> 600 ms history).
        let dim = MVCConstants.contentDim
        let T = hz.count
        let (F, L) = (2, 6)
        var sDef: [Float] = []
        var sVar: [Float] = []
        var pos = 0
        for _ in 0 ..< 60 {
            if pos + F + L > T { pos = 0 }
            let p = Array(ph[(pos * dim) ..< ((pos + F + L) * dim)])
            let f = Array(hz[pos ..< (pos + F + L)])
            let u = Array(uv[pos ..< (pos + F + L)])
            sDef += Self.floats(vDef.step(phChunk: p, f0Chunk: f, uvChunk: u, lookaheadFrames: L))
            sVar += Self.floats(vVar.step(phChunk: p, f0Chunk: f, uvChunk: u, lookaheadFrames: L))
            pos += F
        }
        let streamDiff = Self.maxAbsDiff(sDef, sVar)
        print(String(
            format: "  [zScale] real hybrid: default(0.35) vs z035 variant@0.66666 max|diff| offline=%.3e stream=%.3e; "
                + "default vs reference zScale offline max|diff|=%.3e",
            offDiff, streamDiff, offVsOld,
        ))
        XCTAssertLessThan(offDiff, 2e-3)
        XCTAssertLessThan(streamDiff, 2e-3)
        XCTAssertGreaterThan(offVsOld, 10 * max(offDiff, 1e-6), "default must differ from the old 0.66666 output")
    }
}
