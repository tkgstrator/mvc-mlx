import Foundation
import MLX
import MVCInference

/// Deterministic synthetic weights with NON-ZERO frontend / encoder / flow parameters, so that feature
/// misalignment, head selection and lookahead changes are observable in CI without real weights.
enum SyntheticFixtures {
    struct URLs {
        let dir: URL
        let content: URL
        let rmvpe: URL
        let v6: URL
    }

    /// Counter-based SplitMix64 -> uniform [-1, 1).
    struct RNG {
        var state: UInt64
        init(_ seed: UInt64) { state = seed &* 0x9E37_79B9_7F4A_7C15 &+ 0x1234_5678 }
        mutating func next() -> Float {
            state = state &+ 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            z ^= z >> 31
            return Float(Double(z >> 11) * (2.0 / 9_007_199_254_740_992.0) - 1.0)
        }
    }

    static func rnd(_ shape: [Int], _ scale: Float, _ rng: inout RNG, dtype: DType = .float16) -> MLXArray {
        let n = shape.reduce(1, *)
        var buf = [Float](repeating: 0, count: n)
        for i in 0 ..< n { buf[i] = rng.next() * scale }
        return MLXArray(buf, shape).asType(dtype)
    }

    static func ones(_ n: Int, _ dtype: DType = .float16) -> MLXArray { MLXArray.ones([n], dtype: dtype) }
    static func zeros(_ shape: [Int], _ dtype: DType = .float16) -> MLXArray { MLXArray.zeros(shape, dtype: dtype) }

    /// Writes the three synthetic bundles into a fresh temp directory.
    static func make(rmvpeHeads: [Int] = [20], contentHeads: [Int] = [20, 40]) throws -> URLs {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("mvc-synth-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let urls = URLs(
            dir: dir,
            content: dir.appendingPathComponent("content.safetensors"),
            rmvpe: dir.appendingPathComponent("rmvpe.safetensors"),
            v6: dir.appendingPathComponent("v6.safetensors"),
        )
        try MLX.save(arrays: rmvpe(heads: rmvpeHeads), url: urls.rmvpe)
        try MLX.save(arrays: content(heads: contentHeads), url: urls.content)
        try MLX.save(arrays: v6(), url: urls.v6)
        return urls
    }

    static func rmvpe(heads: [Int]) -> [String: MLXArray] {
        var g = RNG(11)
        let w = 64
        var t: [String: MLXArray] = [
            "meta.width": MLXArray([Int32(w)]),
            "meta.blocks": MLXArray([Int32(1)]),
            "meta.kernel": MLXArray([Int32(5)]),
            "meta.dilations": MLXArray([Int32(1)]),
            "meta.lookaheads_ms": MLXArray(heads.map { Int32($0) }),
            "stem.wt": rnd([128, w], 0.2, &g), "stem.b": rnd([w], 0.1, &g),
            "stem_norm.w": ones(w), "stem_norm.b": zeros([w]),
            "b0.dw.w": rnd([5, w], 0.3, &g), "b0.dw.b": zeros([w]),
            "b0.norm.w": ones(w), "b0.norm.b": zeros([w]),
            "b0.pw1.wt": rnd([w, w * 2], 0.1, &g), "b0.pw1.b": zeros([w * 2]),
            "b0.pw2.wt": rnd([w * 2, w], 0.1, &g), "b0.pw2.b": zeros([w]),
            "b0.gamma": ones(w),
        ]
        for j in heads.indices {
            t["h\(j).norm.w"] = ones(w)
            t["h\(j).norm.b"] = zeros([w])
            t["h\(j).fc1.wt"] = rnd([w, w], 0.15, &g)
            t["h\(j).fc1.b"] = zeros([w])
            t["h\(j).fc2.wt"] = rnd([w, 361], 0.05, &g)
            // Voiced, pitch bins around ~260 Hz with input-dependent jitter from the random weights.
            var fc2b = [Float](repeating: -2.0, count: 361)
            fc2b[180] = 4.0
            fc2b[179] = 3.0
            fc2b[181] = 3.0
            fc2b[360] = 3.0
            t["h\(j).fc2.b"] = MLXArray(fc2b).asType(.float16)
        }
        return t
    }

    static func content(heads: [Int]) -> [String: MLXArray] {
        var g = RNG(23)
        let d = 64
        var t: [String: MLXArray] = [
            "meta.dim": MLXArray([Int32(d)]),
            "meta.blocks": MLXArray([Int32(1)]),
            "meta.heads": MLXArray([Int32(2)]),
            "meta.window": MLXArray([Int32(16)]),
            "meta.pos_kernel": MLXArray([Int32(7)]),
            "meta.n_mels": MLXArray([Int32(128)]),
            "meta.stem_conv2d": MLXArray([Int32(0)]),
            "meta.lookaheads_ms": MLXArray(heads.map { Int32($0) }),
            "stem.wt": rnd([128, d], 0.2, &g), "stem.b": rnd([d], 0.1, &g),
            "stem_norm.w": ones(d), "stem_norm.b": zeros([d]),
            "b0.norm_pos.w": ones(d), "b0.norm_pos.b": zeros([d]),
            "b0.pos.w": rnd([7, d], 0.2, &g), "b0.pos.b": zeros([d]),
            "b0.norm_attn.w": ones(d), "b0.norm_attn.b": zeros([d]),
            "b0.qkv.wt": rnd([d, d * 3], 0.15, &g), "b0.qkv.b": zeros([d * 3]),
            "b0.proj.wt": rnd([d, d], 0.1, &g), "b0.proj.b": zeros([d]),
            "b0.gamma_attn": ones(d),
            "b0.norm_ffn.w": ones(d), "b0.norm_ffn.b": zeros([d]),
            "b0.fc1.wt": rnd([d, d * 2], 0.1, &g), "b0.fc1.b": zeros([d * 2]),
            "b0.fc2.wt": rnd([d * 2, d], 0.1, &g), "b0.fc2.b": zeros([d]),
            "b0.gamma_ffn": ones(d),
        ]
        for j in heads.indices {
            t["h\(j).norm.w"] = ones(d)
            t["h\(j).norm.b"] = zeros([d])
            t["h\(j).fc.wt"] = rnd([d, 768], 0.1, &g)
            t["h\(j).fc.b"] = zeros([768])
        }
        return t
    }

    static func v6() -> [String: MLXArray] {
        var g = RNG(37)
        let f32 = DType.float32
        var t: [String: MLXArray] = [
            "meta.sr": MLXArray([Int32(48000)]),
            "meta.hop": MLXArray([Int32(480)]),
            "meta.mrf_modes": MLXArray([Int32(2), Int32(1), Int32(0), Int32(0)]),
            "front.emb_w": rnd([768, 192], 0.05, &g, dtype: f32),
            "front.emb_b": zeros([192], f32),
            "front.pitch_emb": rnd([256, 192], 0.1, &g, dtype: f32),
            "front.proj_w": rnd([192, 384], 0.05, &g, dtype: f32),
            "front.proj_b": zeros([384], f32),
        ]
        for l in 0 ..< 6 {
            let p = "front.l\(l)."
            t[p + "qkv_w"] = rnd([192, 576], 0.05, &g, dtype: f32)
            t[p + "qkv_b"] = zeros([576], f32)
            t[p + "o_w"] = rnd([192, 192], 0.05, &g, dtype: f32)
            t[p + "o_b"] = zeros([192], f32)
            t[p + "rel_k"] = rnd([21, 96], 0.05, &g, dtype: f32)
            t[p + "rel_v"] = rnd([21, 96], 0.05, &g, dtype: f32)
            t[p + "ln1_g"] = ones(192, f32)
            t[p + "ln1_b"] = zeros([192], f32)
            t[p + "f1_w"] = rnd([576, 768], 0.03, &g, dtype: f32)
            t[p + "f1_b"] = zeros([768], f32)
            t[p + "f2_w"] = rnd([2304, 192], 0.02, &g, dtype: f32)
            t[p + "f2_b"] = zeros([192], f32)
            t[p + "ln2_g"] = ones(192, f32)
            t[p + "ln2_b"] = zeros([192], f32)
        }
        for fi in 0 ..< 4 {
            let p = "flow.f\(fi)."
            t[p + "pre_w"] = rnd([96, 192], 0.05, &g, dtype: f32)
            t[p + "pre_b"] = zeros([192], f32)
            t[p + "post_w"] = rnd([192, 96], 0.02, &g, dtype: f32)
            t[p + "post_b"] = zeros([96], f32)
            for li in 0 ..< 3 {
                t[p + "in_w.\(li)"] = rnd([960, 384], 0.02, &g, dtype: f32)
                t[p + "in_b.\(li)"] = zeros([384], f32)
                let rsOut = (li == 2) ? 192 : 384
                t[p + "rs_w.\(li)"] = rnd([192, rsOut], 0.05, &g, dtype: f32)
                t[p + "rs_b.\(li)"] = zeros([rsOut], f32)
            }
        }
        t["dec.pre_w"] = rnd([1344, 512], 0.03, &g)
        t["dec.pre_b"] = zeros([512])
        t["dec.post_w"] = rnd([1, 7, 32], 0.1, &g, dtype: f32)
        t["dec.src_lin"] = MLXArray([Float(1.0), Float(0.0)])
        let stageSpecs: [(ch: Int, inCh: Int, up: Int, nzIn: Int, mode: Int)] = [
            (256, 512, 12, 80, 2), (128, 256, 10, 8, 1), (64, 128, 2, 4, 0), (32, 64, 2, 0, 0),
        ]
        for (si, st) in stageSpecs.enumerated() {
            t["dec.s\(si).up_w"] = rnd([st.inCh, 2 * st.up * st.ch], 0.03, &g)
            t["dec.s\(si).up_b"] = zeros([st.ch])
            t["dec.s\(si).nz_w"] = st.nzIn > 0 ? rnd([st.nzIn, st.ch], 0.1, &g) : rnd([st.ch], 0.1, &g)
            t["dec.s\(si).nz_b"] = zeros([st.ch])
            if st.mode == 1 {
                for di in 0 ..< 3 {
                    t["dec.s\(si).mrf.d\(di).c1_w"] = zeros([3 * st.ch, 11, st.ch])
                    t["dec.s\(si).mrf.d\(di).c1_b"] = zeros([3 * st.ch])
                    t["dec.s\(si).mrf.d\(di).c2_w"] = zeros([3 * st.ch, 11, st.ch])
                    t["dec.s\(si).mrf.d\(di).c2_b"] = zeros([3 * st.ch])
                }
            } else {
                for (bi, k) in [3, 7, 11].enumerated() {
                    for di in 0 ..< 3 {
                        let shape = st.mode == 2 ? [k * st.ch, st.ch] : [st.ch, k, st.ch]
                        t["dec.s\(si).rb\(bi).d\(di).c1_w"] = zeros(shape)
                        t["dec.s\(si).rb\(bi).d\(di).c1_b"] = zeros([st.ch])
                        t["dec.s\(si).rb\(bi).d\(di).c2_w"] = zeros(shape)
                        t["dec.s\(si).rb\(bi).d\(di).c2_b"] = zeros([st.ch])
                    }
                }
            }
        }
        return t
    }

    /// Loads an engine on the synthetic bundles (no warmup).
    static func engine(_ urls: URLs) throws -> MVCEngine {
        let e = MVCEngine()
        try e.loadModels(contentURL: urls.content, rmvpeURL: urls.rmvpe, voiceURLs: ["v": urls.v6], defaultVoice: "v", warmup: false)
        return e
    }

    /// Voice-like synthetic 16 kHz test signal: gliding harmonic tone with a syllabic envelope.
    static func speechLike(seconds: Double, seed: UInt64 = 5) -> [Float] {
        let n = Int(seconds * 16000)
        var g = RNG(seed)
        var out = [Float](repeating: 0, count: n)
        var ph = 0.0
        for i in 0 ..< n {
            let t = Double(i) / 16000.0
            let f0 = 140.0 + 40.0 * sin(2 * Double.pi * 0.7 * t)
            ph += f0 / 16000.0
            let env = 0.55 + 0.45 * sin(2 * Double.pi * 3.1 * t)
            var s = 0.0
            for h in 1 ... 6 { s += sin(2 * Double.pi * Double(h) * ph) / Double(h) }
            out[i] = Float(0.15 * env * s) + 0.005 * g.next()
        }
        return out
    }
}
