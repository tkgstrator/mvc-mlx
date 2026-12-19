import Foundation
import MLX
import MLXFast

// MARK: - SplitMix64 + Box-Muller Counter-Based Deterministic Gaussian Noise

private let smGamma: UInt64 = 0x9E37_79B9_7F4A_7C15
private let smM1: UInt64 = 0xBF58_476D_1CE4_E5B9
private let smM2: UInt64 = 0x94D0_49BB_1331_11EB
private let streamZ: UInt64 = 1
private let streamHar: UInt64 = 2

@inline(__always)
private func splitMix64(_ x: UInt64) -> UInt64 {
    var z = x &+ smGamma
    z = (z ^ (z >> 30)) &* smM1
    z = (z ^ (z >> 27)) &* smM2
    return z ^ (z >> 31)
}

@inline(__always)
private func keyedGaussianSingle(salt: UInt64, counter: UInt64) -> Float {
    let i2 = counter &* 2
    let h1 = splitMix64(i2 ^ salt)
    let h2 = splitMix64((i2 &+ 1) ^ salt)
    let u1 = (Double(h1 >> 11) + 1.0) * (1.0 / 9_007_199_254_740_992.0)
    let u2 = Double(h2 >> 11) * (1.0 / 9_007_199_254_740_992.0)
    return Float(sqrt(-2.0 * log(u1)) * cos(2.0 * Double.pi * u2))
}

private func makeStreamSalt(seed: Int, stream: UInt64) -> UInt64 {
    let raw = (UInt64(bitPattern: Int64(seed)) & 0xFFFF_FFFF) | (stream << 40)
    return splitMix64(raw)
}

private func frameNoise(seed: Int, t0: Int, n: Int, ch: Int = 192) -> [Float] {
    let salt = makeStreamSalt(seed: seed, stream: streamZ)
    var out = [Float](repeating: 0, count: n * ch)
    for fi in 0..<n {
        let base = UInt64(t0 + fi) &* UInt64(ch)
        let row = fi * ch
        for c in 0..<ch {
            out[row + c] = keyedGaussianSingle(salt: salt, counter: base &+ UInt64(c))
        }
    }
    return out
}

private func sampleNoise(seed: Int, s0: Int, n: Int) -> [Float] {
    let salt = makeStreamSalt(seed: seed, stream: streamHar)
    var out = [Float](repeating: 0, count: n)
    for i in 0..<n {
        out[i] = keyedGaussianSingle(salt: salt, counter: UInt64(s0 + i))
    }
    return out
}

// MARK: - MVCV6Vits48MLX (48 kHz VITS Flow + 512ch NSF-HiFiGAN + ContPhase)

public final class MVCV6Vits48MLX {
    public static let sr48k = 48000
    public static let hop48k = 480
    public static let inter = 192
    public static let hidden = 192
    public static let nHeads = 2
    public static let nLayers = 6
    public static let encKernel = 3
    public static let window = 10
    public static let embDim = 768
    public static let flowKernel = 5
    public static let flowLayers = 3
    public static let nFlows = 4
    public static let ups = [12, 10, 2, 2]
    public static let noiseStrides = [40, 4, 2, 1]
    public static let rbKernels = [3, 7, 11]
    public static let rbDilations = [1, 3, 5]
    public static let lreluSlope: Float = 0.1
    public static let postSlope: Float = 0.01
    public static let sineAmp: Float = 0.1
    public static let noiseStd: Float = 0.003
    public static let zScale: Float = 0.66666
    public static let cropMarginOut: [Int: Int] = [1: 960, 2: 480, 3: 192]

    public struct VoiceWeights {
        public let p: [String: MLXArray]
        public let mrfModes: [Int] // 0=sep, 1=grouped, 2=i2c
        public let srcW: Float
        public let srcB: Float
        public let frontDType: DType
        public let decDType: DType
        public let sortedKeys: [String]
        public let flatArrays: [MLXArray]
    }

    /// Cache key for the compiled steady-state graph. Must cover EVERY value captured by the compiled
    /// closure (output/tail slice bounds and baked dtypes included), otherwise a cached graph built for a
    /// different geometry is silently reused.
    private struct StepKey: Hashable {
        let totalFrames: Int
        let skipH: Int
        let cropA: Int
        let cropB: Int
        let outLo: Int
        let outHi: Int
        let tailHi: Int
        let mrfModes: [Int]
        let frontDType: DType
        let decDType: DType
        let sortedKeys: [String]
    }

    private var voicesMap: [String: VoiceWeights] = [:]
    public private(set) var activeVoice: String
    private var weights: VoiceWeights
    private var relTableCache: [Int: (MLXArray, MLXArray, MLXArray, MLXArray)] = [:]
    private var compiledStepFns: [StepKey: ([MLXArray]) -> [MLXArray]] = [:]
    private var xwCache: [Int: MLXArray] = [:]

    public let pastFrames: Int
    public let decLeftFrames: Int
    public let noiseSeed: Int
    public let cropStages: Bool

    // Streaming ContPhase state
    private var histPh: [Float] = []
    private var histF0: [Float] = []
    private var histZn: [Float] = []
    private var histHar: [Float] = []
    private var histCount: Int = 0
    private var phase: Double = 0.0
    private var frameIdx: Int = 0
    private var prevTail: MLXArray?

    public init(
        safetensorsURL: URL,
        voiceName: String = "default",
        pastMs: Double = 600.0,
        decLeftFrames: Int = 8,
        noiseSeed: Int = 1234,
        cropStages: Bool = true
    ) throws {
        let w = try Self.loadWeights(url: safetensorsURL)
        self.weights = w
        self.activeVoice = voiceName
        self.voicesMap[voiceName] = w
        self.pastFrames = max(0, Int((pastMs / 10.0).rounded()))
        self.decLeftFrames = max(0, decLeftFrames)
        self.noiseSeed = noiseSeed
        self.cropStages = cropStages
        reset()
    }

    public static func loadWeights(url: URL, baseURL: URL? = nil) throws -> VoiceWeights {
        var p = try MLX.loadArrays(url: url)
        if let rankArr = p["meta.lora_rank"], let alphaArr = p["meta.lora_alpha"] {
            // Standalone lightweight LoRA adapter (~3-6 MB) -> merge onto base weights in < 5 ms!
            guard let baseURL else {
                throw NSError(domain: "MVCInference", code: 12, userInfo: [NSLocalizedDescriptionKey: "LoRA adapter requires a base MVC v6 .safetensors model (mvc_v6_base_48k.safetensors)"])
            }
            let r = Float(rankArr.asType(.float32).item(Float.self))
            let alpha = alphaArr.asType(.float32).item(Float.self)
            let scale = alpha / max(1.0, r)
            var baseP = try MLX.loadArrays(url: baseURL)
            for (k, vA) in p where k.hasPrefix("lora.") && k.hasSuffix(".A") {
                let targetKey = String(k.dropFirst("lora.".count).dropLast(".A".count))
                let bKey = "lora.\(targetKey).B"
                guard let vB = p[bKey], let baseW = baseP[targetKey] else { continue }
                let origDT = baseW.dtype
                let merged = (baseW.asType(.float32) + matmul(vA.asType(.float32), vB.asType(.float32)) * scale).asType(origDT)
                baseP[targetKey] = merged
            }
            p = baseP
        }
        guard let srcArr = p["dec.src_lin"], let modesArr = p["meta.mrf_modes"] else {
            throw NSError(domain: "MVCInference", code: 10, userInfo: [NSLocalizedDescriptionKey: "Invalid MVC v6 safetensors bundle: missing dec.src_lin or meta.mrf_modes"])
        }
        let srcVals = srcArr.asType(.float32).asArray(Float.self)
        let mrfModes = modesArr.asType(.int32).asArray(Int32.self).map { Int($0) }
        let frontDT = p["front.emb_w"]?.dtype ?? .float32
        let decDT = p["dec.pre_w"]?.dtype ?? .float16
        let sortedKeys = p.keys.filter { !$0.hasPrefix("meta.") && $0 != "dec.src_lin" }.sorted()
        let flatArrays = sortedKeys.map { p[$0]! }
        eval(flatArrays)
        return VoiceWeights(
            p: p,
            mrfModes: mrfModes,
            srcW: srcVals[0],
            srcB: srcVals[1],
            frontDType: frontDT,
            decDType: decDT,
            sortedKeys: sortedKeys,
            flatArrays: flatArrays
        )
    }

    public var voices: [String] { voicesMap.keys.sorted() }

    public func preloadVoice(name: String, url: URL, baseURL: URL? = nil) throws {
        voicesMap[name] = try Self.loadWeights(url: url, baseURL: baseURL)
    }

    public func switchVoice(name: String) throws {
        guard let w = voicesMap[name] else {
            throw NSError(domain: "MVCInference", code: 11, userInfo: [NSLocalizedDescriptionKey: "Unknown voice '\(name)'"])
        }
        self.weights = w
        self.activeVoice = name
    }

    public func reset() {
        histPh.removeAll(keepingCapacity: true)
        histF0.removeAll(keepingCapacity: true)
        histZn.removeAll(keepingCapacity: true)
        histHar.removeAll(keepingCapacity: true)
        histCount = 0
        phase = 0.0
        frameIdx = 0
        prevTail = nil
    }

    // MARK: - Pitch & Harmonic Source Helpers

    public static func rvcF0(f0: [Float], uv: [Float]) -> [Float] {
        let n = min(f0.count, uv.count)
        var out = [Float](repeating: 0, count: n)
        for i in 0..<n {
            let v = f0[i].isFinite ? f0[i] : 0
            out[i] = uv[i] > 0.5 ? min(max(v, 50.0), 1100.0) : 0.0
        }
        return out
    }

    public static func f0ToCoarse(_ f0RVC: [Float]) -> [Int32] {
        let mn = Float(1127.0 * log(1.0 + 50.0 / 700.0))
        let mxv = Float(1127.0 * log(1.0 + 1100.0 / 700.0))
        let scale = Float(254.0) / (mxv - mn)
        return f0RVC.map { f0 in
            var f0Mel = Float(1127.0) * log1p(f0 / Float(700.0))
            if f0Mel > 0 {
                f0Mel = (f0Mel - mn) * scale + Float(1.0)
            }
            let clamped = min(max(f0Mel, 1.0), 255.0)
            return Int32(clamped.rounded(.toNearestOrEven))
        }
    }

    private func harSourceTorchlike(_ f0RVC: [Float], noise: [Float]) -> [Float] {
        let T = f0RVC.count
        let hop = Self.hop48k
        let sr = Float(Self.sr48k)
        var cumOffsets = [Float](repeating: 0, count: T)
        if T > 1 {
            var acc: Double = 0.0
            for t in 0..<(T - 1) {
                let lastInc = (f0RVC[t] / sr) * Float(hop)
                let rem = fmodf(lastInc + 0.5, 1.0) - 0.5
                acc += Double(rem)
                cumOffsets[t + 1] = fmodf(Float(acc), 1.0)
            }
        }
        var out = [Float](repeating: 0, count: T * hop)
        let twoPi = Float(2.0 * Double.pi)
        let linW = weights.srcW
        let linB = weights.srcB
        for t in 0..<T {
            let f0 = f0RVC[t]
            let step = f0 / sr
            let off = cumOffsets[t]
            let voiced: Float = f0 > 0 ? 1.0 : 0.0
            let amp: Float = voiced * Self.noiseStd + (1.0 - voiced) * (Self.sineAmp / 3.0)
            let base = t * hop
            for k in 0..<hop {
                let ph = step * Float(k + 1) + off
                let sine = sinf(twoPi * ph) * Self.sineAmp
                let s = sine * voiced + amp * noise[base + k]
                out[base + k] = tanhf(s * linW + linB)
            }
        }
        return out
    }

    private func harSourceContPhase(_ f0RVC: [Float], noise: [Float], phase0: Double, commitSamples: Int) -> ([Float], Double) {
        let T = f0RVC.count
        let hop = Self.hop48k
        let sr = Double(Self.sr48k)
        let total = T * hop
        var out = [Float](repeating: 0, count: total)
        var acc = phase0
        var phaseEnd = phase0.truncatingRemainder(dividingBy: 1.0)
        if phaseEnd < 0 { phaseEnd += 1.0 }
        let twoPi = 2.0 * Double.pi
        let linW = weights.srcW
        let linB = weights.srcB
        var idx = 0
        for t in 0..<T {
            let f0 = f0RVC[t]
            let inc = Double(f0) / sr
            let voiced: Float = f0 > 0 ? 1.0 : 0.0
            let amp: Float = voiced * Self.noiseStd + (1.0 - voiced) * (Self.sineAmp / 3.0)
            for _ in 0..<hop {
                acc += inc
                var modPhase = acc.truncatingRemainder(dividingBy: 1.0)
                if modPhase < 0 { modPhase += 1.0 }
                if idx == commitSamples - 1 {
                    phaseEnd = modPhase
                }
                let sine = Float(sin(twoPi * modPhase)) * Self.sineAmp
                let s = sine * voiced + amp * noise[idx]
                out[idx] = tanhf(s * linW + linB)
                idx += 1
            }
        }
        return (out, phaseEnd)
    }

    // MARK: - MLX Graph Operations

    @inline(__always)
    private func lrelu(_ x: MLXArray, _ slope: Float) -> MLXArray {
        maximum(x, x * slope)
    }

    private func convI2C(_ x: MLXArray, _ wm: MLXArray, _ b: MLXArray, k: Int, pad: Int, dil: Int = 1, differentiable: Bool = false) -> MLXArray {
        if k == 1 {
            return addMM(b, x, wm)
        }
        let B = x.dim(0), T = x.dim(1), C = x.dim(2)
        let xp = padded(x, widths: [.init(0), .init((pad, pad)), .init(0)])
        if differentiable {
            var slices: [MLXArray] = []
            slices.reserveCapacity(k)
            for i in 0..<k {
                let lo = i * dil
                slices.append(xp[0..., lo..<(lo + T), 0...])
            }
            let cols = concatenated(slices, axis: -1)
            return addMM(b, cols, wm)
        }
        let tp = T + 2 * pad
        let cols = asStrided(xp, [B, T, k, C], strides: [tp * C, C, C * dil, 1]).reshaped([B, T, k * C])
        return addMM(b, cols, wm)
    }

    private func relTables(_ T: Int) -> (MLXArray, MLXArray, MLXArray, MLXArray) {
        if let cached = relTableCache[T] { return cached }
        let W = Self.window
        let R = 2 * W + 1
        var kIdx = [Int32](repeating: 0, count: T * T)
        var kOk = [Bool](repeating: false, count: T * T)
        for i in 0..<T {
            for j in 0..<T {
                let rel = j - i
                kIdx[i * T + j] = Int32(min(max(rel + W, 0), 2 * W))
                kOk[i * T + j] = abs(rel) <= W
            }
        }
        var vCol = [Int32](repeating: 0, count: T * R)
        var vOk = [Bool](repeating: false, count: T * R)
        for i in 0..<T {
            for r in 0..<R {
                let c = i + r - W
                vCol[i * R + r] = Int32(min(max(c, 0), T - 1))
                vOk[i * R + r] = (c >= 0 && c < T)
            }
        }
        let tables = (
            MLXArray(kIdx, [1, 1, T, T]),
            MLXArray(kOk, [1, 1, T, T]),
            MLXArray(vCol, [1, 1, T, R]),
            MLXArray(vOk, [1, 1, T, R])
        )
        eval(tables.0, tables.1, tables.2, tables.3)
        relTableCache[T] = tables
        return tables
    }

    private func encP(_ ph: MLXArray, _ pitch: MLXArray, p: [String: MLXArray], dt: DType, differentiable: Bool = false) -> (MLXArray, MLXArray) {
        var x = addMM(p["front.emb_b"]!, ph.asType(dt), p["front.emb_w"]!) + p["front.pitch_emb"]![pitch]
        x = lrelu(x * Float(sqrt(Double(Self.hidden))), Self.lreluSlope)
        let B = x.dim(0), T = x.dim(1)
        let H = Self.nHeads
        let kc = Self.hidden / H
        let (kIdx, kOk, vCol, vOk) = relTables(T)
        let scale = Float(1.0 / sqrt(Double(kc)))
        let R = 2 * Self.window + 1

        for i in 0..<Self.nLayers {
            let lp = "front.l\(i)."
            let qkv = addMM(p[lp + "qkv_b"]!, x, p[lp + "qkv_w"]!)
            let q = qkv[0..., 0..., 0..<Self.hidden].reshaped([B, T, H, kc]).transposed(0, 2, 1, 3) * scale
            let k = qkv[0..., 0..., Self.hidden..<(2 * Self.hidden)].reshaped([B, T, H, kc]).transposed(0, 2, 1, 3)
            let v = qkv[0..., 0..., (2 * Self.hidden)..<(3 * Self.hidden)].reshaped([B, T, H, kc]).transposed(0, 2, 1, 3)

            var scores = matmul(q, k.transposed(0, 1, 3, 2)).asType(.float32)
            let rkRaw = matmul(q, p[lp + "rel_k"]!.transposed()).asType(.float32) // [B, H, T, 21]
            let rk = takeAlong(rkRaw, broadcast(kIdx, to: scores.shape), axis: -1)
            scores = scores + which(kOk, rk, MLXArray(Float(0.0)))
            let pa = softmax(scores, axis: -1)

            var out = matmul(pa.asType(dt), v).asType(.float32)
            let prRaw = takeAlong(pa, broadcast(vCol, to: [B, H, T, R]), axis: -1)
            let pr = which(vOk, prRaw, MLXArray(Float(0.0)))
            out = out + matmul(pr.asType(dt), p[lp + "rel_v"]!).asType(.float32)

            let oFlat = out.asType(dt).transposed(0, 2, 1, 3).reshaped([B, T, Self.hidden])
            let y = addMM(p[lp + "o_b"]!, oFlat, p[lp + "o_w"]!)
            x = MLXFast.layerNorm(
                (x + y).asType(.float32),
                weight: p[lp + "ln1_g"]!.asType(.float32),
                bias: p[lp + "ln1_b"]!.asType(.float32),
                eps: 1e-5
            ).asType(dt)

            var h = maximum(convI2C(x, p[lp + "f1_w"]!, p[lp + "f1_b"]!, k: Self.encKernel, pad: Self.encKernel / 2, differentiable: differentiable), MLXArray(Float(0.0)))
            h = convI2C(h, p[lp + "f2_w"]!, p[lp + "f2_b"]!, k: Self.encKernel, pad: Self.encKernel / 2, differentiable: differentiable)
            x = MLXFast.layerNorm(
                (x + h).asType(.float32),
                weight: p[lp + "ln2_g"]!.asType(.float32),
                bias: p[lp + "ln2_b"]!.asType(.float32),
                eps: 1e-5
            ).asType(dt)
        }
        let stats = addMM(p["front.proj_b"]!, x, p["front.proj_w"]!).asType(.float32)
        return (stats[0..., 0..., 0..<Self.inter], stats[0..., 0..., Self.inter..<(2 * Self.inter)])
    }

    private func flowReverse(_ z: MLXArray, p: [String: MLXArray], dt: DType, differentiable: Bool = false) -> MLXArray {
        let half = Self.inter / 2
        let x = z.asType(dt)
        var halves = [x[0..., 0..., 0..<half], x[0..., 0..., half..<Self.inter]]

        for n in 0..<Self.nFlows {
            let fp = "flow.f\(n)."
            let src = (n % 2 == 0) ? 1 : 0
            let dst = 1 - src
            var h = addMM(p[fp + "pre_b"]!, halves[src], p[fp + "pre_w"]!)
            var out: MLXArray?
            for i in 0..<Self.flowLayers {
                let xin = convI2C(h, p[fp + "in_w.\(i)"]!, p[fp + "in_b.\(i)"]!, k: Self.flowKernel, pad: Self.flowKernel / 2, differentiable: differentiable)
                let acts = MLX.tanh(xin[0..., 0..., 0..<Self.hidden]) * sigmoid(xin[0..., 0..., Self.hidden..<(2 * Self.hidden)])
                let rs = addMM(p[fp + "rs_b.\(i)"]!, acts, p[fp + "rs_w.\(i)"]!)
                let skip: MLXArray
                if i < Self.flowLayers - 1 {
                    h = h + rs[0..., 0..., 0..<Self.hidden]
                    skip = rs[0..., 0..., Self.hidden..<(2 * Self.hidden)]
                } else {
                    skip = rs
                }
                out = (out == nil) ? skip : (out! + skip)
            }
            halves[dst] = halves[dst] - addMM(p[fp + "post_b"]!, out!, p[fp + "post_w"]!)
        }
        return concatenated(halves, axis: -1).asType(.float32)
    }

    private func convTransposePoly(_ x: MLXArray, _ w: MLXArray, _ b: MLXArray, u: Int) -> MLXArray {
        let B = x.dim(0), T = x.dim(1)
        let cout = b.dim(0)
        let a = matmul(x, w).reshaped([B, T, 2, u, cout])
        let z = MLXArray.zeros([B, 1, u, cout], dtype: a.dtype)
        let y0 = concatenated([a[0..., 0..., 0, 0..., 0...], z], axis: 1)
        let y1 = concatenated([z, a[0..., 0..., 1, 0..., 0...]], axis: 1)
        let y = (y0 + y1).reshaped([B, (T + 1) * u, cout])
        let pad = u / 2
        return y[0..., pad..<(pad + T * u), 0...] + b
    }

    private func noiseConv(_ harPad: MLXArray, off: Int, len: Int, stride s: Int, _ w: MLXArray, _ b: MLXArray) -> MLXArray {
        if s == 1 {
            return harPad[0..., off..<(off + len)].expandedDimensions(axis: -1) * w + b
        }
        let seg = harPad[0..., (off * s)..<((off + len) * s + s)].reshaped([harPad.dim(0), len + 1, s])
        let win = concatenated([seg[0..., 0..<len, 0...], seg[0..., 1..<(len + 1), 0...]], axis: -1) // [B, L, 2s]
        return addMM(b, win, w)
    }

    private func mrfStage(_ si: Int, _ x: MLXArray, p: [String: MLXArray], mrfModes: [Int], differentiable: Bool = false) -> MLXArray {
        let mode = mrfModes[si]
        let nb = Self.rbKernels.count
        let sp = "dec.s\(si)."
        if mode == 1 {
            // Grouped conv1d (all 3 branches fused)
            let kh = (Self.rbKernels.max() ?? 11) / 2
            var xr = concatenated(Array(repeating: x, count: nb), axis: -1)
            for (di, dil) in Self.rbDilations.enumerated() {
                let dp = sp + "mrf.d\(di)."
                var xt = conv1d(lrelu(xr, Self.lreluSlope), p[dp + "c1_w"]!, padding: kh * dil, dilation: dil, groups: nb) + p[dp + "c1_b"]!
                xt = conv1d(lrelu(xt, Self.lreluSlope), p[dp + "c2_w"]!, padding: kh, groups: nb) + p[dp + "c2_b"]!
                xr = xr + xt
            }
            let B = xr.dim(0), T = xr.dim(1)
            return xr.reshaped([B, T, nb, -1]).sum(axis: 2) * Float(1.0 / Double(nb))
        }

        let isI2C = (mode == 2)
        var acc: MLXArray?
        for (bi, rk) in Self.rbKernels.enumerated() {
            var h = x
            for (di, dil) in Self.rbDilations.enumerated() {
                let bp = sp + "rb\(bi).d\(di)."
                var xt: MLXArray
                if isI2C {
                    xt = convI2C(lrelu(h, Self.lreluSlope), p[bp + "c1_w"]!, p[bp + "c1_b"]!, k: rk, pad: (rk / 2) * dil, dil: dil, differentiable: differentiable)
                    xt = convI2C(lrelu(xt, Self.lreluSlope), p[bp + "c2_w"]!, p[bp + "c2_b"]!, k: rk, pad: rk / 2, differentiable: differentiable)
                } else {
                    xt = conv1d(lrelu(h, Self.lreluSlope), p[bp + "c1_w"]!, padding: (rk / 2) * dil, dilation: dil) + p[bp + "c1_b"]!
                    xt = conv1d(lrelu(xt, Self.lreluSlope), p[bp + "c2_w"]!, padding: rk / 2) + p[bp + "c2_b"]!
                }
                h = h + xt
            }
            acc = (acc == nil) ? h : (acc! + h)
        }
        return acc! * Float(1.0 / Double(nb))
    }

    private func dec(_ z: MLXArray, _ har: MLXArray, p: [String: MLXArray], dt: DType, mrfModes: [Int], crop: (Int, Int)? = nil, differentiable: Bool = false) -> (MLXArray, Int) {
        var x = convI2C(z.asType(dt), p["dec.pre_w"]!, p["dec.pre_b"]!, k: 7, pad: 3, differentiable: differentiable)
        let harDt = har.asType(dt)
        var rate = 1
        var off = 0

        for si in 0..<Self.ups.count {
            let u = Self.ups[si]
            if let (a, b) = crop, let marginOut = Self.cropMarginOut[si] {
                let m = (marginOut * rate + Self.hop48k - 1) / Self.hop48k
                let lo = max(off, (a * rate) / Self.hop48k - m)
                let hi = min(off + x.dim(1), (b * rate + Self.hop48k - 1) / Self.hop48k + m)
                if lo > off || hi < off + x.dim(1) {
                    x = x[0..., (lo - off)..<(hi - off), 0...]
                    off = lo
                }
            }
            let sp = "dec.s\(si)."
            x = convTransposePoly(lrelu(x, Self.lreluSlope), p[sp + "up_w"]!, p[sp + "up_b"]!, u: u)
            rate *= u
            off *= u
            let s = Self.noiseStrides[si]
            let hp = (s == 1) ? harDt : padded(harDt, widths: [.init(0), .init((s / 2, s / 2))])
            x = x + noiseConv(hp, off: off, len: x.dim(1), stride: s, p[sp + "nz_w"]!, p[sp + "nz_b"]!)
            x = mrfStage(si, x, p: p, mrfModes: mrfModes, differentiable: differentiable)
        }
        let x32 = lrelu(x.asType(.float32), Self.postSlope)
        let y = MLX.tanh(conv1d(x32, p["dec.post_w"]!, padding: 3))
        return (y[0..., 0..., 0], off)
    }

    /// Differentiable FP32 forward pass used by `MVCLoRATrainer` for Apple Silicon MLX LoRA adaptation.
    internal func forwardWithParams(
        phArr: MLXArray,
        pitchArr: MLXArray,
        znArr: MLXArray,
        harArr: MLXArray,
        p: [String: MLXArray],
        mrfModes: [Int]
    ) -> MLXArray {
        let (m, logs) = encP(phArr, pitchArr, p: p, dt: .float32, differentiable: true)
        let zp = m + MLX.exp(logs) * znArr * Self.zScale
        let z = flowReverse(zp, p: p, dt: .float32, differentiable: true)
        let (y, _) = dec(z, harArr, p: p, dt: .float32, mrfModes: mrfModes, crop: nil, differentiable: true)
        return y
    }

    internal func makeHarSourceTorchlike(_ f0RVC: [Float], seedOffset: Int) -> [Float] {
        let hn = sampleNoise(seed: noiseSeed &+ seedOffset, s0: 0, n: f0RVC.count * Self.hop48k)
        return harSourceTorchlike(f0RVC, noise: hn)
    }

    internal func makeLatentNoise(T: Int, seedOffset: Int) -> [Float] {
        frameNoise(seed: noiseSeed &+ seedOffset, t0: 0, n: T, ch: Self.inter)
    }

    // MARK: - Offline Forward

    /// Full-utterance offline synthesis: `ph [T*768]`, `f0 [T]`, `uv [T]` -> `[1, T*480]` float32.
    public func forward(ph: [Float], f0: [Float], uv: [Float]) -> MLXArray {
        let T = f0.count
        let f0r = Self.rvcF0(f0: f0, uv: uv)
        let pitch = Self.f0ToCoarse(f0r)
        let zn = frameNoise(seed: noiseSeed, t0: 0, n: T, ch: Self.inter)
        let hn = sampleNoise(seed: noiseSeed, s0: 0, n: T * Self.hop48k)
        let har = harSourceTorchlike(f0r, noise: hn)

        let phArr = MLXArray(ph, [1, T, Self.embDim])
        let pitchArr = MLXArray(pitch, [1, T])
        let znArr = MLXArray(zn, [1, T, Self.inter])
        let harArr = MLXArray(har, [1, T * Self.hop48k])

        let (m, logs) = encP(phArr, pitchArr, p: weights.p, dt: weights.frontDType)
        let zp = m + MLX.exp(logs) * znArr * Self.zScale
        let z = flowReverse(zp, p: weights.p, dt: weights.frontDType)
        let (y, _) = dec(z, harArr, p: weights.p, dt: weights.decDType, mrfModes: weights.mrfModes, crop: nil)
        return y
    }

    private func compiledSynthStep(
        totalFrames: Int,
        skipH: Int,
        crop: (Int, Int)?,
        outLo: Int,
        outHi: Int,
        tailHi: Int
    ) -> ([MLXArray]) -> [MLXArray] {
        let key = StepKey(
            totalFrames: totalFrames,
            skipH: skipH,
            cropA: crop?.0 ?? -1,
            cropB: crop?.1 ?? -1,
            outLo: outLo,
            outHi: outHi,
            tailHi: tailHi,
            mrfModes: weights.mrfModes,
            frontDType: weights.frontDType,
            decDType: weights.decDType,
            sortedKeys: weights.sortedKeys
        )
        if let fn = compiledStepFns[key] { return fn }
        let sortedKeys = weights.sortedKeys
        let frontDT = weights.frontDType
        let decDT = weights.decDType
        let modes = weights.mrfModes
        let hasTail = tailHi > outHi
        let fn = MLX.compile { [self] args in
            let phArr = args[0]
            let pitchArr = args[1]
            let znArr = args[2]
            let harArr = args[3]
            var pDict: [String: MLXArray] = Dictionary(minimumCapacity: sortedKeys.count)
            for (idx, k) in sortedKeys.enumerated() {
                pDict[k] = args[4 + idx]
            }
            let (m, logs) = self.encP(phArr, pitchArr, p: pDict, dt: frontDT)
            let zp = m + MLX.exp(logs) * znArr * Self.zScale
            let z = self.flowReverse(zp, p: pDict, dt: frontDT)
            let zDec = skipH > 0 ? z[0..., skipH..., 0...] : z
            let (y, off) = self.dec(zDec, harArr, p: pDict, dt: decDT, mrfModes: modes, crop: crop)
            let outSlice = y[0..., (outLo - off)..<(outHi - off)]
            if hasTail {
                let tailSlice = y[0..., (outHi - off)..<(tailHi - off)]
                return [outSlice, tailSlice]
            }
            return [outSlice]
        }
        compiledStepFns[key] = fn
        return fn
    }

    // MARK: - Streaming ContPhase Step

    /// Streaming step: `F + L` frames in -> `[1, F * 480]` float32 out.
    public func step(phChunk: [Float], f0Chunk: [Float], uvChunk: [Float], lookaheadFrames: Int = 6, crossfadeMs: Double = 5.0) -> MLXArray {
        let n = f0Chunk.count
        let look = lookaheadFrames
        let fresh = n - look
        precondition(fresh >= 1 && look >= 0, "step() needs F + L frames with F >= 1")

        let f0r = Self.rvcF0(f0: f0Chunk, uv: uvChunk)
        let hist = histCount
        let skipH = max(0, hist - decLeftFrames)
        let xf = look > 0 ? min(Int((crossfadeMs * Double(Self.sr48k) / 1000.0).rounded()), look * Self.hop48k) : 0
        // Blend length is clamped to BOTH the stored tail and this step's fresh output, so a fade longer
        // than one chunk (or a tail from a different geometry) never reads out of bounds.
        let blendLen = min(prevTail?.dim(1) ?? 0, xf, fresh * Self.hop48k)
        let doXf = blendLen > 0

        let t0 = frameIdx
        let znNew = frameNoise(seed: noiseSeed, t0: t0, n: n, ch: Self.inter)
        let hn = sampleNoise(seed: noiseSeed, s0: t0 * Self.hop48k, n: n * Self.hop48k)
        let (harNew, phaseC) = harSourceContPhase(f0r, noise: hn, phase0: phase, commitSamples: fresh * Self.hop48k)

        let decHist = hist - skipH
        let harTailCount = decHist * Self.hop48k
        var harWin: [Float] = []
        harWin.reserveCapacity(harTailCount + harNew.count)
        if harTailCount > 0 {
            let start = max(0, histHar.count - harTailCount)
            harWin.append(contentsOf: histHar[start...])
        }
        harWin.append(contentsOf: harNew)

        var phWin = histPh; phWin.append(contentsOf: phChunk)
        var f0Win = histF0; f0Win.append(contentsOf: f0r)
        var znWin = histZn; znWin.append(contentsOf: znNew)
        let totalFrames = hist + n

        let phArr = MLXArray(phWin, [1, totalFrames, Self.embDim])
        let pitchArr = MLXArray(Self.f0ToCoarse(f0Win), [1, totalFrames])
        let znArr = MLXArray(znWin, [1, totalFrames, Self.inter])
        let harArr = MLXArray(harWin, [1, harWin.count])

        let a = decHist * Self.hop48k
        let b = a + fresh * Self.hop48k
        let crop: (Int, Int)? = cropStages ? (a, b + xf) : nil

        var out: MLXArray
        let nextTail: MLXArray?
        if hist >= pastFrames {
            // Steady-state compiled Metal graph (zero recompile on voice switch!)
            let fn = compiledSynthStep(
                totalFrames: totalFrames,
                skipH: skipH,
                crop: crop,
                outLo: a,
                outHi: b,
                tailHi: b + xf
            )
            var args: [MLXArray] = [phArr, pitchArr, znArr, harArr]
            args.append(contentsOf: weights.flatArrays)
            let res = fn(args)
            out = res[0]
            nextTail = (xf > 0 && res.count > 1) ? res[1] : nil
        } else {
            let (m, logs) = encP(phArr, pitchArr, p: weights.p, dt: weights.frontDType)
            let zp = m + MLX.exp(logs) * znArr * Self.zScale
            let z = flowReverse(zp, p: weights.p, dt: weights.frontDType)
            let zDec = skipH > 0 ? z[0..., skipH..., 0...] : z
            let (y, off) = dec(zDec, harArr, p: weights.p, dt: weights.decDType, mrfModes: weights.mrfModes, crop: crop)
            out = y[0..., (a - off)..<(b - off)]
            nextTail = xf > 0 ? y[0..., (b - off)..<(b - off + xf)] : nil
        }

        if doXf, let pt = prevTail {
            let xw: MLXArray
            if let cached = xwCache[blendLen] {
                xw = cached
            } else {
                var xwBuf = [Float](repeating: 0, count: blendLen)
                for i in 0..<blendLen { xwBuf[i] = (Float(i) + 0.5) / Float(blendLen) }
                xw = MLXArray(xwBuf, [1, blendLen])
                eval(xw)
                xwCache[blendLen] = xw
            }
            let ptHead = pt.dim(1) == blendLen ? pt : pt[0..., 0..<blendLen]
            let blended = out[0..., 0..<blendLen] * xw + ptHead * (Float(1.0) - xw)
            out = blendLen == out.dim(1) ? blended : concatenated([blended, out[0..., blendLen...]], axis: 1)
        }
        if let nt = nextTail {
            eval(out, nt)
        } else {
            eval(out)
        }

        // Commit F frames into rolling history
        let commitTotal = hist + fresh
        let keepFrames = min(pastFrames, commitTotal)
        let dropFrames = commitTotal - keepFrames
        histPh = Array(phWin[(dropFrames * Self.embDim)..<(commitTotal * Self.embDim)])
        histF0 = Array(f0Win[dropFrames..<commitTotal])
        histZn = Array(znWin[(dropFrames * Self.inter)..<(commitTotal * Self.inter)])
        histCount = keepFrames

        let nf = fresh * Self.hop48k
        let keepHarSamples = min(pastFrames, decLeftFrames) * Self.hop48k
        histHar.append(contentsOf: harNew[0..<nf])
        if histHar.count > keepHarSamples {
            histHar.removeFirst(histHar.count - keepHarSamples)
        }
        phase = phaseC
        frameIdx += fresh
        prevTail = nextTail
        return out
    }
}
