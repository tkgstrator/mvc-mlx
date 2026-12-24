import Foundation
import MLX
import MLXFast

// MARK: - Shared MLX Helpers

@inline(__always)
func mvcLayerNorm(_ x: MLXArray, _ p: [String: MLXArray], _ name: String, eps: Float = 1e-5) -> MLXArray {
    MLXFast.layerNorm(x, weight: p[name + ".w"]!, bias: p[name + ".b"]!, eps: eps)
}

@inline(__always)
func mvcLinear(_ x: MLXArray, _ p: [String: MLXArray], _ name: String) -> MLXArray {
    addMM(p[name + ".b"]!, x, p[name + ".wt"]!)
}

@inline(__always)
func mvcSiLU(_ x: MLXArray) -> MLXArray {
    x * sigmoid(x)
}

@inline(__always)
func mvcGELU(_ x: MLXArray) -> MLXArray {
    let half = MLXArray(Float(0.5))
    let one = MLXArray(Float(1.0))
    let invSqrt2 = MLXArray(Float(0.7071067811865476))
    return (x * half) * (one + MLX.erf(x * invSqrt2))
}

@inline(__always)
func mvcDepthwiseCausal(_ xc: MLXArray, _ w: MLXArray, _ b: MLXArray, n: Int, kernel: Int, dilation: Int) -> MLXArray {
    var y = xc[0..., 0..<n, 0...] * w[0]
    for k in 1..<kernel {
        let lo = k * dilation
        y = y + xc[0..., lo..<(lo + n), 0...] * w[k]
    }
    return y + b
}

func mvcMetaInts(_ p: [String: MLXArray], _ key: String) throws -> [Int] {
    guard let arr = p[key] else {
        throw NSError(domain: "MVCInference", code: 1, userInfo: [NSLocalizedDescriptionKey: "Missing metadata tensor \(key)"])
    }
    let vals = arr.asType(.int32).asArray(Int32.self)
    return vals.map { Int($0) }
}

/// Resolves a requested lookahead to an available head: exact match, else the largest head below the
/// request, else the smallest head. Returns `(index, resolvedMs)` so callers derive the frame delay from
/// the head that actually runs (never from the unresolved request).
func mvcResolveLookahead(_ requestedMs: Int, available: [Int]) -> (index: Int, ms: Int) {
    if let i = available.firstIndex(of: requestedMs) { return (i, requestedMs) }
    var best: (index: Int, ms: Int)?
    for (i, ms) in available.enumerated() where ms <= requestedMs {
        if best == nil || ms > best!.ms { best = (i, ms) }
    }
    if let best { return best }
    guard let minMs = available.min(), let i = available.firstIndex(of: minMs) else { return (0, requestedMs) }
    return (i, minMs)
}

// MARK: - RMVPEStudentMLX (3.16M Causal ConvNeXt Pitch Student)

public final class RMVPEStudentMLX {
    public struct State {
        public var conv: [MLXArray]
        public var nStates: Int = 0
        public var nEmitted: Int = 0
        public var lastHz: MLXArray?
        public var lastUV: MLXArray?
        public var lastConf: MLXArray?
    }

    public let p: [String: MLXArray]
    public let width: Int
    public let blocks: Int
    public let kernel: Int
    public let dilations: [Int]
    public let pads: [Int]
    public let lookaheadsMs: [Int]
    public let dtype: DType

    private let centsPad: MLXArray
    private let offsets: MLXArray
    private var compiledSteps: [Int: ([MLXArray]) -> [MLXArray]] = [:]

    public init(safetensorsURL: URL) throws {
        let loaded = try MLX.loadArrays(url: safetensorsURL)
        self.p = loaded
        self.width = try mvcMetaInts(loaded, "meta.width")[0]
        self.blocks = try mvcMetaInts(loaded, "meta.blocks")[0]
        let kernelVal = try mvcMetaInts(loaded, "meta.kernel")[0]
        let dilationsVal = try mvcMetaInts(loaded, "meta.dilations")
        self.kernel = kernelVal
        self.dilations = dilationsVal
        self.lookaheadsMs = try mvcMetaInts(loaded, "meta.lookaheads_ms")
        self.pads = dilationsVal.map { (kernelVal - 1) * $0 }
        self.dtype = loaded["stem.wt"]?.dtype ?? .float16

        var cents = [Float](repeating: 0, count: MVCConstants.nPitchBins + 8)
        for i in 0..<MVCConstants.nPitchBins {
            cents[i + 4] = Float(20.0) * Float(i) + MVCConstants.centsBase
        }
        self.centsPad = MLXArray(cents)
        self.offsets = MLXArray((-4...4).map { Int32($0) })
        eval(self.centsPad, self.offsets)
    }

    public func initState(batch: Int = 1) -> State {
        let conv = pads.map { MLXArray.zeros([batch, $0, width], dtype: dtype) }
        return State(conv: conv)
    }

    /// The lookahead (ms) of the head that `lookaheadMs` resolves to.
    public func resolvedLookaheadMs(atMost lookaheadMs: Int) -> Int {
        mvcResolveLookahead(lookaheadMs, available: lookaheadsMs).ms
    }

    private func backbone(_ mel: MLXArray, conv: [MLXArray]) -> (MLXArray, [MLXArray]) {
        let n = mel.dim(1)
        var x = mvcLayerNorm(mvcLinear(mel.asType(dtype), p, "stem"), p, "stem_norm")
        var nextConv: [MLXArray] = []
        nextConv.reserveCapacity(blocks)
        for i in 0..<blocks {
            let xc = concatenated([conv[i], x], axis: 1)
            let padLen = pads[i]
            let tailStart = xc.dim(1) - padLen
            nextConv.append(xc[0..., tailStart..., 0...])
            var y = mvcDepthwiseCausal(xc, p["b\(i).dw.w"]!, p["b\(i).dw.b"]!, n: n, kernel: kernel, dilation: dilations[i])
            y = mvcLinear(mvcSiLU(mvcLinear(mvcLayerNorm(y, p, "b\(i).norm"), p, "b\(i).pw1")), p, "b\(i).pw2")
            x = x + p["b\(i).gamma"]! * y
        }
        return (x, nextConv)
    }

    private func head(_ h: MLXArray, index j: Int) -> (MLXArray, MLXArray) {
        let o = mvcLinear(mvcSiLU(mvcLinear(mvcLayerNorm(h, p, "h\(j).norm"), p, "h\(j).fc1")), p, "h\(j).fc2")
        let sal = o[0..., 0..., 0..<MVCConstants.nPitchBins]
        let uvl = o[0..., 0..., MVCConstants.nPitchBins]
        return (sal, uvl)
    }

    private func decode(_ sal: MLXArray, _ uvl: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
        let prob = sigmoid(sal.asType(.float32))
        let conf = prob.max(axis: -1)
        let center = argMax(prob, axis: -1).asType(.int32)
        let pp = padded(prob, widths: [.init(0), .init(0), .init((4, 4))])
        let idx = (center + Int32(4)).expandedDimensions(axis: -1) + offsets // [B, T, 9]
        let w = takeAlong(pp, idx, axis: -1)
        let c = centsPad[idx]
        let num = (w * c).sum(axis: -1)
        let den = maximum(w.sum(axis: -1), MLXArray(Float(1e-8)))
        let cents = num / den
        var hz = MLXArray(Float(10.0)) * MLX.pow(MLXArray(Float(2.0)), cents / MLXArray(Float(1200.0)))
        let uv = (sigmoid(uvl.asType(.float32)) .>= Float(0.5)).asType(.float32)
        hz = clip(which(uv .> Float(0.5), hz, MLXArray(Float(150.0))), min: Float(50.0), max: Float(1100.0))
        return (hz, uv, conf)
    }

    private func getCompiledStep(headIdx j: Int) -> ([MLXArray]) -> [MLXArray] {
        if let fn = compiledSteps[j] { return fn }
        let fn = MLX.compile { [self] args in
            let melChunk = args[0]
            let convIn = Array(args[1...])
            let (h, newConv) = self.backbone(melChunk, conv: convIn)
            let (sal, uvl) = self.head(h, index: j)
            let (hz, uv, conf) = self.decode(sal, uvl)
            var out: [MLXArray] = [hz, uv, conf]
            out.append(contentsOf: newConv)
            return out
        }
        compiledSteps[j] = fn
        return fn
    }

    public func stepFromMel(_ melChunk: MLXArray, state: inout State, lookaheadMs: Int = 20) -> (MLXArray, MLXArray, MLXArray) {
        let n = melChunk.dim(1)
        let (j, resolvedMs) = mvcResolveLookahead(lookaheadMs, available: lookaheadsMs)
        let d = resolvedMs / MVCConstants.frameMs
        let fn = getCompiledStep(headIdx: j)
        var inputs: [MLXArray] = [melChunk]
        inputs.append(contentsOf: state.conv)
        let res = fn(inputs)
        let hz = res[0], uv = res[1], conf = res[2]
        state.conv = Array(res[3...])
        let lastIdx = max(0, n - 1)
        state.lastHz = hz[0..., lastIdx...]
        state.lastUV = uv[0..., lastIdx...]
        state.lastConf = conf[0..., lastIdx...]

        let drop = max(0, min(n, d - state.nStates))
        state.nStates += n
        state.nEmitted += n - drop
        if drop > 0 {
            return (hz[0..., drop...], uv[0..., drop...], conf[0..., drop...])
        }
        return (hz, uv, conf)
    }

    public func flush(state: inout State, lookaheadMs: Int = 20) -> (MLXArray, MLXArray, MLXArray) {
        let pending = state.nStates - state.nEmitted
        guard pending > 0, let lHz = state.lastHz, let lUV = state.lastUV, let lConf = state.lastConf else {
            let B = state.conv[0].dim(0)
            let z = MLXArray.zeros([B, 0], dtype: .float32)
            return (z, z, z)
        }
        state.nEmitted += pending
        return (
            repeated(lHz, count: pending, axis: 1),
            repeated(lUV, count: pending, axis: 1),
            repeated(lConf, count: pending, axis: 1)
        )
    }

    public func forwardFromMel(_ mel: MLXArray, lookaheadMs: Int = 20) -> (MLXArray, MLXArray, MLXArray) {
        let st = initState(batch: mel.dim(0))
        let (j, resolvedMs) = mvcResolveLookahead(lookaheadMs, available: lookaheadsMs)
        let d = resolvedMs / MVCConstants.frameMs
        let T = mel.dim(1)
        let (h, _) = backbone(mel, conv: st.conv)
        let idx = minimum(MLXArray(0..<Int32(T)) + Int32(d), MLXArray(Int32(T - 1)))
        let hShifted = h[0..., idx, 0...]
        let (sal, uvl) = head(hShifted, index: j)
        return decode(sal, uvl)
    }
}
