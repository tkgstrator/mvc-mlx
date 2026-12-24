import Foundation
import MLX
import MLXFast

/// Per-frame GroupNorm2d on NHWC `[B, T, F, C]` (zero temporal mixing).
private func frameGroupNorm2d(_ x: MLXArray, _ w: MLXArray, _ b: MLXArray, groups: Int = 8, eps: Float = 1e-5) -> MLXArray {
    let B = x.dim(0), T = x.dim(1), F = x.dim(2), C = x.dim(3)
    let dt = x.dtype
    let y = x.asType(.float32).reshaped([B, T, F, groups, C / groups])
    let mu = y.mean(axes: [2, 4], keepDims: true)
    let diff = y - mu
    let variance = (diff * diff).mean(axes: [2, 4], keepDims: true)
    let normed = (diff * rsqrt(variance + eps)).reshaped([B, T, F, C])
    return (normed * w.asType(.float32) + b.asType(.float32)).asType(dt)
}

/// Pure Swift MLX port of `ContentStudentMLX` (v3 conv2d mel stem or v2 linear stem + causal Transformer).
public final class ContentStudentMLX {
    public struct State {
        public var stem: [MLXArray]?
        public var conv: [MLXArray]
        public var k: [MLXArray]
        public var v: [MLXArray]
        public var nv: Int32 = 0
        public var nStates: Int = 0
        public var nEmitted: Int = 0
        public var lastOut: MLXArray?
    }

    public let p: [String: MLXArray]
    public let dim: Int
    public let blocks: Int
    public let headsN: Int
    public let headDim: Int
    public let window: Int
    public let posKernel: Int
    public let posPad: Int
    public let nMels: Int
    public let isConv2dStem: Bool
    public let lookaheadsMs: [Int]
    public let dtype: DType
    private var compiledSteps: [Int: ([MLXArray]) -> [MLXArray]] = [:]

    public init(safetensorsURL: URL) throws {
        let loaded = try MLX.loadArrays(url: safetensorsURL)
        self.p = loaded
        self.dim = try mvcMetaInts(loaded, "meta.dim")[0]
        self.blocks = try mvcMetaInts(loaded, "meta.blocks")[0]
        self.headsN = try mvcMetaInts(loaded, "meta.heads")[0]
        self.headDim = self.dim / self.headsN
        self.window = try mvcMetaInts(loaded, "meta.window")[0]
        self.posKernel = try mvcMetaInts(loaded, "meta.pos_kernel")[0]
        self.posPad = self.posKernel - 1
        self.nMels = try mvcMetaInts(loaded, "meta.n_mels")[0]
        self.isConv2dStem = (try mvcMetaInts(loaded, "meta.stem_conv2d")[0]) != 0
        self.lookaheadsMs = try mvcMetaInts(loaded, "meta.lookaheads_ms")
        self.dtype = loaded["b0.qkv.wt"]?.dtype ?? .float16
    }

    public func initState(batch: Int = 1) -> State {
        let conv = (0..<blocks).map { _ in MLXArray.zeros([batch, posPad, dim], dtype: dtype) }
        let k = (0..<blocks).map { _ in MLXArray.zeros([batch, headsN, window, headDim], dtype: dtype) }
        let v = (0..<blocks).map { _ in MLXArray.zeros([batch, headsN, window, headDim], dtype: dtype) }
        let stem: [MLXArray]? = isConv2dStem ? [
            MLXArray.zeros([batch, 2, nMels, 1], dtype: dtype),
            MLXArray.zeros([batch, 2, nMels / 2, 32], dtype: dtype),
            MLXArray.zeros([batch, 2, nMels / 4, 64], dtype: dtype),
        ] : nil
        return State(stem: stem, conv: conv, k: k, v: v)
    }

    /// The lookahead (ms) of the head that `lookaheadMs` resolves to (exact, else largest below, else smallest).
    public func resolvedLookaheadMs(atMost lookaheadMs: Int) -> Int {
        mvcResolveLookahead(lookaheadMs, available: lookaheadsMs).ms
    }

    private func backboneArrays(
        _ mel: MLXArray,
        nvArr: MLXArray,
        stemIn: [MLXArray]?,
        convIn: [MLXArray],
        kIn: [MLXArray],
        vIn: [MLXArray]
    ) -> (MLXArray, [MLXArray]?, [MLXArray], [MLXArray], [MLXArray]) {
        let B = mel.dim(0)
        let n = mel.dim(1)
        let H = headsN
        let hd = headDim
        let W = window

        // Band-causal mask over keys = [W cached | n new]
        let qi = MLXArray(0..<Int32(n)).expandedDimensions(axis: 1)          // [n, 1]
        let kj = MLXArray(0..<Int32(W + n)).expandedDimensions(axis: 0)      // [1, W+n]
        let maskBool = (kj .> qi) .&& (kj .<= (Int32(W) + qi)) .&& (kj .>= (Int32(W) - nvArr))
        let scale = Float(1.0 / sqrt(Double(hd)))

        var x: MLXArray
        var nextStem: [MLXArray]? = nil
        if isConv2dStem {
            var x2d = mel.asType(dtype).expandedDimensions(axis: -1) // [B, n, F, 1]
            let prevStem = stemIn!
            var newStem: [MLXArray] = []
            newStem.reserveCapacity(3)
            let specs: [(String, Int)] = [("c1", 2), ("c2", 2), ("c3", 1)]
            for (idxS, (kName, fpad)) in specs.enumerated() {
                let xc = concatenated([prevStem[idxS], x2d], axis: 1) // [B, 2+n, F, C]
                let tailLo = xc.dim(1) - 2
                newStem.append(xc[0..., tailLo..., 0..., 0...])
                let nName = "n\(idxS + 1)"
                x2d = conv2d(xc, p["stem.\(kName).w"]!, stride: [1, 2], padding: [0, fpad]) + p["stem.\(kName).b"]!
                x2d = mvcSiLU(frameGroupNorm2d(x2d, p["stem.\(nName).w"]!, p["stem.\(nName).b"]!, groups: 8))
            }
            nextStem = newStem
            x = x2d.transposed(0, 1, 3, 2).reshaped([B, n, -1])
            x = mvcLayerNorm(mvcLinear(x, p, "stem.proj"), p, "stem.norm")
        } else {
            x = mvcLayerNorm(mvcLinear(mel.asType(dtype), p, "stem"), p, "stem_norm")
        }

        var nextConv: [MLXArray] = []
        var nextK: [MLXArray] = []
        var nextV: [MLXArray] = []
        nextConv.reserveCapacity(blocks)
        nextK.reserveCapacity(blocks)
        nextV.reserveCapacity(blocks)

        for i in 0..<blocks {
            let y = mvcLayerNorm(x, p, "b\(i).norm_pos")
            let yc = concatenated([convIn[i], y], axis: 1)
            nextConv.append(yc[0..., (yc.dim(1) - posPad)..., 0...])
            x = x + mvcDepthwiseCausal(yc, p["b\(i).pos.w"]!, p["b\(i).pos.b"]!, n: n, kernel: posKernel, dilation: 1)

            let a = mvcLayerNorm(x, p, "b\(i).norm_attn")
            let qkv = mvcLinear(a, p, "b\(i).qkv")
                .reshaped([B, n, 3, H, hd])
                .transposed(2, 0, 3, 1, 4) // [3, B, H, n, hd]
            let q = qkv[0]
            let k = qkv[1]
            let v = qkv[2]
            let K = concatenated([kIn[i], k], axis: 2)
            let V = concatenated([vIn[i], v], axis: 2)
            let kTail = K.dim(2) - W
            nextK.append(K[0..., 0..., kTail..., 0...])
            nextV.append(V[0..., 0..., kTail..., 0...])

            let o = MLXFast.scaledDotProductAttention(queries: q, keys: K, values: V, scale: scale, mask: .array(maskBool))
            let oFlat = o.transposed(0, 2, 1, 3).reshaped([B, n, H * hd])
            x = x + p["b\(i).gamma_attn"]! * mvcLinear(oFlat, p, "b\(i).proj")

            let f = mvcLinear(mvcGELU(mvcLinear(mvcLayerNorm(x, p, "b\(i).norm_ffn"), p, "b\(i).fc1")), p, "b\(i).fc2")
            x = x + p["b\(i).gamma_ffn"]! * f
        }

        return (x, nextStem, nextConv, nextK, nextV)
    }

    private func getCompiledStep(headIdx j: Int) -> ([MLXArray]) -> [MLXArray] {
        if let fn = compiledSteps[j] { return fn }
        let nStem = isConv2dStem ? 3 : 0
        let nb = blocks
        let fn = MLX.compile { [self] args in
            let melChunk = args[0]
            let nvArr = args[1]
            var off = 2
            let stemIn: [MLXArray]? = nStem > 0 ? Array(args[off..<(off + nStem)]) : nil
            off += nStem
            let convIn = Array(args[off..<(off + nb)])
            off += nb
            let kIn = Array(args[off..<(off + nb)])
            off += nb
            let vIn = Array(args[off..<(off + nb)])
            let (h, nextStem, nextConv, nextK, nextV) = self.backboneArrays(
                melChunk, nvArr: nvArr, stemIn: stemIn, convIn: convIn, kIn: kIn, vIn: vIn
            )
            let out = self.head(h, index: j)
            var res: [MLXArray] = [out]
            if let ns = nextStem { res.append(contentsOf: ns) }
            res.append(contentsOf: nextConv)
            res.append(contentsOf: nextK)
            res.append(contentsOf: nextV)
            return res
        }
        compiledSteps[j] = fn
        return fn
    }

    private func head(_ h: MLXArray, index j: Int) -> MLXArray {
        mvcLinear(mvcLayerNorm(h, p, "h\(j).norm"), p, "h\(j).fc")
    }

    public func stepFromMel(_ melChunk: MLXArray, state: inout State, lookaheadMs: Int = 40) -> MLXArray {
        let n = melChunk.dim(1)
        let (j, resolvedMs) = mvcResolveLookahead(lookaheadMs, available: lookaheadsMs)
        let d = resolvedMs / MVCConstants.frameMs
        let fn = getCompiledStep(headIdx: j)
        let nStem = isConv2dStem ? 3 : 0
        let nb = blocks
        var inputs: [MLXArray] = [melChunk, MLXArray(Int32(state.nv))]
        if let st = state.stem { inputs.append(contentsOf: st) }
        inputs.append(contentsOf: state.conv)
        inputs.append(contentsOf: state.k)
        inputs.append(contentsOf: state.v)

        let res = fn(inputs)
        let out = res[0]
        var off = 1
        if nStem > 0 {
            state.stem = Array(res[off..<(off + nStem)])
            off += nStem
        }
        state.conv = Array(res[off..<(off + nb)])
        off += nb
        state.k = Array(res[off..<(off + nb)])
        off += nb
        state.v = Array(res[off..<(off + nb)])
        state.nv = min(Int32(window), state.nv + Int32(n))

        state.lastOut = out[0..., (n - 1)..., 0...]
        let drop = max(0, min(n, d - state.nStates))
        state.nStates += n
        state.nEmitted += n - drop
        return drop > 0 ? out[0..., drop..., 0...] : out
    }

    public func flush(state: inout State) -> MLXArray {
        let pending = state.nStates - state.nEmitted
        guard pending > 0, let last = state.lastOut else {
            return MLXArray.zeros([state.conv[0].dim(0), 0, MVCConstants.contentDim], dtype: dtype)
        }
        state.nEmitted += pending
        return repeated(last, count: pending, axis: 1)
    }

    public func forwardFromMel(_ mel: MLXArray, lookaheadMs: Int = 40) -> MLXArray {
        let st = initState(batch: mel.dim(0))
        let (j, resolvedMs) = mvcResolveLookahead(lookaheadMs, available: lookaheadsMs)
        let d = resolvedMs / MVCConstants.frameMs
        let T = mel.dim(1)
        let (h, _, _, _, _) = backboneArrays(
            mel, nvArr: MLXArray(Int32(0)), stemIn: st.stem, convIn: st.conv, kIn: st.k, vIn: st.v
        )
        let idx = minimum(MLXArray(0..<Int32(T)) + Int32(d), MLXArray(Int32(T - 1)))
        return head(h[0..., idx, 0...], index: j)
    }
}
