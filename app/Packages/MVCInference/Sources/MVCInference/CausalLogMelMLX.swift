import Foundation
import MLX

public enum MVCConstants {
    public static let inSR = 16000
    public static let outSR = 48000
    public static let inHop = 160
    public static let outHop = 480
    public static let winLen = 640
    public static let nFFT = 1024
    public static let nFreqs = 513
    public static let nMels = 128
    public static let frameMs = 10
    public static let nPitchBins = 360
    public static let centsBase: Float = 1997.3794084376191
    public static let contentDim = 768
}

/// Trailing zero-lookahead 128-bin Slaney log-mel on Apple Silicon MLX GPU.
/// Exact port of `neon_vc.mvc_frontends_mlx.CausalLogMelMLX`.
public final class CausalLogMelMLX {
    public static let history = MVCConstants.winLen - MVCConstants.inHop // 480

    private let dft: MLXArray // [640, 1026] float32
    private let fb: MLXArray // [513, 128] float32

    public init() {
        let win = MVCConstants.winLen
        let nFFT = MVCConstants.nFFT
        let nFreq = MVCConstants.nFreqs

        var dftBuf = [Float](repeating: 0, count: win * nFreq * 2)
        for n in 0 ..< win {
            let hann = 0.5 - 0.5 * cos(2.0 * Double.pi * Double(n) / Double(win))
            let rowOff = n * (nFreq * 2)
            for k in 0 ..< nFreq {
                let ang = 2.0 * Double.pi * Double(n) * Double(k) / Double(nFFT)
                dftBuf[rowOff + k] = Float(hann * cos(ang))
                dftBuf[rowOff + nFreq + k] = Float(-hann * sin(ang))
            }
        }
        dft = MLXArray(dftBuf, [win, nFreq * 2])
        fb = MLXArray(Self.slaneyMelFilterbank(), [nFreq, MVCConstants.nMels])
        eval(dft, fb)
    }

    public static func slaneyMelFilterbank(
        nFreqs: Int = MVCConstants.nFreqs,
        fMin: Double = 30.0,
        fMax: Double = 8000.0,
        nMels: Int = MVCConstants.nMels,
        sampleRate: Int = MVCConstants.inSR,
    ) -> [Float] {
        let fSp = 200.0 / 3.0
        let minLogHz = 1000.0
        let minLogMel = minLogHz / fSp
        let logStep = log(6.4) / 27.0

        func hz2mel(_ f: Double) -> Double {
            f >= minLogHz ? (minLogMel + log(max(f, 1e-12) / minLogHz) / logStep) : (f / fSp)
        }
        func mel2hz(_ m: Double) -> Double {
            m >= minLogMel ? (minLogHz * exp(logStep * (m - minLogMel))) : (fSp * m)
        }

        let mMin = hz2mel(fMin)
        let mMax = hz2mel(fMax)
        var fPts = [Double](repeating: 0, count: nMels + 2)
        for i in 0 ..< (nMels + 2) {
            let frac = Double(i) / Double(nMels + 1)
            fPts[i] = mel2hz(mMin + frac * (mMax - mMin))
        }

        var fb = [Float](repeating: 0, count: nFreqs * nMels)
        let nyquist = Double(sampleRate / 2)
        for fi in 0 ..< nFreqs {
            let freq = nyquist * Double(fi) / Double(nFreqs - 1)
            for mi in 0 ..< nMels {
                let left = fPts[mi]
                let center = fPts[mi + 1]
                let right = fPts[mi + 2]
                let down = (freq - left) / (center - left)
                let up = (right - freq) / (right - center)
                let val = max(0.0, min(down, up)) * (2.0 / (right - left))
                fb[fi * nMels + mi] = Float(val)
            }
        }
        return fb
    }

    public func initState(batch: Int = 1) -> MLXArray {
        MLXArray.zeros([batch, Self.history], dtype: .float32)
    }

    /// `xp`: `[B, 480 + n*160]` float32 -> `[B, n, 128]` float32.
    public func fromPadded(_ xp: MLXArray) -> MLXArray {
        let B = xp.dim(0)
        let L = xp.dim(1)
        let n = (L - Self.history) / MVCConstants.inHop
        let x32 = xp.asType(.float32)
        let blk = x32[0..., 0 ..< ((n + 3) * MVCConstants.inHop)].reshaped([B, n + 3, MVCConstants.inHop])
        let frames = concatenated([
            blk[0..., 0 ..< n, 0...],
            blk[0..., 1 ..< (1 + n), 0...],
            blk[0..., 2 ..< (2 + n), 0...],
            blk[0..., 3 ..< (3 + n), 0...],
        ], axis: -1) // [B, n, 640]
        let y = matmul(frames, dft) // [B, n, 1026]
        let re = y[0..., 0..., 0 ..< MVCConstants.nFreqs]
        let im = y[0..., 0..., MVCConstants.nFreqs ..< (MVCConstants.nFreqs * 2)]
        let mag = MLX.sqrt(re * re + im * im)
        let mel = matmul(mag, fb)
        return (MLX.log(maximum(mel, MLXArray(Float(1e-5)))) + Float(5.0)) / Float(5.0)
    }

    /// Batch call: `[B, N]` or `[N]` -> `[B, N / 160, 128]` float32.
    public func forward(_ w16: MLXArray) -> MLXArray {
        let x = w16.ndim == 1 ? w16.expandedDimensions(axis: 0) : w16
        let n = x.dim(1) / MVCConstants.inHop
        let trimmed = x[0..., 0 ..< (n * MVCConstants.inHop)].asType(.float32)
        let pad = MLXArray.zeros([x.dim(0), Self.history], dtype: .float32)
        return fromPadded(concatenated([pad, trimmed], axis: 1))
    }

    /// Streaming step: returns `(mel [B, m, 128], newPcmState)`.
    public func step(_ w16Chunk: MLXArray, pcmState: MLXArray) -> (MLXArray, MLXArray) {
        let chunk = (w16Chunk.ndim == 1 ? w16Chunk.expandedDimensions(axis: 0) : w16Chunk).asType(.float32)
        let x = concatenated([pcmState, chunk], axis: 1)
        let nf = max(0, (x.dim(1) - Self.history) / MVCConstants.inHop)
        if nf == 0 {
            return (MLXArray.zeros([x.dim(0), 0, MVCConstants.nMels], dtype: .float32), x)
        }
        let mel = fromPadded(x[0..., 0 ..< (nf * MVCConstants.inHop + Self.history)])
        let nextState = x[0..., (nf * MVCConstants.inHop)...]
        return (mel, nextState)
    }
}
