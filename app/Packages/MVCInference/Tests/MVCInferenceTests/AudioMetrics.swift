import Foundation
import MLX

/// Small objective metrics for engineering comparisons (NOT perceptual quality).
enum AudioMetrics {
    static func mae(_ a: [Float], _ b: [Float]) -> Double {
        let n = min(a.count, b.count)
        guard n > 0 else { return .infinity }
        var s = 0.0
        for i in 0 ..< n { s += abs(Double(a[i]) - Double(b[i])) }
        return s / Double(n)
    }

    static func rms(_ x: ArraySlice<Float>) -> Double {
        guard !x.isEmpty else { return 0 }
        var s = 0.0
        for v in x { s += Double(v) * Double(v) }
        return sqrt(s / Double(x.count))
    }

    static func percentile(_ xs: [Double], _ p: Double) -> Double {
        guard !xs.isEmpty else { return .nan }
        let s = xs.sorted()
        return s[min(s.count - 1, Int(Double(s.count) * p))]
    }

    /// Log-magnitude STFT frames `[n, nfft/2+1]` (Hann window) of `x[lo..<hi]`.
    private static func logMag(_ x: [Float], lo: Int, hi: Int, nfft: Int, hop: Int, eps: Float) -> MLXArray? {
        let n = (hi - lo - nfft) / hop + 1
        guard n > 0 else { return nil }
        var buf = [Float](repeating: 0, count: n * nfft)
        var win = [Float](repeating: 0, count: nfft)
        for j in 0 ..< nfft { win[j] = Float(0.5 - 0.5 * cos(2.0 * Double.pi * Double(j) / Double(nfft))) }
        for i in 0 ..< n {
            let s = lo + i * hop
            for j in 0 ..< nfft { buf[i * nfft + j] = x[s + j] * win[j] }
        }
        let spec = abs(rfft(MLXArray(buf, [n, nfft]), axis: -1))
        return MLX.log10(spec + eps) * Float(20.0)
    }

    /// Multi-resolution log-STFT distance (dB RMS per frame, averaged over frames and resolutions)
    /// between `a` and reference `b` on `[lo, hi)`. Frames whose reference energy is < -60 dB re the
    /// loudest frame are skipped. Lower = closer.
    static func multiResLogSTFTDistance(_ a: [Float], _ b: [Float], lo: Int, hi: Int) -> Double {
        let hi = min(hi, a.count, b.count)
        var total = 0.0
        var used = 0
        for (nfft, hop) in [(512, 128), (1024, 256), (2048, 512)] {
            guard let ref = logMag(b, lo: lo, hi: hi, nfft: nfft, hop: hop, eps: 1e-5),
                  let tst = logMag(a, lo: lo, hi: hi, nfft: nfft, hop: hop, eps: 1e-5) else { continue }
            let frameLevel = ref.max(axis: -1)
            let keep = frameLevel .>= (frameLevel.max() - Float(60.0))
            let d = tst - ref
            let perFrame = MLX.sqrt((d * d).mean(axis: -1))
            let k = keep.asType(.float32)
            let mean = (perFrame * k).sum() / maximum(k.sum(), MLXArray(Float(1)))
            eval(mean)
            total += Double(mean.item(Float.self))
            used += 1
        }
        return used > 0 ? total / Double(used) : .nan
    }
}
