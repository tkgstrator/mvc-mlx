import Foundation

/// Strictly causal frame-by-frame online pitch policy (P2/P4 + live user semitone offset).
/// Exact port of `neon_vc.mvc_streaming_mlx.OnlinePitchTracker`.
public final class OnlinePitchTracker {
    public var cap: Double
    public var targetHz: Double
    public var pitchOffsetSemitones: Double
    private let histFrames: Int
    private let updateFrames: Int
    private let acquireFrames: Int
    private let alpha: Double
    private let minConf: Double
    private let octaveReject: Double
    private let fallbackHz: Double

    private var hist: [(Int, Double)] = []
    private var t: Int = 0
    private var medianHz: Double?
    private var sTarget: Double = 0
    private var sApp: Double = 0
    private var lastHz: Double = 180.0

    public init(
        policy: String = "P2",
        targetHz: Double = 285.0,
        pitchOffsetSemitones: Double = 0.0,
        histS: Double = 3.0,
        updateMs: Int = 100,
        acquireMs: Int = 200,
        smoothMs: Double = 300,
        minConf: Double = 0.30,
        octaveReject: Double = 0.75,
        fallbackHz: Double = 180.0,
        frameMs: Int = 10
    ) {
        let caps: [String: Double] = ["P2": 12.0, "P3": 10.0, "P4": 14.0]
        self.cap = caps[policy] ?? 12.0
        self.targetHz = targetHz
        self.pitchOffsetSemitones = pitchOffsetSemitones
        self.histFrames = Int((histS * 1000.0 / Double(frameMs)).rounded())
        self.updateFrames = max(1, Int((Double(updateMs) / Double(frameMs)).rounded()))
        self.acquireFrames = Int((Double(acquireMs) / Double(frameMs)).rounded())
        self.alpha = 1.0 - exp(-Double(frameMs) / (Double(smoothMs) / 3.0))
        self.minConf = minConf
        self.octaveReject = octaveReject
        self.fallbackHz = fallbackHz
        reset()
    }

    public func reset() {
        hist.removeAll(keepingCapacity: true)
        t = 0
        medianHz = nil
        sTarget = calcTargetShift(fallbackHz)
        sApp = sTarget
        lastHz = fallbackHz
    }

    private func calcTargetShift(_ medHz: Double) -> Double {
        let raw = (12.0 * log2(targetHz / max(medHz, 50.0))).rounded()
        let base = min(max(raw, -cap), cap)
        return min(max(base + pitchOffsetSemitones, -16.0), 16.0)
    }

    public func step(hz: [Float], uv: [Float], conf: [Float]) -> [Float] {
        let n = min(hz.count, min(uv.count, conf.count))
        var out = [Float](repeating: 0, count: n)
        for i in 0..<n {
            let ht = Double(hz[i])
            let ut = Double(uv[i])
            let ct = Double(conf[i])
            let voiced = ut > 0.5 && ht.isFinite && ht > 1.0
            while let first = hist.first, first.0 <= t - histFrames {
                hist.removeFirst()
            }
            var reliable = voiced && ct >= minConf
            if reliable, let med = medianHz, abs(log2(ht / med)) >= octaveReject {
                reliable = false
            }
            if reliable {
                hist.append((t, log2(ht)))
                if medianHz == nil {
                    medianHz = ht
                    sTarget = calcTargetShift(ht)
                    sApp = sTarget
                }
            }
            if !hist.isEmpty && (t % updateFrames == 0) {
                let vals = hist.map(\.1).sorted()
                let mid = vals.count / 2
                let medLog = vals.count % 2 == 1 ? vals[mid] : 0.5 * (vals[mid - 1] + vals[mid])
                let med = pow(2.0, medLog)
                medianHz = med
                sTarget = calcTargetShift(med)
            }
            if voiced {
                if t < acquireFrames {
                    sApp = sTarget
                } else {
                    sApp += alpha * (sTarget - sApp)
                }
                lastHz = ht
            }
            let held = voiced ? ht : lastHz
            let shifted = held * pow(2.0, sApp / 12.0)
            out[i] = Float(min(max(shifted, 50.0), 1100.0))
            t += 1
        }
        return out
    }
}
