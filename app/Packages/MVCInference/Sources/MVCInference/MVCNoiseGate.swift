import Foundation

/// Delay-compensated, clickless RMS noise gate for the streaming engine.
///
/// The gate decision is computed from the CURRENT 16 kHz input chunk, but the audio that a streaming
/// step emits carries input from `outputLagFrames` frames earlier (frontend lookahead + generator
/// lookahead). Applying the current decision to the current output would open the gate early and
/// close it early, muting the end of every phrase once the lag exceeds the hangover.
///
/// This gate queues one decision per pushed input chunk (tagged with its 16 kHz sample count) and
/// consumes decisions in input-sample units as output audio is emitted (3 output samples per input
/// sample), so each output sample is gated by the decision of the input that produced it, independent
/// of chunk size. `hangoverMs` therefore counts in OUTPUT time.
struct MVCNoiseGate {
    /// Sample length of the linear fade applied at gate transitions (unchanged from the original gate).
    static let rampSamples = 24

    private struct Decision {
        var open: Bool
        var remaining16k: Int
    }

    private var queue: [Decision] = []
    private var head = 0
    private var hangover = 0
    private(set) var prevOpen = true

    /// Number of queued (not yet consumed) input samples, 16 kHz domain.
    var pendingSamples16k: Int {
        var n = 0
        for i in head ..< queue.count { n += queue[i].remaining16k }
        return n
    }

    mutating func reset() {
        queue.removeAll(keepingCapacity: true)
        head = 0
        hangover = 0
        prevOpen = true
    }

    /// Computes and queues the decision for one input chunk. Returns the decision.
    @discardableResult
    mutating func push(_ pcm16k: [Float], thresholdDb: Double, hangoverMs: Int) -> Bool {
        var sumSq: Float = 1e-12
        for s in pcm16k { sumSq += s * s }
        let rms = sqrt(sumSq / Float(max(1, pcm16k.count)))
        let db = 20.0 * log10(Double(max(rms, 1e-7)))
        let chunkMs = max(10, Int((Double(pcm16k.count) * 1000.0 / Double(MVCConstants.inSR)).rounded()))
        // `hangover` counts the silent chunks that are still passed AFTER the last voiced one, so the
        // post-speech open time is exactly ceil(hangoverMs / chunkMs) chunks (0 ms => closes immediately).
        let hangoverChunks = Int(ceil(Double(max(0, hangoverMs)) / Double(chunkMs)))
        let open: Bool
        if db >= thresholdDb {
            hangover = hangoverChunks
            open = true
        } else if hangover > 0 {
            hangover -= 1
            open = true
        } else {
            open = false
        }
        if !pcm16k.isEmpty {
            queue.append(Decision(open: open, remaining16k: pcm16k.count))
        }
        return open
    }

    /// Gates `y` (48 kHz) in place with the queued decisions of the input it carries.
    /// If the queue runs dry (flush padding), the last applied state is held.
    mutating func apply(to y: inout [Float]) {
        guard !y.isEmpty else { return }
        let ratio = MVCConstants.outSR / MVCConstants.inSR
        var pos = 0
        while pos < y.count {
            let open: Bool
            var len: Int
            if head < queue.count {
                open = queue[head].open
                len = min(y.count - pos, queue[head].remaining16k * ratio)
                let used16 = (len + ratio - 1) / ratio
                queue[head].remaining16k -= used16
                if queue[head].remaining16k <= 0 { head += 1 }
                len = max(1, len)
            } else {
                open = prevOpen
                len = y.count - pos
            }
            applySegment(&y, from: pos, count: len, open: open)
            pos += len
        }
        compact()
    }

    private mutating func applySegment(_ y: inout [Float], from lo: Int, count n: Int, open: Bool) {
        if !open {
            if prevOpen {
                let ramp = min(Self.rampSamples, n)
                for i in 0 ..< ramp { y[lo + i] *= Float(ramp - 1 - i) / Float(max(1, ramp - 1)) }
                for i in ramp ..< n { y[lo + i] = 0 }
            } else {
                for i in 0 ..< n { y[lo + i] = 0 }
            }
        } else if !prevOpen {
            let ramp = min(Self.rampSamples, n)
            for i in 0 ..< ramp { y[lo + i] *= Float(i) / Float(max(1, ramp - 1)) }
        }
        prevOpen = open
    }

    private mutating func compact() {
        if head > 64 && head * 2 > queue.count {
            queue.removeFirst(head)
            head = 0
        }
    }
}
