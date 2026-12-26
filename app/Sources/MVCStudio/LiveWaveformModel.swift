import Accelerate
import Foundation

/// Fixed-capacity ring of normalized (0…1) levels. Always "full" (pre-filled with zeros),
/// index 0 is the oldest sample, `count - 1` the newest. Never allocates after init.
struct LevelRing {
    private var storage: [Float]
    private var head = 0
    let count: Int

    init(capacity: Int) {
        precondition(capacity > 0)
        storage = [Float](repeating: 0, count: capacity)
        count = capacity
    }

    mutating func push(_ value: Float) {
        storage[head] = value
        head += 1
        if head == count { head = 0 }
    }

    /// `i == 0` is the oldest, `i == count - 1` the newest value.
    func value(at i: Int) -> Float {
        var idx = head + i
        if idx >= count { idx -= count }
        return storage[idx]
    }

    mutating func clear() {
        for i in 0 ..< count { storage[i] = 0 }
        head = 0
    }
}

/// Peak detector in the log domain: instant-ish attack, slower release, dBFS → 0…1 mapping so that
/// ordinary speech (≈ −30…−6 dBFS) spans the meter instead of saturating or hugging the floor.
struct LevelEnvelope {
    static let floorDb: Float = -60
    static let ceilDb: Float = -3

    var attack: Float = 0.85
    var release: Float = 0.12
    private(set) var value: Float = 0

    static func normalized(peak: Float) -> Float {
        let db = 20 * log10(max(peak, 1e-6))
        return min(1, max(0, (db - floorDb) / (ceilDb - floorDb)))
    }

    /// Feeds one chunk's linear peak amplitude and returns the smoothed normalized level.
    @discardableResult
    mutating func update(peak: Float) -> Float {
        let target = Self.normalized(peak: peak)
        let coef = target > value ? attack : release
        value += (target - value) * coef
        return value
    }

    mutating func reset() { value = 0 }
}

/// Rolling history of smoothed input / converted-output levels (one point per chunk: ≈4 s at 20 ms
/// chunks, longer with the 40 / 60 ms chunks of the 200 / 300 ms presets).
/// Deliberately NOT an `ObservableObject`: the view polls it at a steady 30 fps via `TimelineView`,
/// so pushing at 50 Hz never invalidates SwiftUI. Mutated on the main actor only (by `LiveAudioEngine`).
final class LiveWaveformModel {
    static let historyChunks = 200

    private(set) var input = LevelRing(capacity: LiveWaveformModel.historyChunks)
    private(set) var output = LevelRing(capacity: LiveWaveformModel.historyChunks)
    private var inputEnv = LevelEnvelope()
    private var outputEnv = LevelEnvelope()

    func pushInput(_ samples: [Float]) {
        input.push(inputEnv.update(peak: Self.peak(samples)))
    }

    func pushOutput(_ samples: [Float]) {
        output.push(outputEnv.update(peak: Self.peak(samples)))
    }

    func clear() {
        input.clear(); output.clear()
        inputEnv.reset(); outputEnv.reset()
    }

    /// Fills both rings from a synthetic generator (previews / README snapshots / tests).
    func seed(count: Int = LiveWaveformModel.historyChunks, _ level: (_ index: Int, _ isOutput: Bool) -> Float) {
        for i in 0 ..< count {
            input.push(level(i, false))
            output.push(level(i, true))
        }
    }

    nonisolated static func peak(_ samples: [Float]) -> Float {
        guard !samples.isEmpty else { return 0 }
        var out: Float = 0
        samples.withUnsafeBufferPointer { buf in
            vDSP_maxmgv(buf.baseAddress!, 1, &out, vDSP_Length(buf.count))
        }
        return out
    }
}
