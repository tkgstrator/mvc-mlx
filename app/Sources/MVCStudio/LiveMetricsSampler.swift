import Foundation

/// Collapses the per-chunk (17–50 Hz) compute stats into a calm, human-readable stream:
/// every `publishInterval` seconds it publishes the windowed mean (plus the window peak),
/// so the tiles change ~2–3×/s instead of flickering on every 20–60 ms chunk and SwiftUI is
/// invalidated at that rate only.
@MainActor
final class LiveMetricsSampler: ObservableObject {
    @Published private(set) var computeMs: Double = 0
    @Published private(set) var rtf: Double = 0
    @Published private(set) var peakComputeMs: Double = 0

    let publishInterval: TimeInterval
    private let clock: () -> TimeInterval

    private var sumMs = 0.0
    private var sumRTF = 0.0
    private var maxMs = 0.0
    private var count = 0
    private var windowStart: TimeInterval?
    private var hasPublished = false

    init(
        publishInterval: TimeInterval = 0.4,
        clock: @escaping () -> TimeInterval = { ProcessInfo.processInfo.systemUptime },
    ) {
        self.publishInterval = publishInterval
        self.clock = clock
    }

    /// Feed one chunk. The very first sample after `reset()` is shown immediately.
    func record(computeMs: Double, chunkMs: Double) {
        let now = clock()
        if windowStart == nil { windowStart = now }
        sumMs += computeMs
        sumRTF += chunkMs > 0 ? computeMs / chunkMs : 0
        maxMs = max(maxMs, computeMs)
        count += 1
        if !hasPublished || now - (windowStart ?? now) >= publishInterval {
            flush(at: now)
        }
    }

    /// Publishes whatever has accumulated (used when the stream stops).
    func flush() { flush(at: clock()) }

    /// Clears accumulated samples and the displayed values.
    func reset() {
        sumMs = 0; sumRTF = 0; maxMs = 0; count = 0
        windowStart = nil
        hasPublished = false
        setDisplay(computeMs: 0, rtf: 0, peakMs: 0)
    }

    /// Directly sets the published values (previews / README snapshots / tests).
    func setDisplay(computeMs: Double, rtf: Double, peakMs: Double? = nil) {
        if self.computeMs != computeMs { self.computeMs = computeMs }
        if self.rtf != rtf { self.rtf = rtf }
        let peak = peakMs ?? computeMs
        if peakComputeMs != peak { peakComputeMs = peak }
    }

    private func flush(at now: TimeInterval) {
        guard count > 0 else { return }
        let n = Double(count)
        setDisplay(computeMs: sumMs / n, rtf: sumRTF / n, peakMs: maxMs)
        sumMs = 0; sumRTF = 0; maxMs = 0; count = 0
        windowStart = now
        hasPublished = true
    }
}
