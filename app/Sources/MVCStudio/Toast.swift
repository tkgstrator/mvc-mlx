import Foundation
import SwiftUI

/// Severity of a transient toast notification.
enum ToastKind: Sendable, Equatable {
    case success
    case info
    case error

    /// Auto-dismiss delay in seconds (errors linger a little longer).
    var defaultDuration: TimeInterval {
        switch self {
        case .success, .info: return 3.0
        case .error: return 5.0
        }
    }

    var symbolName: String {
        switch self {
        case .success: return "checkmark.circle.fill"
        case .info: return "info.circle.fill"
        case .error: return "exclamationmark.triangle.fill"
        }
    }
}

struct ToastItem: Identifiable, Equatable, Sendable {
    let id: UUID
    let message: String
    let kind: ToastKind
    /// How many times the same message was posted while still on screen / queued.
    var repeatCount: Int = 1
}

/// A blocking error the user must acknowledge (rendered as `.alert`).
struct AppAlert: Identifiable, Equatable, Sendable {
    let id = UUID()
    let title: String
    let message: String
}

/// Central queue of transient toast notifications.
///
/// - At most `maxVisible` toasts are on screen; extra ones wait in `pending` (FIFO).
/// - Posting a message identical (text + kind) to one already visible or queued does not
///   add a duplicate: it bumps `repeatCount` and restarts that toast's timer.
/// - `setPaused(true)` (pointer hovering the toast stack) freezes all dismissal timers.
@MainActor
final class ToastCenter: ObservableObject {
    @Published private(set) var visible: [ToastItem] = []
    /// True while the standalone Settings window is key; routes the shared alert to that window.
    @Published var auxiliaryWindowIsKey = false
    private(set) var pending: [ToastItem] = []
    private(set) var isPaused = false

    let maxVisible: Int
    private let durationFor: (ToastKind) -> TimeInterval
    private var timers: [UUID: Task<Void, Never>] = [:]
    private var deadlines: [UUID: Date] = [:]
    private var remaining: [UUID: TimeInterval] = [:]

    init(maxVisible: Int = 3, durationFor: @escaping (ToastKind) -> TimeInterval = { $0.defaultDuration }) {
        self.maxVisible = max(1, maxVisible)
        self.durationFor = durationFor
    }

    func show(_ message: String, kind: ToastKind = .info) {
        let text = message.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }

        if let idx = visible.firstIndex(where: { $0.message == text && $0.kind == kind }) {
            visible[idx].repeatCount += 1
            schedule(visible[idx].id, after: durationFor(kind))
            announce(text)
            return
        }
        if let idx = pending.firstIndex(where: { $0.message == text && $0.kind == kind }) {
            pending[idx].repeatCount += 1
            return
        }

        let item = ToastItem(id: UUID(), message: text, kind: kind)
        if visible.count < maxVisible {
            present(item)
        } else {
            pending.append(item)
        }
    }

    func dismiss(_ id: UUID) {
        cancelTimer(id)
        remaining.removeValue(forKey: id)
        visible.removeAll { $0.id == id }
        pending.removeAll { $0.id == id }
        promotePending()
        if visible.isEmpty {
            // The hover-exit event may never arrive once the last toast vanishes under the pointer.
            isPaused = false
            remaining.removeAll()
        }
    }

    func dismissAll() {
        for id in timers.keys { timers[id]?.cancel() }
        timers.removeAll()
        deadlines.removeAll()
        remaining.removeAll()
        pending.removeAll()
        visible.removeAll()
        isPaused = false
    }

    /// Pauses (hover) or resumes the auto-dismiss timers, preserving each toast's remaining time.
    func setPaused(_ paused: Bool) {
        guard paused != isPaused else { return }
        if paused {
            let now = Date()
            for (id, deadline) in deadlines {
                remaining[id] = max(0, deadline.timeIntervalSince(now))
            }
            for task in timers.values { task.cancel() }
            timers.removeAll()
            deadlines.removeAll()
            isPaused = true
        } else {
            isPaused = false
            for item in visible {
                // Give the user a short grace period after the pointer leaves.
                let rest = max(1.0, remaining[item.id] ?? durationFor(item.kind))
                schedule(item.id, after: rest)
            }
            remaining.removeAll()
        }
    }

    // MARK: - Private

    private func present(_ item: ToastItem) {
        visible.append(item)
        announce(item.message)
        schedule(item.id, after: durationFor(item.kind))
    }

    private func promotePending() {
        while visible.count < maxVisible, !pending.isEmpty {
            present(pending.removeFirst())
        }
    }

    private func schedule(_ id: UUID, after seconds: TimeInterval) {
        cancelTimer(id)
        if isPaused {
            remaining[id] = seconds
            return
        }
        deadlines[id] = Date().addingTimeInterval(seconds)
        let nanos = UInt64(max(0, seconds) * 1_000_000_000)
        timers[id] = Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: nanos)
            guard !Task.isCancelled else { return }
            self?.dismiss(id)
        }
    }

    private func cancelTimer(_ id: UUID) {
        timers.removeValue(forKey: id)?.cancel()
        deadlines.removeValue(forKey: id)
    }

    private func announce(_ message: String) {
        AccessibilityNotification.Announcement(message).post()
    }
}
