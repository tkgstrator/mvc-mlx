import Foundation
@testable import MVCStudio
import XCTest

@MainActor
final class ToastCenterTests: XCTestCase {
    private func waitUntil(timeout: TimeInterval = 2.0, _ condition: () -> Bool) {
        let deadline = Date().addingTimeInterval(timeout)
        while !condition() && Date() < deadline {
            RunLoop.current.run(until: Date().addingTimeInterval(0.01))
        }
    }

    private func spin(_ seconds: TimeInterval) {
        RunLoop.current.run(until: Date().addingTimeInterval(seconds))
    }

    func testQueueCapsVisibleAndPromotesInFIFOOrder() {
        let center = ToastCenter(maxVisible: 3, durationFor: { _ in 60 })
        for i in 1 ... 5 { center.show("m\(i)", kind: .info) }
        XCTAssertEqual(center.visible.map(\.message), ["m1", "m2", "m3"])
        XCTAssertEqual(center.pending.map(\.message), ["m4", "m5"])

        center.dismiss(center.visible[1].id)
        XCTAssertEqual(center.visible.map(\.message), ["m1", "m3", "m4"])
        XCTAssertEqual(center.pending.map(\.message), ["m5"])
        center.dismissAll()
        XCTAssertTrue(center.visible.isEmpty && center.pending.isEmpty)
    }

    func testDeduplicatesIdenticalMessagesButNotDifferentKinds() {
        let center = ToastCenter(maxVisible: 1, durationFor: { _ in 60 })
        center.show("デバイスをスキャンしました", kind: .success)
        center.show("デバイスをスキャンしました", kind: .success)
        center.show("  デバイスをスキャンしました  ", kind: .success)
        XCTAssertEqual(center.visible.count, 1)
        XCTAssertEqual(center.visible[0].repeatCount, 3)

        center.show("デバイスをスキャンしました", kind: .error)
        center.show("queued", kind: .info)
        center.show("queued", kind: .info)
        XCTAssertEqual(center.pending.map(\.message), ["デバイスをスキャンしました", "queued"])
        XCTAssertEqual(center.pending[1].repeatCount, 2)

        center.show("   ", kind: .info)
        XCTAssertEqual(center.visible.count + center.pending.count, 3)
        center.dismissAll()
    }

    func testAutoDismissOrderFollowsPerKindDurations() {
        let center = ToastCenter(maxVisible: 3, durationFor: { $0 == .error ? 0.45 : 0.15 })
        center.show("error", kind: .error)
        center.show("ok", kind: .success)
        waitUntil { center.visible.map(\.message) == ["error"] }
        XCTAssertEqual(center.visible.map(\.message), ["error"], "short-lived success toast should go first")
        waitUntil { center.visible.isEmpty }
        XCTAssertTrue(center.visible.isEmpty)
    }

    func testDismissPromotesPendingAndStartsItsTimer() {
        let center = ToastCenter(maxVisible: 1, durationFor: { _ in 0.15 })
        center.show("a")
        center.show("b")
        XCTAssertEqual(center.visible.map(\.message), ["a"])
        waitUntil { center.visible.map(\.message) == ["b"] }
        XCTAssertEqual(center.visible.map(\.message), ["b"])
        waitUntil { center.visible.isEmpty }
        XCTAssertTrue(center.visible.isEmpty && center.pending.isEmpty)
    }

    func testHoverPauseFreezesDismissalAndResumeRestartsIt() {
        let center = ToastCenter(maxVisible: 3, durationFor: { _ in 0.15 })
        center.show("hover me")
        center.setPaused(true)
        spin(0.4)
        XCTAssertEqual(center.visible.map(\.message), ["hover me"], "paused toast must not auto-dismiss")

        // New toasts posted while paused also wait.
        center.show("posted while paused")
        spin(0.3)
        XCTAssertEqual(center.visible.count, 2)

        center.setPaused(false)
        XCTAssertFalse(center.isPaused)
        waitUntil(timeout: 3.0) { center.visible.isEmpty }
        XCTAssertTrue(center.visible.isEmpty)
    }

    func testManualDismissOfLastToastClearsPause() {
        let center = ToastCenter(maxVisible: 3, durationFor: { _ in 60 })
        center.show("x")
        center.setPaused(true)
        center.dismiss(center.visible[0].id)
        XCTAssertFalse(center.isPaused)
    }

    func testUserCancellationClassification() {
        XCTAssertTrue(StudioViewModel.isUserCancellation(CancellationError()))
        XCTAssertTrue(StudioViewModel.isUserCancellation(NSError(domain: NSURLErrorDomain, code: NSURLErrorCancelled)))
        XCTAssertTrue(StudioViewModel.isUserCancellation(NSError(domain: NSCocoaErrorDomain, code: NSUserCancelledError)))
        XCTAssertFalse(StudioViewModel.isUserCancellation(NSError(domain: "MVCStudio", code: 303)))

        let cancelled = VirtualMicManager.error(fromAppleScriptErrorInfo: [
            NSAppleScript.errorNumber: NSNumber(value: -128),
            NSAppleScript.errorMessage: "User canceled.",
        ])
        XCTAssertTrue(StudioViewModel.isUserCancellation(cancelled))
        let failed = VirtualMicManager.error(fromAppleScriptErrorInfo: [
            NSAppleScript.errorNumber: NSNumber(value: 1),
            NSAppleScript.errorMessage: "rm: Operation not permitted",
        ])
        XCTAssertFalse(StudioViewModel.isUserCancellation(failed))
        XCTAssertEqual((failed as NSError).localizedDescription, "rm: Operation not permitted")
    }

    func testRescanAlwaysShowsFeedbackToast() {
        let vm = StudioViewModel()
        vm.toasts.dismissAll()
        vm.rescanDevices()
        vm.rescanDevices()
        XCTAssertEqual(vm.toasts.visible.count, 1)
        XCTAssertTrue(vm.toasts.visible[0].message.hasPrefix("デバイスをスキャンしました"))
        XCTAssertEqual(vm.toasts.visible[0].kind, .success)
        XCTAssertEqual(vm.toasts.visible[0].repeatCount, 2)
        vm.toasts.dismissAll()
    }

    func testPresentErrorUsesAlertThenFallsBackToToast() {
        let vm = StudioViewModel()
        vm.toasts.dismissAll()
        vm.alert = nil
        vm.presentError("A", "first")
        XCTAssertEqual(vm.alert?.title, "A")
        vm.presentError("B", "second")
        XCTAssertEqual(vm.alert?.title, "A", "an alert being read must not be replaced")
        XCTAssertEqual(vm.toasts.visible.last?.kind, .error)
        vm.alert = nil
        vm.toasts.dismissAll()
    }
}
