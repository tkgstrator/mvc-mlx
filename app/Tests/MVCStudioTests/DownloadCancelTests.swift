import Foundation
@testable import MVCStudio
import XCTest

/// Cancelling a download must return the item to its on-disk state (never leave a stuck progress bar),
/// and a LoRA voice must keep its base association when only label/icon are edited.
final class DownloadCancelTests: XCTestCase {
    private var tmpDir: URL!

    override func setUpWithError() throws {
        tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("mvc-cancel-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: tmpDir)
    }

    @MainActor
    func testCancelReleasesDownloadingStateToNotInstalled() {
        let cache = tmpDir.appendingPathComponent("models.cache.json")
        let mgr = ModelDownloadManager(weightsDirectory: tmpDir, manifestCacheURL: cache)
        guard let spec = mgr.items.first else { return XCTFail("catalog is empty") }
        mgr.states[spec.id] = .downloading(progress: 0.4, writtenMB: 10, totalMB: 25)
        XCTAssertTrue(mgr.states[spec.id]?.isDownloading == true)

        mgr.cancel(itemID: spec.id)

        XCTAssertFalse(mgr.states[spec.id]?.isDownloading == true, "cancel must not leave a permanent progress state")
        XCTAssertEqual(mgr.states[spec.id], .notInstalled)
    }

    @MainActor
    func testCancelKeepsInstalledFileInstalled() throws {
        let cache = tmpDir.appendingPathComponent("models.cache.json")
        let mgr = ModelDownloadManager(weightsDirectory: tmpDir, manifestCacheURL: cache)
        guard let spec = mgr.items.first else { return XCTFail("catalog is empty") }
        try Data(repeating: 1, count: 2 * 1024 * 1024).write(to: tmpDir.appendingPathComponent(spec.filename))
        mgr.states[spec.id] = .downloading(progress: 0.1, writtenMB: 1, totalMB: 25)

        mgr.cancel(itemID: spec.id)

        XCTAssertTrue(mgr.states[spec.id]?.isInstalled == true, "an already-present file is shown as installed again")
    }

    @MainActor
    func testCancelCustomDownloadResetsCustomState() {
        let cache = tmpDir.appendingPathComponent("models.cache.json")
        let mgr = ModelDownloadManager(weightsDirectory: tmpDir, manifestCacheURL: cache)
        mgr.customDirectState = .downloading(progress: 0.2, writtenMB: 2, totalMB: 10)
        mgr.cancel(itemID: "__custom__")
        XCTAssertEqual(mgr.customDirectState, .notInstalled)
    }
}
