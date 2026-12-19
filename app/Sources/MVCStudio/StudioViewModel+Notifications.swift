import Foundation

/// User-facing notification helpers: transient results go to `toasts`,
/// errors the user must acknowledge go to the single `alert` slot.
extension StudioViewModel {
    /// Presents an error alert. If an alert is already on screen the new error is shown
    /// as an error toast instead of silently replacing the one being read.
    func presentError(_ title: String, _ message: String) {
        appendLog("\(title): \(message)")
        if alert == nil {
            alert = AppAlert(title: title, message: message)
        } else {
            toasts.show("\(title): \(message)", kind: .error)
        }
    }

    /// "再スキャン" — always gives visible feedback, even if nothing changed.
    func rescanDevices() {
        refreshDevices()
        toasts.show("デバイスをスキャンしました（入力 \(inputDevices.count) 件 / 出力 \(outputDevices.count) 件）", kind: .success)
    }

    /// Wires downloader failure callbacks into toasts (the setup screen already shows failures inline).
    func bindDownloaderNotifications() {
        downloader.onDownloadFailed = { [weak self] itemID, message in
            guard let self, !self.needsInitialSetup else { return }
            let name = self.downloader.items.first(where: { $0.id == itemID })?.name ?? itemID
            self.toasts.show("\(name) のダウンロードに失敗しました: \(message)", kind: .error)
        }
    }

    /// Settings › ベースモデル › 更新
    func refreshModelCatalog() async {
        if await downloader.refreshManifest() {
            toasts.show("モデル一覧を更新しました（\(downloader.items.count) 件）", kind: .success)
        } else {
            toasts.show("モデル一覧を取得できませんでした。キャッシュ済みの一覧を使用します。", kind: .error)
        }
    }

    /// Returns true when `error` represents a deliberate user cancellation that must stay silent.
    nonisolated static func isUserCancellation(_ error: Error) -> Bool {
        if error is CancellationError { return true }
        let ns = error as NSError
        if ns.domain == NSCocoaErrorDomain && ns.code == NSUserCancelledError { return true }
        if ns.domain == NSURLErrorDomain && ns.code == NSURLErrorCancelled { return true }
        return false
    }
}
