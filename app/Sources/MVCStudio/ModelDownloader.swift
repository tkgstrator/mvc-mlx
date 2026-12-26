import CryptoKit
import Foundation
import MVCInference

public struct ModelManifest: Codable, Equatable, Sendable {
    public let schemaVersion: Int
    public let updatedAt: String
    public let models: [BaseModelSpec]

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case updatedAt = "updated_at"
        case models
    }
}

public struct BaseModelSpec: Codable, Identifiable, Hashable, Sendable {
    public let id: String
    public let name: String
    public let filename: String
    public let subtitle: String
    public let sizeHint: String
    public let license: String
    public let category: String
    public let required: Bool
    public let hfRepo: String?
    public let hfPath: String?
    public let url: String
    public let sha256: String?

    enum CodingKeys: String, CodingKey {
        case id, name, filename, subtitle, license, category, required, url, sha256
        case sizeHint = "size_hint"
        case hfRepo = "hf_repo"
        case hfPath = "hf_path"
    }

    public func resolveURL() -> URL? {
        if let direct = ModelDownloadManager.normalizeHuggingFaceURL(url) {
            return direct
        }
        guard let repo = hfRepo, let path = hfPath else { return nil }
        let encodedPath = path.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? path
        return URL(string: "https://huggingface.co/\(repo)/resolve/main/\(encodedPath)?download=true")
    }
}

public enum BaseModelCatalog {
    public static let defaultManifestURL = "https://raw.githubusercontent.com/tkgstrator/mvc-mlx/main/models.json"
    public static let releaseManifestURL = "https://github.com/tkgstrator/mvc-mlx/releases/latest/download/models.json"

    /// Legacy English VCTK base. Provenance-less (pre-multi-base) LoRA adapters are bound strictly to this file.
    public static let legacyBaseFilename = MVCBaseCatalog.legacyFilename
    /// Japanese 48 kHz base: the required catalog base, preferred for LoRA training (see `knownBaseFilenames`).
    public static let japaneseBaseFilename = MVCBaseCatalog.japaneseFilename
    /// Every checkpoint that may serve as a LoRA training / adapter base, in preference order (newest first).
    /// This is the ONLY set `startLoRATraining()` may pick a training base from (never a merged LoRA voice).
    public static let knownBaseFilenames: [String] = MVCBaseCatalog.knownFilenames
    public static let contentFrontendFilename = MVCBaseCatalog.contentFrontendFilename
    public static let pitchFrontendFilename = MVCBaseCatalog.pitchFrontendFilename

    /// First INSTALLED-AND-VALID known base in `dir` (JP preferred, then legacy): a regular file with a valid `.safetensors`
    /// header that is not a LoRA adapter and carries the required v6 tensors. A corrupt / truncated / partial JP file is
    /// skipped so a valid installed legacy base still serves. Shared by engine launch checks and LoRA training.
    /// Header-only (cached by file identity); safe to call off the main actor.
    public static func firstUsableKnownBase(in dir: URL) -> URL? {
        for name in knownBaseFilenames {
            let url = dir.appendingPathComponent(name)
            if SafetensorsHeader.isUsableBase(url: url) { return url }
        }
        return nil
    }

    /// Built-in offline fallback used only before the first remote manifest fetch succeeds.
    /// Mirrors the repo-root `models.json`. The legacy base stays listed as optional for adapters trained on it.
    public static let fallbackItems: [BaseModelSpec] = [
        BaseModelSpec(
            id: "mvc_v6_base_jp_48k",
            name: "MVC v6 Base JP (48 kHz)",
            filename: "mvc_v6_base_jp_48k.safetensors",
            subtitle: "48 kHz Japanese continual-pretrained VITS Flow + 512ch NSF-HiFiGAN ContPhase (.safetensors)",
            sizeHint: "77.0 MB",
            license: "MIT",
            category: "base",
            required: true,
            hfRepo: "ultemica/mvc-mlx",
            hfPath: "mvc_v6_base_jp_48k.safetensors",
            url: "https://huggingface.co/ultemica/mvc-mlx/resolve/main/mvc_v6_base_jp_48k.safetensors?download=true",
            sha256: "cd7c72bb3280eb576ae8f38a9a4154760561d4d377575492c697ba17bc94da7e",
        ),
        BaseModelSpec(
            id: "mvc_v6_base_48k",
            name: "MVC v6 Base (48 kHz)",
            filename: "mvc_v6_base_48k.safetensors",
            subtitle: "48 kHz VITS Flow + 512ch NSF-HiFiGAN ContPhase (.safetensors)",
            sizeHint: "77.0 MB",
            license: "MIT",
            category: "base",
            required: false,
            hfRepo: "ultemica/mvc-mlx",
            hfPath: "mvc_v6_base_48k.safetensors",
            url: "https://huggingface.co/ultemica/mvc-mlx/resolve/main/mvc_v6_base_48k.safetensors?download=true",
            sha256: "32f02f34b93e231c8c25078e141c331b209a25b283cad2f094f9d144aba04d41",
        ),
        BaseModelSpec(
            id: "content_student_v3",
            name: "ContentStudent-v3",
            filename: "content_student_v3.safetensors",
            subtitle: "10.4M causal Transformer (20/40 ms lookahead, 768d, .safetensors)",
            sizeHint: "36.0 MB",
            license: "MIT",
            category: "frontend",
            required: true,
            hfRepo: "ultemica/mvc-mlx",
            hfPath: "content_student_v3.safetensors",
            url: "https://huggingface.co/ultemica/mvc-mlx/resolve/main/content_student_v3.safetensors?download=true",
            sha256: "af8159c872300d8ba8cbd51aec589ebc3e8aacc3436b8cb4fda097801fc77bd2",
        ),
        BaseModelSpec(
            id: "rmvpe_student",
            name: "RMVPEStudent",
            filename: "rmvpe_student.safetensors",
            subtitle: "3.16M causal pitch & voicing frontend (20 ms lookahead, .safetensors)",
            sizeHint: "6.0 MB",
            license: "MIT",
            category: "frontend",
            required: true,
            hfRepo: "ultemica/mvc-mlx",
            hfPath: "rmvpe_student.safetensors",
            url: "https://huggingface.co/ultemica/mvc-mlx/resolve/main/rmvpe_student.safetensors?download=true",
            sha256: "199e7b083028e7880aea002df7b1aa0a121920c88cbeee1110f03414476c8980",
        ),
    ]
}

public enum ModelDownloadState: Equatable, Sendable {
    case notInstalled
    case downloading(progress: Double, writtenMB: Double, totalMB: Double)
    case installed(sizeMB: Double)
    case failed(String)

    public var isInstalled: Bool {
        if case .installed = self { return true }
        return false
    }

    public var isDownloading: Bool {
        if case .downloading = self { return true }
        return false
    }
}

private final class DownloadDelegateBridge: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    var onProgress: ((URLSessionDownloadTask, Int64, Int64) -> Void)?
    var onFinished: ((URLSessionDownloadTask, URL) -> Void)?
    var onCompleted: ((URLSessionTask, Error?) -> Void)?

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64,
    ) {
        onProgress?(downloadTask, totalBytesWritten, totalBytesExpectedToWrite)
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        onFinished?(downloadTask, location)
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        onCompleted?(task, error)
    }
}

/// Manages remote `models.json` catalog syncing and Hugging Face downloads with progress, cancel, and SHA-256 checks.
@MainActor
public final class ModelDownloadManager: ObservableObject {
    @Published public var items: [BaseModelSpec] = BaseModelCatalog.fallbackItems
    @Published public var states: [String: ModelDownloadState] = [:]
    @Published public var manifestURLText: String =
        UserDefaults.standard.string(forKey: "mvc.manifestURL") ?? BaseModelCatalog.defaultManifestURL
    @Published public var manifestStatus: String = "Cached catalog"
    @Published public var isSyncingManifest: Bool = false
    @Published public var customDirectURL: String = ""
    @Published public var customDirectState: ModelDownloadState = .notInstalled
    @Published public var hfToken: String = ""

    public var weightsDirectory: URL
    public let manifestCacheURL: URL
    private let bridge = DownloadDelegateBridge()
    private var session: URLSession!
    private var activeTasks: [Int: (itemID: String, destURL: URL, expectedSHA256: String?)] = [:]
    private var taskByItemID: [String: URLSessionDownloadTask] = [:]

    public init(weightsDirectory: URL? = nil, manifestCacheURL: URL? = nil) {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory())
        let studioDir = appSupport.appendingPathComponent("MVCStudio", isDirectory: true)
        if let weightsDirectory {
            self.weightsDirectory = weightsDirectory
        } else {
            self.weightsDirectory = studioDir.appendingPathComponent("weights", isDirectory: true)
        }
        self.manifestCacheURL = manifestCacheURL ?? studioDir.appendingPathComponent("models.cache.json")
        try? FileManager.default.createDirectory(at: self.weightsDirectory, withIntermediateDirectories: true)
        try? FileManager.default.createDirectory(at: self.manifestCacheURL.deletingLastPathComponent(), withIntermediateDirectories: true)

        let cfg = URLSessionConfiguration.default
        cfg.timeoutIntervalForRequest = 60
        cfg.timeoutIntervalForResource = 3600
        session = URLSession(configuration: cfg, delegate: bridge, delegateQueue: nil)

        bridge.onProgress = { [weak self] task, written, expected in
            Task { @MainActor [weak self] in
                self?.handleProgress(taskID: task.taskIdentifier, written: written, expected: expected)
            }
        }
        bridge.onFinished = { [weak self] task, tempLocation in
            let stableTmp = FileManager.default.temporaryDirectory
                .appendingPathComponent("mvc-dl-\(UUID().uuidString).part")
            do {
                try FileManager.default.copyItem(at: tempLocation, to: stableTmp)
                Task { @MainActor [weak self] in
                    self?.handleFinished(task: task, copiedTempURL: stableTmp)
                }
            } catch {
                Task { @MainActor [weak self] in
                    self?.handleFailure(taskID: task.taskIdentifier, message: error.localizedDescription)
                }
            }
        }
        bridge.onCompleted = { [weak self] task, error in
            if let error {
                let ns = error as NSError
                let cancelled = ns.domain == NSURLErrorDomain && ns.code == NSURLErrorCancelled
                Task { @MainActor [weak self] in
                    self?.handleFailure(taskID: task.taskIdentifier, message: error.localizedDescription, cancelled: cancelled)
                }
            }
        }

        loadCachedManifest()
        refreshInstalledStates()
    }

    public func setWeightsDirectory(_ dir: URL) {
        weightsDirectory = dir
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        refreshInstalledStates()
    }

    public func persistManifestURL() {
        UserDefaults.standard.set(manifestURLText, forKey: "mvc.manifestURL")
    }

    public func loadCachedManifest() {
        guard let data = try? Data(contentsOf: manifestCacheURL),
              let manifest = try? JSONDecoder().decode(ModelManifest.self, from: data),
              !manifest.models.isEmpty
        else {
            items = BaseModelCatalog.fallbackItems
            manifestStatus = "Built-in catalog (\(items.count) models)"
            return
        }
        items = manifest.models
        manifestStatus = "Cached · \(manifest.models.count) models (\(manifest.updatedAt.prefix(10)))"
    }

    /// Fetches the latest `models.json` manifest from GitHub / Release without requiring an app update.
    /// Returns `true` when the remote catalog was fetched and applied.
    @discardableResult
    public func refreshManifest() async -> Bool {
        persistManifestURL()
        let raw = manifestURLText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let url = URL(string: raw) else {
            manifestStatus = "Invalid manifest URL"
            return false
        }
        isSyncingManifest = true
        defer { isSyncingManifest = false }

        do {
            var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 15)
            req.setValue("MVCStudio/0.1.2", forHTTPHeaderField: "User-Agent")
            let (data, resp) = try await URLSession.shared.data(for: req)
            if let http = resp as? HTTPURLResponse, !(200 ..< 300).contains(http.statusCode) {
                manifestStatus = "Sync failed (HTTP \(http.statusCode)) — using cached catalog"
                return false
            }
            let manifest = try JSONDecoder().decode(ModelManifest.self, from: data)
            guard !manifest.models.isEmpty else {
                manifestStatus = "Remote manifest empty — keeping cached catalog"
                return false
            }
            try? data.write(to: manifestCacheURL, options: .atomic)
            items = manifest.models
            manifestStatus = "Synced · \(manifest.models.count) models (\(manifest.updatedAt.prefix(10)))"
            refreshInstalledStates()
            return true
        } catch {
            manifestStatus = "Offline/error — using cached catalog (\(items.count) models)"
            return false
        }
    }

    public var onAllRequiredInstalled: (() -> Void)?
    /// Called on the main actor whenever a download ends in `.failed` (never for user cancellation).
    public var onDownloadFailed: ((_ itemID: String, _ message: String) -> Void)?

    public var requiredItems: [BaseModelSpec] {
        items.filter(\.required)
    }

    private func isOnDisk(_ filename: String) -> Bool {
        (Self.fileSizeMB(at: weightsDirectory.appendingPathComponent(filename)) ?? 0) > 0.001
    }

    private func isUsableBaseOnDisk(_ filename: String) -> Bool {
        SafetensorsHeader.isUsableBase(url: weightsDirectory.appendingPathComponent(filename))
    }

    /// `true` when ANY VALID base checkpoint (a known base filename, or any catalog item of category `base`) is installed.
    /// A corrupt / truncated file of that name does not count.
    public var hasAnyInstalledBaseModel: Bool {
        if BaseModelCatalog.knownBaseFilenames.contains(where: isUsableBaseOnDisk) { return true }
        return items.contains { $0.category == "base" && isUsableBaseOnDisk($0.filename) }
    }

    /// Both causal frontends are installed.
    public var hasRequiredFrontends: Bool {
        isOnDisk(BaseModelCatalog.contentFrontendFilename) && isOnDisk(BaseModelCatalog.pitchFrontendFilename)
    }

    /// Enough is installed to run the engine (any valid base + both frontends), even when the catalog now
    /// lists a newer required base that has not been downloaded yet (offline / legacy installs keep working).
    public var canRunWithInstalledModels: Bool {
        hasRequiredFrontends && hasAnyInstalledBaseModel
    }

    /// The preferred (newest) catalog base is listed but not installed while an older base is — drives the
    /// non-blocking "new base model available" upgrade banner.
    public var isNewerBaseModelAvailable: Bool {
        guard let preferred = BaseModelCatalog.knownBaseFilenames.first,
              items.contains(where: { $0.filename == preferred && $0.category == "base" }),
              !isUsableBaseOnDisk(preferred) else { return false }
        return hasAnyInstalledBaseModel
    }

    public var missingRequiredCount: Int {
        requiredItems.filter { spec in
            !(states[spec.id]?.isInstalled ?? false)
        }.count
    }

    public var hasAnyFailedRequired: Bool {
        requiredItems.contains { spec in
            if case .failed = states[spec.id] { return true }
            return false
        }
    }

    public var isDownloadingAnyRequired: Bool {
        requiredItems.contains { spec in
            states[spec.id]?.isDownloading == true
        }
    }

    public var overallRequiredMB: (downloaded: Double, total: Double) {
        var downloaded = 0.0
        var total = 0.0
        for spec in requiredItems {
            let est = Self.parseSizeHintMB(spec.sizeHint) ?? 1.0
            switch states[spec.id] ?? .notInstalled {
                case let .installed(sizeMB):
                    let sz = max(sizeMB, 0.01)
                    downloaded += sz
                    total += sz
                case let .downloading(progress, writtenMB, totalMB):
                    if totalMB > 0 {
                        downloaded += min(writtenMB, totalMB)
                        total += totalMB
                    } else {
                        downloaded += est * min(1.0, max(0.0, progress))
                        total += est
                    }
                case .notInstalled, .failed:
                    total += est
            }
        }
        return (downloaded, total)
    }

    public var overallRequiredProgress: Double {
        let stats = overallRequiredMB
        guard stats.total > 0 else { return 1.0 }
        return min(1.0, max(0.0, stats.downloaded / stats.total))
    }

    private nonisolated static func parseSizeHintMB(_ hint: String) -> Double? {
        let cleaned = hint
            .replacingOccurrences(of: "~", with: "")
            .replacingOccurrences(of: "MB", with: "", options: .caseInsensitive)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return Double(cleaned)
    }

    public func refreshInstalledStates() {
        for spec in items {
            if states[spec.id]?.isDownloading == true { continue }
            let dst = weightsDirectory.appendingPathComponent(spec.filename)
            if let sizeMB = Self.fileSizeMB(at: dst), sizeMB > 0.001 {
                states[spec.id] = .installed(sizeMB: sizeMB)
            } else {
                states[spec.id] = .notInstalled
            }
        }
    }

    public func download(_ spec: BaseModelSpec) {
        guard let url = spec.resolveURL() else {
            setState(itemID: spec.id, state: .failed("models.json のモデル URL が不正です"))
            return
        }
        let dest = weightsDirectory.appendingPathComponent(spec.filename)
        startDownload(itemID: spec.id, url: url, destURL: dest, expectedSHA256: spec.sha256)
    }

    /// Downloads every missing catalog item INCLUDING optional (`required: false`) ones, e.g. the legacy base.
    /// Backs the explicit "すべて取得" button in Settings. Initial setup must use `downloadMissingRequired()`.
    public func downloadAllMissing() {
        downloadMissing(items)
    }

    /// Downloads only the missing `required` items (skips optional/legacy models). Used by initial setup.
    public func downloadMissingRequired() {
        downloadMissing(requiredItems)
    }

    private func downloadMissing(_ specs: [BaseModelSpec]) {
        for spec in specs {
            if !(states[spec.id]?.isInstalled ?? false) && !(states[spec.id]?.isDownloading ?? false) {
                download(spec)
            }
        }
    }

    public func downloadCustomHF(urlString: String) {
        let trimmed = urlString.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let url = Self.normalizeHuggingFaceURL(trimmed) else {
            customDirectState = .failed("有効な Hugging Face URL を入力してください")
            return
        }
        let rawName = url.lastPathComponent.isEmpty ? "custom_model.safetensors" : url.lastPathComponent
        let dest = weightsDirectory.appendingPathComponent(rawName)
        startDownload(itemID: "__custom__", url: url, destURL: dest, expectedSHA256: nil)
    }

    public func cancel(itemID: String) {
        if let task = taskByItemID.removeValue(forKey: itemID) {
            activeTasks.removeValue(forKey: task.taskIdentifier)
            task.cancel()
        }
        restoreOnDiskState(itemID: itemID)
    }

    /// Drops a stale `.downloading` state (its task is gone) and re-derives every state from disk.
    /// `refreshInstalledStates()` deliberately skips `.downloading` items, so the cancelled item must be
    /// released first or its progress indicator would stay on screen forever.
    private func restoreOnDiskState(itemID: String) {
        if itemID == "__custom__" {
            customDirectState = .notInstalled
            return
        }
        if states[itemID]?.isDownloading == true { states[itemID] = .notInstalled }
        refreshInstalledStates()
    }

    public func startDownload(itemID: String, url: URL, destURL: URL, expectedSHA256: String?) {
        cancel(itemID: itemID)
        try? FileManager.default.createDirectory(at: destURL.deletingLastPathComponent(), withIntermediateDirectories: true)

        var req = URLRequest(url: url)
        req.setValue("MVCStudio/0.1.2", forHTTPHeaderField: "User-Agent")
        let token = hfToken.trimmingCharacters(in: .whitespacesAndNewlines)
        if !token.isEmpty {
            req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }

        let task = session.downloadTask(with: req)
        activeTasks[task.taskIdentifier] = (itemID: itemID, destURL: destURL, expectedSHA256: expectedSHA256)
        taskByItemID[itemID] = task
        setState(itemID: itemID, state: .downloading(progress: 0, writtenMB: 0, totalMB: 0))
        task.resume()
    }

    private func setState(itemID: String, state: ModelDownloadState) {
        if itemID == "__custom__" {
            customDirectState = state
        } else {
            states[itemID] = state
        }
        if case let .failed(message) = state {
            onDownloadFailed?(itemID, message)
        }
    }

    private func handleProgress(taskID: Int, written: Int64, expected: Int64) {
        guard let meta = activeTasks[taskID] else { return }
        let wMB = Double(written) / (1024.0 * 1024.0)
        let tMB = expected > 0 ? Double(expected) / (1024.0 * 1024.0) : 0
        let prog = expected > 0 ? min(1.0, max(0.0, Double(written) / Double(expected))) : 0
        setState(itemID: meta.itemID, state: .downloading(progress: prog, writtenMB: wMB, totalMB: tMB))
    }

    private func handleFinished(task: URLSessionDownloadTask, copiedTempURL: URL) {
        defer { try? FileManager.default.removeItem(at: copiedTempURL) }
        guard let meta = activeTasks.removeValue(forKey: task.taskIdentifier) else { return }
        taskByItemID.removeValue(forKey: meta.itemID)

        if let http = task.response as? HTTPURLResponse, !(200 ..< 300).contains(http.statusCode) {
            let msg = http.statusCode == 404
                ? "HTTP 404 (Hugging Face に未配置 — models.json または URL を確認してください)"
                : "HTTP \(http.statusCode)"
            setState(itemID: meta.itemID, state: .failed(msg))
            return
        }

        do {
            if let expected = meta.expectedSHA256?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
               !expected.isEmpty
            {
                let actual = try Self.sha256Hex(of: copiedTempURL)
                guard actual == expected else {
                    setState(itemID: meta.itemID, state: .failed("SHA-256 mismatch (expected \(expected.prefix(8))..., got \(actual.prefix(8))...)"))
                    return
                }
            }
            try FileManager.default.createDirectory(at: meta.destURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            if FileManager.default.fileExists(atPath: meta.destURL.path) {
                try FileManager.default.removeItem(at: meta.destURL)
            }
            try FileManager.default.moveItem(at: copiedTempURL, to: meta.destURL)
            let sizeMB = Self.fileSizeMB(at: meta.destURL) ?? 0
            setState(itemID: meta.itemID, state: .installed(sizeMB: sizeMB))
            if meta.itemID != "__custom__", missingRequiredCount == 0 {
                onAllRequiredInstalled?()
            }
        } catch {
            setState(itemID: meta.itemID, state: .failed(error.localizedDescription))
        }
    }

    private func handleFailure(taskID: Int, message: String, cancelled: Bool = false) {
        guard let meta = activeTasks.removeValue(forKey: taskID) else { return }
        taskByItemID.removeValue(forKey: meta.itemID)
        // A deliberate cancel is never an error (silent; just restore the on-disk state).
        // Detected by the typed URL error code only — never by matching localized text.
        if cancelled {
            restoreOnDiskState(itemID: meta.itemID)
            return
        }
        setState(itemID: meta.itemID, state: .failed(message))
    }

    /// Converts standard Hugging Face blob URLs (`.../blob/main/...`) into direct download `resolve/main` URLs.
    public nonisolated static func normalizeHuggingFaceURL(_ raw: String) -> URL? {
        guard !raw.isEmpty else { return nil }
        let normalized = raw.replacingOccurrences(of: "/blob/", with: "/resolve/")
        guard let url = URL(string: normalized),
              let scheme = url.scheme?.lowercased(),
              scheme == "https" || scheme == "http" || scheme == "file"
        else {
            return nil
        }
        return url
    }

    public nonisolated static func sha256Hex(of url: URL) throws -> String {
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        let digest = SHA256.hash(data: data)
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    public nonisolated static func fileSizeMB(at url: URL) -> Double? {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let bytes = attrs[.size] as? NSNumber
        else {
            return nil
        }
        return bytes.doubleValue / (1024.0 * 1024.0)
    }
}
