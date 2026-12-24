import AppKit
import Combine
import Foundation
import MVCInference
import SwiftUI

enum ActiveSheet: Identifiable {
    case addModel
    case editModel(VoiceModelProfile)
    case trainLoRA

    var id: String {
        switch self {
        case .addModel: return "addModel"
        case .editModel(let p): return "editModel-\(p.id.uuidString)"
        case .trainLoRA: return "trainLoRA"
        }
    }
}

enum RootRoute: String, CaseIterable, Identifiable {
    case live = "ライブ"
    case convert = "ファイル変換"
    case settings = "設定"
    var id: String { rawValue }
}

public struct FileConversionResult: Sendable {
    public let samples: [Float]
    public let wavData: Data
    public let computeMs: Double
    public let rtf: Double
    public let sampleRate: Int
}

@MainActor
final class StudioViewModel: ObservableObject {
    @Published var route: RootRoute = .live
    @Published var activeSheet: ActiveSheet?

    @Published var weightsDirectory: String = UserDefaults.standard.string(forKey: "mvc.weightsDir") ?? ""
    @Published var isEngineLoaded = false
    @Published var isLoadingEngine = false
    @Published var isRunningInitialSetup = false
    @Published var didSkipInitialSetup = false
    @Published var initialSetupError: String?
    @Published var activeVoiceKey: String?
    @Published var latencyModeMs: Int = LiveDefaults.latencyModeMs
    @Published var bypass: Bool = false

    @Published var profiles: [VoiceModelProfile] = []
    @Published var devices: [AudioDeviceInfo] = []
    @Published var selectedInputDeviceID: UInt32 = 0
    @Published var selectedOutputDeviceID: UInt32 = 0
    @Published var selectedMonitorDeviceID: UInt32 = 0
    @Published var monitorEnabled: Bool = false
    @Published var isVirtualMicInstalled: Bool = false
    @Published var isVirtualMicActive: Bool = false

    // User notifications: transient toasts + a single acknowledgement alert slot.
    let toasts = ToastCenter()
    @Published var alert: AppAlert?

    // Live DSP controls
    @Published var pitchSemitones: Double = LiveDefaults.pitchSemitones
    @Published var targetHz: Double = LiveDefaults.targetHz
    @Published var noiseGateDb: Double = LiveDefaults.noiseGateDb

    // File & Batch conversion state
    @Published var exportFormat: AudioExportFormat = .wav24
    @Published var selectedFileURL: URL?
    @Published var convertedResult: FileConversionResult?
    @Published var batchInputFolderURL: URL?
    @Published var batchOutputFolderURL: URL?
    @Published var batchDiscoveredFiles: [URL] = []
    @Published var batchCompletedCount: Int = 0
    @Published var batchTotalCount: Int = 0
    @Published var batchCurrentFile: String = ""
    @Published var isConverting = false
    @Published var statusNote = "Ready"
    private var batchTask: Task<Void, Never>?

    // Diagnostics & in-process logs (zero Python server)
    @Published var logLines: [String] = []
    /// Rolling per-chunk compute times for the p50/p95 diagnostics. Deliberately NOT `@Published`:
    /// it changes up to 50×/s and would invalidate every view observing the view model each time.
    /// `onChunkLatency` announces changes at most every `latencyPublishInterval` instead.
    var latencyHistoryMs: [Double] = []
    private var lastLatencyAnnounce: TimeInterval = 0
    private let latencyPublishInterval: TimeInterval = 0.5

    // Pure Swift Apple Silicon MLX LoRA training state
    @Published var loraFolderURL: URL?
    @Published var loraDiscoveredCount: Int = 0
    @Published var loraVoiceLabel: String = ""
    @Published var loraIcon: VoiceIconKind = .symbol("sparkles")
    @Published var loraConfig = MVCLoRATrainingConfig.recommendedV2
    @Published var isTrainingLoRA = false
    @Published var loraProgress: MVCLoRAProgress?
    @Published var loraResult: MVCLoRATrainingResult?
    private var loraTrainer: MVCLoRATrainer?

    let engine = MVCEngine()
    let audio = LiveAudioEngine()
    let profileStore = VoiceProfileStore()
    let downloader: ModelDownloadManager
    /// Voices left out of the engine because their required base is missing / mismatched (voice key -> reason).
    @Published var skippedVoices: [String: String] = [:]
    private var cancellables: Set<AnyCancellable> = []
    private var initialSetupTask: Task<Void, Never>?

    var needsInitialSetup: Bool {
        guard !isEngineLoaded && !didSkipInitialSetup else { return false }
        if isRunningInitialSetup { return true }
        // Non-blocking migration: any valid installed base + both frontends can run the engine, so a newly
        // required (newer) base never traps offline / legacy users in the setup screen.
        return downloader.missingRequiredCount > 0 && !downloader.canRunWithInstalledModels
    }

    /// A newer catalog base is available while only an older one is installed (Settings › Base Models banner).
    var isNewBaseModelAvailable: Bool { downloader.isNewerBaseModelAvailable }

    /// - Parameter downloader: injected model manager (tests); `nil` uses the app-wide default and its persisted directory.
    init(downloader injected: ModelDownloadManager? = nil) {
        downloader = injected ?? ModelDownloadManager()
        profiles = profileStore.loadProfiles()
        if injected != nil {
            weightsDirectory = downloader.weightsDirectory.path
        } else if !weightsDirectory.isEmpty {
            downloader.setWeightsDirectory(URL(fileURLWithPath: weightsDirectory))
        } else {
            weightsDirectory = downloader.weightsDirectory.path
        }
        downloader.objectWillChange
            .sink { [weak self] _ in
                self?.objectWillChange.send()
            }
            .store(in: &cancellables)
        downloader.onAllRequiredInstalled = { [weak self] in
            self?.finishInitialSetupAndLoadEngine()
        }
        bindDownloaderNotifications()
        refreshDevices()
        audio.onChunkLatency = { [weak self] ms in
            guard let self else { return }
            self.latencyHistoryMs.append(ms)
            if self.latencyHistoryMs.count > 200 {
                self.latencyHistoryMs.removeFirst(self.latencyHistoryMs.count - 200)
            }
            let now = ProcessInfo.processInfo.systemUptime
            if now - self.lastLatencyAnnounce >= self.latencyPublishInterval {
                self.lastLatencyAnnounce = now
                self.objectWillChange.send()
            }
        }
    }

    var inputDevices: [AudioDeviceInfo] { devices.filter(\.hasInput) }
    var outputDevices: [AudioDeviceInfo] { devices.filter(\.hasOutput) }

    var p50LatencyMs: Double {
        let arr = latencyHistoryMs
        guard !arr.isEmpty else { return audio.metrics.computeMs }
        let s = arr.sorted()
        return s[s.count / 2]
    }

    var p95LatencyMs: Double {
        let arr = latencyHistoryMs
        guard !arr.isEmpty else { return audio.metrics.computeMs }
        let s = arr.sorted()
        return s[min(s.count - 1, Int(Double(s.count) * 0.95))]
    }

    func appendLog(_ message: String) {
        let ts = Self.timeFormatter.string(from: Date())
        logLines.append("[\(ts)] \(message)")
        if logLines.count > 120 { logLines.removeFirst(logLines.count - 120) }
    }

    func persistSettings() {
        UserDefaults.standard.set(weightsDirectory, forKey: "mvc.weightsDir")
        if !weightsDirectory.isEmpty {
            downloader.setWeightsDirectory(URL(fileURLWithPath: weightsDirectory))
        }
    }

    func refreshDevices() {
        devices = AudioDeviceManager.listDevices()
        isVirtualMicInstalled = VirtualMicManager.isInstalledOnDisk
        let vmic = VirtualMicManager.activeDevice(in: devices)
        isVirtualMicActive = (vmic != nil)

        // Avoid selecting our own virtual mic as the input microphone (prevents feedback loop)
        let validInputs = inputDevices.filter { $0.uid != VirtualMicManager.deviceUID }
        if selectedInputDeviceID == 0 || !inputDevices.contains(where: { $0.id == selectedInputDeviceID }) {
            let defIn = AudioDeviceManager.defaultDeviceID(isInput: true)
            if let defDev = validInputs.first(where: { $0.id == defIn }) {
                selectedInputDeviceID = defDev.id
            } else if let firstIn = validInputs.first ?? inputDevices.first {
                selectedInputDeviceID = firstIn.id
            }
        }

        // Prefer MVC-MLX Audio as default output when installed so OBS/Discord receive audio directly
        if selectedOutputDeviceID == 0 || !outputDevices.contains(where: { $0.id == selectedOutputDeviceID }) {
            if let vmic {
                selectedOutputDeviceID = vmic.id
            } else {
                let defOut = AudioDeviceManager.defaultDeviceID(isInput: false)
                if let defDev = outputDevices.first(where: { $0.id == defOut }) {
                    selectedOutputDeviceID = defDev.id
                } else if let firstOut = outputDevices.first {
                    selectedOutputDeviceID = firstOut.id
                }
            }
        }

        // Default monitor output to physical system output (never the virtual mic)
        let physicalOutputs = outputDevices.filter { $0.uid != VirtualMicManager.deviceUID }
        if selectedMonitorDeviceID == 0 || !physicalOutputs.contains(where: { $0.id == selectedMonitorDeviceID }) {
            let defOut = AudioDeviceManager.defaultDeviceID(isInput: false)
            if let defDev = physicalOutputs.first(where: { $0.id == defOut }) {
                selectedMonitorDeviceID = defDev.id
            } else if let firstPhys = physicalOutputs.first {
                selectedMonitorDeviceID = firstPhys.id
            }
        }
    }

    func installVirtualMic() {
        do {
            try VirtualMicManager.install()
            appendLog("Installed MVCVirtualMic.driver into /Library/Audio/Plug-Ins/HAL/")
            toasts.show("仮想マイクをインストールしました。オーディオを再認識しています…", kind: .info)
            Task { @MainActor [weak self] in
                try? await Task.sleep(nanoseconds: 1_500_000_000)
                guard let self else { return }
                self.refreshDevices()
                if let vmic = VirtualMicManager.activeDevice(in: self.devices) {
                    self.selectedOutputDeviceID = vmic.id
                    self.toasts.show("仮想マイクが有効になりました", kind: .success)
                } else {
                    self.toasts.show("仮想マイクを認識できませんでした。「再スキャン」を押してください", kind: .info)
                }
            }
        } catch let error where Self.isUserCancellation(error) {
            // The user dismissed the administrator password prompt: stay silent.
            appendLog("Virtual mic install cancelled by user")
        } catch {
            presentError("仮想マイクをインストールできませんでした", error.localizedDescription)
        }
    }

    func uninstallVirtualMic() {
        if audio.isRunning { audio.stop() }
        do {
            try VirtualMicManager.uninstall()
            appendLog("Uninstalled MVCVirtualMic.driver")
            toasts.show("仮想マイクを削除しました", kind: .success)
            Task { @MainActor [weak self] in
                try? await Task.sleep(nanoseconds: 1_200_000_000)
                self?.refreshDevices()
            }
        } catch let error where Self.isUserCancellation(error) {
            // The user dismissed the administrator password prompt: stay silent.
            appendLog("Virtual mic uninstall cancelled by user")
        } catch {
            presentError("仮想マイクを削除できませんでした", error.localizedDescription)
        }
    }

    /// Runs automatically on launch: if any required base model is missing, fetches the manifest
    /// and downloads all missing `.safetensors` files from Hugging Face, then loads the MLX engine.
    func startInitialSetupIfNeeded(force: Bool = false) {
        guard !isEngineLoaded else { return }
        downloader.refreshInstalledStates()
        if downloader.missingRequiredCount == 0 || downloader.canRunWithInstalledModels {
            isRunningInitialSetup = false
            loadEngineIfAvailable()
            if downloader.missingRequiredCount > 0, !Self.isRunningUnderXCTest {
                // Legacy install with a newer required base not yet downloaded: refresh the catalog in the
                // background only (drives `isNewBaseModelAvailable`); never block launch or auto-download.
                Task { @MainActor [weak self] in await self?.downloader.refreshManifest() }
            }
            return
        }
        if !force && Self.isRunningUnderXCTest {
            return
        }
        if isRunningInitialSetup && !force {
            return
        }

        didSkipInitialSetup = false
        isRunningInitialSetup = true
        initialSetupError = nil
        appendLog("Initial setup: downloading \(downloader.missingRequiredCount) missing base model(s)...")

        initialSetupTask?.cancel()
        initialSetupTask = Task { @MainActor [weak self] in
            guard let self else { return }
            await self.downloader.refreshManifest()
            guard !Task.isCancelled, !self.didSkipInitialSetup else { return }
            self.downloader.refreshInstalledStates()
            if self.downloader.missingRequiredCount == 0 {
                self.finishInitialSetupAndLoadEngine()
            } else {
                self.downloader.downloadMissingRequired()
            }
        }
    }

    private static var isRunningUnderXCTest: Bool {
        ProcessInfo.processInfo.environment["XCTestConfigurationFilePath"] != nil
    }

    func finishInitialSetupAndLoadEngine() {
        guard !audio.isRunning else { return }
        initialSetupError = nil
        loadEngineIfAvailable()
    }

    func retryInitialSetup() {
        didSkipInitialSetup = false
        initialSetupError = nil
        startInitialSetupIfNeeded(force: true)
    }

    func skipInitialSetup() {
        initialSetupTask?.cancel()
        didSkipInitialSetup = true
        isRunningInitialSetup = false
    }

    /// Discovers `.safetensors` weights in `weightsDirectory` + registered profiles and loads Pure Swift MLX GPU engine.
    /// Every standalone LoRA adapter is bound to its own verified base (`VoiceLoadPlan`); adapters whose base is missing
    /// or mismatched are skipped (never merged onto the wrong base) and surfaced via `skippedVoices` + a toast.
    /// All blocking work (directory scan, header inspection, SHA-256, weight loading) runs off the main actor on an
    /// immutable snapshot of the directory + profiles.
    func loadEngineIfAvailable() {
        guard !isLoadingEngine else { return }
        isLoadingEngine = true
        let dir = downloader.weightsDirectory
        let contentURL = dir.appendingPathComponent(BaseModelCatalog.contentFrontendFilename)
        let rmvpeURL = dir.appendingPathComponent(BaseModelCatalog.pitchFrontendFilename)
        let profilesSnapshot = profiles
        let eng = engine
        let wasLoaded = isEngineLoaded
        let previousActive = activeVoiceKey

        Task.detached(priority: .userInitiated) {
            let plan = VoiceLoadPlan.build(directory: dir, profiles: profilesSnapshot)
            let voiceURLs = plan.voiceURLs
            guard FileManager.default.fileExists(atPath: contentURL.path),
                  FileManager.default.fileExists(atPath: rmvpeURL.path),
                  !voiceURLs.isEmpty else {
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isLoadingEngine = false
                    self.isEngineLoaded = false
                    self.reportSkippedVoices(plan.skipped, kinds: plan.skippedKinds)
                    self.appendLog("Models not yet present in \(dir.path) — open Base Models (HF) to download .safetensors")
                }
                return
            }
            let defaultVoice = previousActive ?? profilesSnapshot.first?.serverKey ?? voiceURLs.keys.sorted().first
            await MainActor.run { [weak self] in
                self?.appendLog("Loading Pure Swift MLX engine (\(voiceURLs.count) voice(s))...")
            }
            do {
                let report = try eng.loadModels(
                    contentURL: contentURL,
                    rmvpeURL: rmvpeURL,
                    voiceURLs: voiceURLs,
                    defaultVoice: defaultVoice,
                    voiceBaseURLs: plan.voiceBaseURLs,
                    warmup: true
                )
                let snap = eng.snapshot()
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isLoadingEngine = false
                    self.isEngineLoaded = snap.isLoaded
                    self.isRunningInitialSetup = false
                    self.initialSetupError = nil
                    self.activeVoiceKey = snap.activeVoice
                    self.syncProfilesWithLoadedVoices(voiceURLs.filter { report.skippedVoices[$0.key] == nil })
                    // Sync the active profile's calibrated F0 target / default pitch BEFORE applyConfig(),
                    // otherwise the engine would keep the previous voice's values.
                    if !wasLoaded || snap.activeVoice != previousActive {
                        self.syncActiveProfileSettings()
                    }
                    // Re-assert the stored live settings (incl. the chosen latency preset) on the loaded engine.
                    self.applyConfig()
                    self.reportSkippedVoices(
                        plan.skipped.merging(report.skippedVoices) { a, _ in a },
                        kinds: plan.skippedKinds.merging(report.skippedKinds) { a, _ in a }
                    )
                    self.statusNote = "Pure Swift MLX Ready (48 kHz)"
                    self.appendLog("Pure Swift MLX ready: voice=\(snap.activeVoice ?? "—"), sr=48000 Hz")
                }
            } catch {
                // When every voice failed, the error carries ALL per-voice reasons.
                let noVoice = error as? MVCNoLoadableVoiceError
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isLoadingEngine = false
                    self.isEngineLoaded = false
                    self.initialSetupError = error.localizedDescription
                    self.reportSkippedVoices(
                        plan.skipped.merging(noVoice?.skippedVoices ?? [:]) { a, _ in a },
                        kinds: plan.skippedKinds.merging(noVoice?.skippedKinds ?? [:]) { a, _ in a }
                    )
                    self.appendLog("Load failed: \(error.localizedDescription)")
                    // The first-run setup screen shows this error (with retry) itself.
                    if !self.needsInitialSetup {
                        self.presentError("モデルを読み込めませんでした", error.localizedDescription)
                    }
                }
            }
        }
    }

    /// Copies the active voice profile's calibrated `targetHz` / default pitch into the live controls.
    /// Must run before `applyConfig()` so the engine config and the published values never disagree.
    func syncActiveProfileSettings() {
        guard let key = activeVoiceKey, let p = profiles.first(where: { $0.serverKey == key }) else { return }
        targetHz = p.targetHz
        pitchSemitones = p.defaultPitchSemitones
    }

    /// Records + surfaces voices that could not be loaded without blocking the rest. One toast per failure category so a
    /// SHA mismatch or a corrupt file is never reported as a "missing legacy base".
    func reportSkippedVoices(_ skipped: [String: String], kinds: [String: MVCVoiceSkipKind] = [:]) {
        skippedVoices = skipped
        guard !skipped.isEmpty else { return }
        for (key, reason) in skipped.sorted(by: { $0.key < $1.key }) {
            appendLog("Skipped voice '\(key)': \(reason)")
        }
        func names(_ keys: [String]) -> String {
            keys.sorted().map { key in profiles.first(where: { $0.serverKey == key })?.label ?? key }.joined(separator: "、")
        }
        let grouped = Dictionary(grouping: skipped.keys) { kinds[$0] }
        let order: [MVCVoiceSkipKind?] = [.missingBase, .baseMismatch, .invalidFile, nil]
        for kind in order {
            guard let keys = grouped[kind], !keys.isEmpty else { continue }
            let list = "\(keys.count) 件のボイス（\(names(keys))）"
            let message: String
            switch kind {
            case .missingBase?: message = "ベースモデルが見つからないため \(list)をスキップしました。設定 › ベースモデルで必要なベースを取得してください"
            case .baseMismatch?: message = "ベースモデルが一致しない（SHA-256 / 名称が異なる）ため \(list)をスキップしました。学習時のベースモデルを取得し直してください"
            case .invalidFile?: message = "ファイルが破損または無効なため \(list)をスキップしました。ボイスファイルを確認してください"
            case nil: message = "\(list)を読み込めずスキップしました"
            }
            toasts.show(message, kind: .info)
        }
    }

    /// Voice `key` loaded successfully (hot-load / re-activation): drop any stale skip record for it.
    func clearSkippedVoice(_ key: String) {
        if skippedVoices[key] != nil { skippedVoices.removeValue(forKey: key) }
    }

    /// LoRA training base: strictly the first installed AND VALID catalog base (JP preferred, then legacy; a corrupt JP file
    /// falls back to a valid legacy base). Never a wildcard scan, so a merged LoRA voice can never be picked as the base.
    func resolveTrainingBase(in dir: URL? = nil) -> URL? {
        BaseModelCatalog.firstUsableKnownBase(in: dir ?? downloader.weightsDirectory)
    }

    private func syncProfilesWithLoadedVoices(_ voiceURLs: [String: URL]) {
        var changed = false
        for (key, url) in voiceURLs.sorted(by: { $0.key < $1.key }) {
            if !profiles.contains(where: { $0.serverKey == key }) {
                let info = VoiceProfileStore.inspectCheckpointFile(url: url)
                profiles.append(
                    VoiceModelProfile(
                        serverKey: key,
                        label: key.replacingOccurrences(of: "_", with: " ").capitalized,
                        checkpointPath: url.path,
                        icon: .symbol("waveform"),
                        targetHz: targetHz,
                        archBadge: info.archBadge,
                        fileSizeMB: info.sizeMB
                    )
                )
                changed = true
            }
        }
        if changed { profileStore.saveProfiles(profiles) }
    }

    /// Resolves the base a (possibly adapter) checkpoint needs for hot-loading; throws a user-readable error when unresolved.
    /// Blocking (header + SHA-256): call off the main actor.
    nonisolated static func hotLoadBase(for profile: VoiceModelProfile, url: URL, weightsDirectory: URL) throws -> URL? {
        switch AdapterBaseResolver.resolve(
            voiceURL: url, profileBaseFilename: profile.baseModelFilename, weightsDirectory: weightsDirectory
        ) {
        case .selfContained: return nil
        case .base(let base): return base
        case .unresolved(let reason): throw NSError(domain: "MVCStudio", code: 40, userInfo: [NSLocalizedDescriptionKey: reason])
        }
    }

    /// Makes `profile` the active voice: published `activeVoiceKey` / `targetHz` / `pitchSemitones` and the engine config are
    /// updated together (`syncActiveProfileSettings()` + `applyConfig()`), never one without the other.
    func adoptActiveProfile(_ profile: VoiceModelProfile) {
        activeVoiceKey = profile.serverKey
        clearSkippedVoice(profile.serverKey)
        syncActiveProfileSettings()
        applyConfig()
    }

    /// Hot-loads (if needed) and activates `profile`. Base resolution + weight loading run off the main actor.
    /// `forceReload` re-reads the checkpoint even when the key is already loaded (a re-saved profile / replaced file).
    private func activate(_ profile: VoiceModelProfile, forceReload: Bool, failureTitle: String, successToast: String?, logLine: String) {
        let eng = engine
        let dir = downloader.weightsDirectory
        Task.detached(priority: .userInitiated) {
            do {
                let loaded = eng.snapshot().voices.contains(profile.serverKey)
                if let path = profile.checkpointPath, forceReload || !loaded {
                    let url = URL(fileURLWithPath: path)
                    let base = try Self.hotLoadBase(for: profile, url: url, weightsDirectory: dir)
                    try eng.preloadVoice(name: profile.serverKey, url: url, activate: true, baseURL: base)
                } else {
                    try eng.switchVoice(name: profile.serverKey)
                }
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.adoptActiveProfile(profile)
                    if let successToast { self.toasts.show(successToast, kind: .success) }
                    self.appendLog(logLine)
                }
            } catch {
                await MainActor.run { [weak self] in
                    self?.presentError(failureTitle, error.localizedDescription)
                }
            }
        }
    }

    func activateProfile(_ profile: VoiceModelProfile) {
        activate(
            profile, forceReload: false, failureTitle: "ボイスを切り替えられませんでした", successToast: nil,
            logLine: "Switched voice -> \(profile.label) (<1 ms zero-copy)"
        )
    }

    func saveProfile(_ profile: VoiceModelProfile, hotLoadIfReady: Bool = true) {
        if let idx = profiles.firstIndex(where: { $0.id == profile.id }) {
            profiles[idx] = profile
        } else {
            profiles.append(profile)
        }
        profileStore.saveProfiles(profiles)

        if hotLoadIfReady, profile.checkpointPath != nil {
            if isEngineLoaded {
                activate(
                    profile, forceReload: true, failureTitle: "「\(profile.label)」を読み込めませんでした",
                    successToast: "「\(profile.label)」を読み込みました", logLine: "Hot-loaded \(profile.label) in Pure Swift MLX"
                )
            } else {
                loadEngineIfAvailable()
            }
        }
    }

    func deleteProfile(_ profile: VoiceModelProfile) {
        profileStore.deleteIconIfCustom(profile.icon)
        profiles.removeAll { $0.id == profile.id }
        profileStore.saveProfiles(profiles)
    }

    func resetBuffers() {
        engine.reset()
        statusNote = "Buffers & ContPhase reset"
        appendLog("Reset streaming FIFOs and ContPhase phase accumulator")
    }

    func toggleLiveMic() {
        if audio.isRunning {
            audio.stop()
            statusNote = "停止"
        } else {
            audio.start(
                engine: engine,
                inputDeviceID: selectedInputDeviceID,
                outputDeviceID: selectedOutputDeviceID,
                monitorDeviceID: selectedMonitorDeviceID,
                monitorEnabled: monitorEnabled
            )
            if !audio.isRunning {
                presentError("マイクを開始できませんでした", audio.lastError ?? "オーディオデバイスの設定を確認してください。")
            }
        }
    }

    var isBatchMode: Bool { batchInputFolderURL != nil }

    func setConvertInputURL(_ url: URL) {
        var isDir: ObjCBool = false
        if FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue {
            selectedFileURL = nil
            convertedResult = nil
            batchInputFolderURL = url
            let parent = url.deletingLastPathComponent()
            batchOutputFolderURL = parent.appendingPathComponent("\(url.lastPathComponent)_converted", isDirectory: true)
            let files = LiveAudioEngine.discoverAudioFiles(in: url)
            batchDiscoveredFiles = files
            batchCompletedCount = 0
            batchTotalCount = files.count
            batchCurrentFile = ""
            statusNote = "\(files.count) ファイル"
        } else {
            batchInputFolderURL = nil
            batchOutputFolderURL = nil
            batchDiscoveredFiles = []
            batchCompletedCount = 0
            batchTotalCount = 0
            batchCurrentFile = ""
            selectedFileURL = url
            convertedResult = nil
            statusNote = url.lastPathComponent
        }
    }

    func pickAudioFile() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.audio]
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            setConvertInputURL(url)
        }
    }

    func pickBatchFolder() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            setConvertInputURL(url)
        }
    }

    func pickBatchOutputFolder() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            batchOutputFolderURL = url
        }
    }

    func convertSelectedFile() {
        guard isEngineLoaded, !isConverting else { return }
        if isBatchMode {
            startBatchConversion()
            return
        }
        guard let url = selectedFileURL else { return }
        isConverting = true
        statusNote = "変換中…"
        let eng = engine

        Task.detached(priority: .userInitiated) {
            do {
                let pcm16k = try LiveAudioEngine.loadAs16kMonoPCM(url: url)
                let durMs = max(1.0, Double(pcm16k.count) * 1000.0 / Double(MVCConstants.inSR))
                let (out48k, computeMs) = eng.convertUtterance(pcm16k, mode: .offline)
                let wavData = LiveAudioEngine.encodeWavPcm16(out48k, sampleRate: MVCConstants.outSR)
                let res = FileConversionResult(
                    samples: out48k,
                    wavData: wavData,
                    computeMs: computeMs,
                    rtf: computeMs / durMs,
                    sampleRate: MVCConstants.outSR
                )
                await MainActor.run { [weak self] in
                    self?.isConverting = false
                    self?.convertedResult = res
                    self?.statusNote = String(format: "%.0f ms · %.1f× RT", res.computeMs, res.rtf > 0 ? 1.0 / res.rtf : 0)
                    self?.appendLog("Converted \(url.lastPathComponent) in \(String(format: "%.1f", res.computeMs)) ms")
                }
            } catch {
                await MainActor.run { [weak self] in
                    self?.isConverting = false
                    self?.statusNote = url.lastPathComponent
                    self?.presentError("変換に失敗しました", error.localizedDescription)
                }
            }
        }
    }

    func startBatchConversion() {
        guard let inFolder = batchInputFolderURL,
              let outFolder = batchOutputFolderURL,
              !batchDiscoveredFiles.isEmpty,
              isEngineLoaded,
              !isConverting else { return }
        let files = batchDiscoveredFiles
        let format = exportFormat
        let eng = engine

        isConverting = true
        batchCompletedCount = 0
        batchTotalCount = files.count
        batchCurrentFile = files[0].lastPathComponent
        statusNote = "0 / \(files.count)"

        batchTask = Task.detached(priority: .userInitiated) {
            var succeeded = 0
            var failed = 0
            let inRoot = inFolder.standardizedFileURL.path
            do {
                try FileManager.default.createDirectory(at: outFolder, withIntermediateDirectories: true)
            } catch {
                await MainActor.run { [weak self] in
                    self?.isConverting = false
                    self?.batchTask = nil
                    self?.statusNote = "\(files.count) ファイル"
                    self?.presentError("出力先フォルダを作成できませんでした", error.localizedDescription)
                }
                return
            }

            for (idx, src) in files.enumerated() {
                if Task.isCancelled { break }
                let relPath: String
                let srcPath = src.standardizedFileURL.path
                if srcPath.hasPrefix(inRoot + "/") {
                    relPath = String(srcPath.dropFirst(inRoot.count + 1))
                } else {
                    relPath = src.lastPathComponent
                }
                let dst = outFolder
                    .appendingPathComponent(relPath)
                    .deletingPathExtension()
                    .appendingPathExtension(format.fileExtension)

                await MainActor.run { [weak self] in
                    self?.batchCurrentFile = relPath
                    self?.statusNote = "\(idx) / \(files.count) · \(src.lastPathComponent)"
                }
                do {
                    let pcm16k = try LiveAudioEngine.loadAs16kMonoPCM(url: src)
                    let (out48k, _) = eng.convertUtterance(pcm16k, mode: .offline)
                    try LiveAudioEngine.writeAudioFile(out48k, sampleRate: MVCConstants.outSR, format: format, to: dst)
                    succeeded += 1
                } catch {
                    failed += 1
                    await MainActor.run { [weak self] in
                        self?.appendLog("Batch error (\(src.lastPathComponent)): \(error.localizedDescription)")
                    }
                }
                await MainActor.run { [weak self] in
                    self?.batchCompletedCount = idx + 1
                }
            }

            let cancelled = Task.isCancelled
            let okCount = succeeded
            let failCount = failed
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.isConverting = false
                self.batchTask = nil
                self.statusNote = "\(files.count) ファイル"
                if cancelled {
                    // Deliberate cancel: no toast/alert (progress bar keeps the partial count).
                } else if failCount > 0 {
                    self.presentError(
                        "一部のファイルを変換できませんでした",
                        "\(okCount) 件成功 / \(failCount) 件失敗。詳細は「設定 › 診断」のログを確認してください。"
                    )
                } else {
                    self.toasts.show("一括変換が完了しました（\(okCount) ファイル · \(format.label)）", kind: .success)
                }
                self.appendLog("Batch finished: \(okCount)/\(files.count) -> \(outFolder.path) [\(format.label)]")
            }
        }
    }

    func cancelBatchConversion() {
        batchTask?.cancel()
    }

    func pickLoRAFolder() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            setLoRAFolder(url)
        }
    }

    func setLoRAFolder(_ url: URL) {
        loraFolderURL = url
        loraResult = nil
        let files = MVCLoRATrainer.discoverAudioFiles(in: url)
        loraDiscoveredCount = files.count
        if loraVoiceLabel.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            loraVoiceLabel = url.lastPathComponent
        }
    }

    func cancelLoRATraining() {
        loraTrainer?.cancel()
    }

    func startLoRATraining() {
        guard !isTrainingLoRA, let folder = loraFolderURL else { return }
        let files = MVCLoRATrainer.discoverAudioFiles(in: folder)
        guard !files.isEmpty else {
            presentError("学習を開始できません", "フォルダ内に音声ファイル (.wav / .m4a / .mp3 / .flac) が見つかりません。")
            return
        }
        let dir = downloader.weightsDirectory
        let contentURL = dir.appendingPathComponent(BaseModelCatalog.contentFrontendFilename)
        let rmvpeURL = dir.appendingPathComponent(BaseModelCatalog.pitchFrontendFilename)
        guard FileManager.default.fileExists(atPath: contentURL.path),
              FileManager.default.fileExists(atPath: rmvpeURL.path) else {
            presentError("学習を開始できません", "ベースモデル (.safetensors) が未配置です。「設定 › ベースモデル」から取得してください。")
            return
        }

        let label = loraVoiceLabel.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? folder.lastPathComponent
            : loraVoiceLabel.trimmingCharacters(in: .whitespacesAndNewlines)
        let iconChoice = loraIcon
        let cfg = loraConfig
        let trainer = MVCLoRATrainer()
        loraTrainer = trainer
        isTrainingLoRA = true
        loraResult = nil
        appendLog("Starting Pure Swift MLX LoRA training (\(files.count) clips, rank=\(cfg.rank), steps=\(cfg.steps))...")

        Task.detached(priority: .userInitiated) {
            do {
                // Validated base selection (header inspection) off the main actor; a corrupt JP file falls back to a valid legacy base.
                guard let resolvedBase = BaseModelCatalog.firstUsableKnownBase(in: dir) else {
                    throw NSError(domain: "MVCStudio", code: 41, userInfo: [NSLocalizedDescriptionKey:
                        "有効なベースモデル (.safetensors) が見つかりません。「設定 › ベースモデル」から取得してください。"])
                }
                let res = try trainer.train(
                    audioFiles: files,
                    baseModelURL: resolvedBase,
                    contentURL: contentURL,
                    rmvpeURL: rmvpeURL,
                    outputDirectory: dir,
                    voiceName: label,
                    config: cfg
                ) { prog in
                    Task { @MainActor [weak self] in
                        self?.loraProgress = prog
                    }
                }
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isTrainingLoRA = false
                    self.loraTrainer = nil
                    self.loraResult = res
                    let saveURL = res.mergedURL ?? res.adapterURL
                    if let saveURL {
                        let info = VoiceProfileStore.inspectCheckpointFile(url: saveURL)
                        let profile = VoiceModelProfile(
                            serverKey: info.suggestedKey,
                            label: label,
                            checkpointPath: saveURL.path,
                            icon: iconChoice,
                            targetHz: (res.estimatedTargetHz / 5.0).rounded() * 5.0,
                            defaultPitchSemitones: 0.0,
                            archBadge: "LoRA r\(cfg.rank)",
                            fileSizeMB: info.sizeMB,
                            baseModelFilename: resolvedBase.lastPathComponent
                        )
                        self.saveProfile(profile, hotLoadIfReady: true)
                    }
                    self.toasts.show(
                        String(format: "LoRA 学習が完了しました: %@（%d クリップ · loss %.3f → %.3f）。ボイス一覧に登録しました",
                               label, res.clipCount, res.initialLoss, res.finalLoss),
                        kind: .success
                    )
                    self.appendLog("LoRA training finished for '\(label)' in \(String(format: "%.1f", res.elapsedSeconds))s")
                }
            } catch is CancellationError {
                await MainActor.run { [weak self] in
                    // Deliberate cancel: silent (no toast / alert).
                    self?.isTrainingLoRA = false
                    self?.loraTrainer = nil
                    self?.loraProgress = nil
                    self?.appendLog("LoRA training cancelled by user")
                }
            } catch {
                await MainActor.run { [weak self] in
                    self?.isTrainingLoRA = false
                    self?.loraTrainer = nil
                    self?.presentError("LoRA 学習に失敗しました", error.localizedDescription)
                }
            }
        }
    }

    func exportConvertedAudio() {
        guard let res = convertedResult else { return }
        let fmt = exportFormat
        let panel = NSSavePanel()
        panel.allowedContentTypes = [fmt.utType]
        let base = selectedFileURL?.deletingPathExtension().lastPathComponent ?? "converted"
        panel.nameFieldStringValue = "\(base)_converted.\(fmt.fileExtension)"
        if panel.runModal() == .OK, let dst = panel.url {
            do {
                try LiveAudioEngine.writeAudioFile(res.samples, sampleRate: res.sampleRate, format: fmt, to: dst)
                toasts.show("書き出しました: \(dst.lastPathComponent)", kind: .success)
            } catch {
                presentError("書き出しに失敗しました", error.localizedDescription)
            }
        }
    }

    // MARK: - Reset to defaults

    /// Default pitch is the active voice's saved `defaultPitchSemitones`, falling back to the engine default.
    var defaultPitchSemitones: Double {
        profiles.first(where: { $0.serverKey == activeVoiceKey })?.defaultPitchSemitones ?? LiveDefaults.pitchSemitones
    }

    func isLiveControlDefault(_ control: LiveControl) -> Bool {
        switch control {
        case .latency: return latencyModeMs == LiveDefaults.latencyModeMs
        case .pitch: return LiveDefaults.isDefault(pitchSemitones, defaultPitchSemitones)
        case .noiseGate: return LiveDefaults.isDefault(noiseGateDb, LiveDefaults.noiseGateDb)
        case .monitorGain: return LiveDefaults.isDefault(audio.monitorGain, LiveDefaults.monitorGain)
        }
    }

    var isAllLiveControlsDefault: Bool {
        LiveControl.allCases.allSatisfy { isLiveControlDefault($0) }
    }

    func resetLiveControl(_ control: LiveControl) {
        applyLiveControlDefault(control)
        applyConfig()
    }

    func resetAllLiveControlsToDefault() {
        LiveControl.allCases.forEach(applyLiveControlDefault)
        applyConfig()
    }

    private func applyLiveControlDefault(_ control: LiveControl) {
        switch control {
        case .latency: latencyModeMs = LiveDefaults.latencyModeMs
        case .pitch: pitchSemitones = defaultPitchSemitones
        case .noiseGate: noiseGateDb = LiveDefaults.noiseGateDb
        case .monitorGain: audio.monitorGain = LiveDefaults.monitorGain
        }
    }

    private static let timeFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "HH:mm:ss"
        return f
    }()
}
