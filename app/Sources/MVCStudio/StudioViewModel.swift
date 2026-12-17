import AppKit
import Foundation
import MVCInference
import SwiftUI

enum ActiveSheet: Identifiable {
    case addModel
    case editModel(VoiceModelProfile)
    case diagnostics
    case baseModels
    case trainLoRA

    var id: String {
        switch self {
        case .addModel: return "addModel"
        case .editModel(let p): return "editModel-\(p.id.uuidString)"
        case .diagnostics: return "diagnostics"
        case .baseModels: return "baseModels"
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
    @Published var activeVoiceKey: String?
    @Published var latencyModeMs: Int = 120
    @Published var bypass: Bool = false

    @Published var profiles: [VoiceModelProfile] = []
    @Published var devices: [AudioDeviceInfo] = []
    @Published var selectedInputDeviceID: UInt32 = 0
    @Published var selectedOutputDeviceID: UInt32 = 0

    // Live DSP controls
    @Published var pitchSemitones: Double = 0.0
    @Published var targetHz: Double = 285.0
    @Published var noiseGateDb: Double = -60.0

    // File conversion state
    @Published var convertMode: MVCConvertMode = .offline
    @Published var selectedFileURL: URL?
    @Published var convertedResult: FileConversionResult?
    @Published var isConverting = false
    @Published var statusNote = "Ready"

    // Diagnostics & in-process logs (zero Python server)
    @Published var logLines: [String] = []
    @Published var latencyHistoryMs: [Double] = []

    // Pure Swift Apple Silicon MLX LoRA training state
    @Published var loraFolderURL: URL?
    @Published var loraDiscoveredCount: Int = 0
    @Published var loraVoiceLabel: String = ""
    @Published var loraIcon: VoiceIconKind = .symbol("sparkles")
    @Published var loraConfig = MVCLoRATrainingConfig()
    @Published var isTrainingLoRA = false
    @Published var loraProgress: MVCLoRAProgress?
    @Published var loraResult: MVCLoRATrainingResult?
    @Published var loraError: String?
    private var loraTrainer: MVCLoRATrainer?

    let engine = MVCEngine()
    let audio = LiveAudioEngine()
    let profileStore = VoiceProfileStore()
    let downloader = ModelDownloadManager()

    init() {
        profiles = profileStore.loadProfiles()
        if !weightsDirectory.isEmpty {
            downloader.setWeightsDirectory(URL(fileURLWithPath: weightsDirectory))
        } else {
            weightsDirectory = downloader.weightsDirectory.path
        }
        refreshDevices()
        audio.onChunkLatency = { [weak self] ms in
            guard let self else { return }
            self.latencyHistoryMs.append(ms)
            if self.latencyHistoryMs.count > 200 {
                self.latencyHistoryMs.removeFirst(self.latencyHistoryMs.count - 200)
            }
        }
    }

    var inputDevices: [AudioDeviceInfo] { devices.filter(\.hasInput) }
    var outputDevices: [AudioDeviceInfo] { devices.filter(\.hasOutput) }

    var p50LatencyMs: Double {
        let arr = latencyHistoryMs
        guard !arr.isEmpty else { return audio.liveComputeMs }
        let s = arr.sorted()
        return s[s.count / 2]
    }

    var p95LatencyMs: Double {
        let arr = latencyHistoryMs
        guard !arr.isEmpty else { return audio.liveComputeMs }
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
        if selectedInputDeviceID == 0, let firstIn = inputDevices.first {
            selectedInputDeviceID = firstIn.id
        }
        if selectedOutputDeviceID == 0, let firstOut = outputDevices.first {
            selectedOutputDeviceID = firstOut.id
        }
    }

    /// Discovers `.safetensors` weights in `weightsDirectory` + registered profiles and loads Pure Swift MLX GPU engine.
    func loadEngineIfAvailable() {
        guard !isLoadingEngine else { return }
        let dir = downloader.weightsDirectory
        let contentURL = dir.appendingPathComponent("content_student_v3.safetensors")
        let rmvpeURL = dir.appendingPathComponent("rmvpe_student.safetensors")

        var voiceURLs: [String: URL] = [:]
        if let files = try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) {
            for f in files where f.pathExtension.lowercased() == "safetensors" {
                let name = f.deletingPathExtension().lastPathComponent
                if name.contains("content_student") || name.contains("rmvpe_student") || name == "golden_ref" {
                    continue
                }
                let key = name.replacingOccurrences(of: "mvc_v6_", with: "")
                voiceURLs[key] = f
            }
        }
        for p in profiles {
            if let path = p.checkpointPath, path.lowercased().hasSuffix(".safetensors"),
               FileManager.default.fileExists(atPath: path) {
                voiceURLs[p.serverKey] = URL(fileURLWithPath: path)
            }
        }

        guard FileManager.default.fileExists(atPath: contentURL.path),
              FileManager.default.fileExists(atPath: rmvpeURL.path),
              !voiceURLs.isEmpty else {
            isEngineLoaded = false
            appendLog("Models not yet present in \(dir.path) — open Base Models (HF) to download .safetensors")
            return
        }

        isLoadingEngine = true
        let eng = engine
        let defaultVoice = activeVoiceKey ?? profiles.first?.serverKey ?? voiceURLs.keys.sorted().first
        appendLog("Loading Pure Swift MLX engine (\(voiceURLs.count) voice(s))...")

        Task.detached(priority: .userInitiated) {
            do {
                try eng.loadModels(
                    contentURL: contentURL,
                    rmvpeURL: rmvpeURL,
                    voiceURLs: voiceURLs,
                    defaultVoice: defaultVoice,
                    warmup: true
                )
                let snap = eng.snapshot()
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isLoadingEngine = false
                    self.isEngineLoaded = snap.isLoaded
                    self.activeVoiceKey = snap.activeVoice
                    self.syncProfilesWithLoadedVoices(voiceURLs)
                    self.statusNote = "Pure Swift MLX Ready (48 kHz)"
                    self.appendLog("Pure Swift MLX ready: voice=\(snap.activeVoice ?? "—"), sr=48000 Hz")
                }
            } catch {
                await MainActor.run { [weak self] in
                    self?.isLoadingEngine = false
                    self?.isEngineLoaded = false
                    self?.statusNote = "Load error: \(error.localizedDescription)"
                    self?.appendLog("Load failed: \(error.localizedDescription)")
                }
            }
        }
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

    func activateProfile(_ profile: VoiceModelProfile) {
        let eng = engine
        Task.detached(priority: .userInitiated) {
            do {
                let loadedVoices = eng.snapshot().voices
                if !loadedVoices.contains(profile.serverKey), let path = profile.checkpointPath {
                    try eng.preloadVoice(name: profile.serverKey, url: URL(fileURLWithPath: path), activate: true)
                } else {
                    try eng.switchVoice(name: profile.serverKey)
                }
                _ = eng.updateConfig { cfg in
                    cfg.targetHz = profile.targetHz
                    cfg.pitchSemitones = profile.defaultPitchSemitones
                }
                await MainActor.run { [weak self] in
                    self?.activeVoiceKey = profile.serverKey
                    self?.targetHz = profile.targetHz
                    self?.pitchSemitones = profile.defaultPitchSemitones
                    self?.statusNote = "Active: \(profile.label)"
                    self?.appendLog("Switched voice -> \(profile.label) (<1 ms zero-copy)")
                }
            } catch {
                await MainActor.run { [weak self] in
                    self?.statusNote = "Switch error: \(error.localizedDescription)"
                    self?.appendLog("Switch error: \(error.localizedDescription)")
                }
            }
        }
    }

    func saveProfile(_ profile: VoiceModelProfile, hotLoadIfReady: Bool = true) {
        if let idx = profiles.firstIndex(where: { $0.id == profile.id }) {
            profiles[idx] = profile
        } else {
            profiles.append(profile)
        }
        profileStore.saveProfiles(profiles)

        if hotLoadIfReady, let path = profile.checkpointPath {
            if isEngineLoaded {
                let eng = engine
                Task.detached(priority: .userInitiated) {
                    do {
                        try eng.preloadVoice(name: profile.serverKey, url: URL(fileURLWithPath: path), activate: true)
                        _ = eng.updateConfig { $0.targetHz = profile.targetHz }
                        await MainActor.run { [weak self] in
                            self?.activeVoiceKey = profile.serverKey
                            self?.statusNote = "Loaded \(profile.label)"
                            self?.appendLog("Hot-loaded \(profile.label) in Pure Swift MLX")
                        }
                    } catch {
                        await MainActor.run { [weak self] in
                            self?.statusNote = "Load error: \(error.localizedDescription)"
                            self?.appendLog("Hot-load error: \(error.localizedDescription)")
                        }
                    }
                }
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

    func applyConfig() {
        let lm = latencyModeMs
        let pitch = pitchSemitones
        let f0 = targetHz
        let gate = noiseGateDb
        let byp = bypass
        _ = engine.updateConfig { cfg in
            cfg.latencyModeMs = lm
            cfg.pitchSemitones = pitch
            cfg.targetHz = f0
            cfg.noiseGateDb = gate
            cfg.bypass = byp
        }
    }

    func resetBuffers() {
        engine.reset()
        statusNote = "Buffers & ContPhase reset"
        appendLog("Reset streaming FIFOs and ContPhase phase accumulator")
    }

    func toggleLiveMic() {
        if audio.isRunning {
            audio.stop()
            statusNote = "Live VC stopped"
        } else {
            audio.start(engine: engine)
            statusNote = audio.isRunning ? "Live VC active (Pure Swift MLX 48 kHz)" : (audio.lastError ?? "Mic failed")
        }
    }

    func pickAudioFile() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.audio]
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            selectedFileURL = url
            convertedResult = nil
            statusNote = "Loaded \(url.lastPathComponent)"
        }
    }

    func convertSelectedFile() {
        guard let url = selectedFileURL, isEngineLoaded else { return }
        isConverting = true
        statusNote = "Converting on Apple Silicon MLX (\(convertMode.label))..."
        let mode = convertMode
        let eng = engine

        Task.detached(priority: .userInitiated) {
            do {
                let pcm16k = try LiveAudioEngine.loadAs16kMonoPCM(url: url)
                let durMs = max(1.0, Double(pcm16k.count) * 1000.0 / Double(MVCConstants.inSR))
                let (out48k, computeMs) = eng.convertUtterance(pcm16k, mode: mode)
                let wavData = LiveAudioEngine.encodeWavPcm16(out48k, sampleRate: MVCConstants.outSR)
                let res = FileConversionResult(
                    wavData: wavData,
                    computeMs: computeMs,
                    rtf: computeMs / durMs,
                    sampleRate: MVCConstants.outSR
                )
                await MainActor.run { [weak self] in
                    self?.isConverting = false
                    self?.convertedResult = res
                    self?.statusNote = String(format: "%.1f ms · RTF %.3fx · 48 kHz", res.computeMs, res.rtf)
                    self?.appendLog("Converted \(url.lastPathComponent) [\(mode.rawValue)] in \(String(format: "%.1f", res.computeMs)) ms (RTF \(String(format: "%.3f", res.rtf))x)")
                }
            } catch {
                await MainActor.run { [weak self] in
                    self?.isConverting = false
                    self?.statusNote = "Convert failed: \(error.localizedDescription)"
                    self?.appendLog("Convert error: \(error.localizedDescription)")
                }
            }
        }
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
        loraError = nil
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
            loraError = "フォルダ内に音声ファイル (.wav / .m4a / .mp3 / .flac) が見つかりません。"
            return
        }
        let dir = downloader.weightsDirectory
        let contentURL = dir.appendingPathComponent("content_student_v3.safetensors")
        let rmvpeURL = dir.appendingPathComponent("rmvpe_student.safetensors")
        let preferredBase = dir.appendingPathComponent("mvc_v6_base_48k.safetensors")
        var baseURL: URL? = FileManager.default.fileExists(atPath: preferredBase.path) ? preferredBase : nil
        if baseURL == nil, let list = try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) {
            baseURL = list.first { f in
                let n = f.deletingPathExtension().lastPathComponent
                return f.pathExtension.lowercased() == "safetensors"
                    && !n.contains("content_student") && !n.contains("rmvpe_student")
                    && !n.contains("_lora_") && n != "golden_ref"
            }
        }
        guard FileManager.default.fileExists(atPath: contentURL.path),
              FileManager.default.fileExists(atPath: rmvpeURL.path),
              let resolvedBase = baseURL else {
            loraError = "ベースモデル (.safetensors) が未配置です。「ベースモデル (HF)」から取得してください。"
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
        loraError = nil
        loraResult = nil
        appendLog("Starting Pure Swift MLX LoRA training (\(files.count) clips, rank=\(cfg.rank), steps=\(cfg.steps))...")

        Task.detached(priority: .userInitiated) {
            do {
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
                            fileSizeMB: info.sizeMB
                        )
                        self.saveProfile(profile, hotLoadIfReady: true)
                    }
                    self.statusNote = String(format: "LoRA 完了: %@ (loss %.3f → %.3f)", label, res.initialLoss, res.finalLoss)
                    self.appendLog("LoRA training finished for '\(label)' in \(String(format: "%.1f", res.elapsedSeconds))s")
                }
            } catch is CancellationError {
                await MainActor.run { [weak self] in
                    self?.isTrainingLoRA = false
                    self?.loraTrainer = nil
                    self?.loraError = "学習をキャンセルしました。"
                }
            } catch {
                await MainActor.run { [weak self] in
                    self?.isTrainingLoRA = false
                    self?.loraTrainer = nil
                    self?.loraError = error.localizedDescription
                    self?.appendLog("LoRA training error: \(error.localizedDescription)")
                }
            }
        }
    }

    func exportConvertedWav() {
        guard let res = convertedResult else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.wav]
        let base = selectedFileURL?.deletingPathExtension().lastPathComponent ?? "converted"
        panel.nameFieldStringValue = "\(base)_mvc_\(convertMode.rawValue)_48k.wav"
        if panel.runModal() == .OK, let dst = panel.url {
            do {
                try res.wavData.write(to: dst)
                statusNote = "Exported \(dst.lastPathComponent)"
            } catch {
                statusNote = "Save error: \(error.localizedDescription)"
            }
        }
    }

    private static let timeFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "HH:mm:ss"
        return f
    }()
}
