import AppKit
import MVCInference
import SwiftUI
import UniformTypeIdentifiers

// MARK: - Dialog A: Add / Edit Voice Model (with Label & Icon Picker)

struct AddEditModelSheet: View {
    @Environment(\.dismiss) private var dismiss
    @Environment(\.colorScheme) private var scheme
    @ObservedObject var vm: StudioViewModel
    let existing: VoiceModelProfile?

    @State private var label: String = ""
    @State private var serverKey: String = ""
    @State private var checkpointPath: String = ""
    @State private var archBadge: String = "v6 48k"
    @State private var fileSizeMB: Double?
    @State private var targetHz: Double = 285.0
    @State private var defaultPitch: Double = 0.0
    @State private var icon: VoiceIconKind = .symbol("waveform")
    @State private var errorMessage: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack {
                Text(existing == nil ? "ボイスモデルを追加" : "ボイスモデルを編集")
                    .font(.system(size: 15, weight: .semibold))
                Spacer()
            }

            Divider().overlay(ShadcnTheme.border(scheme))

            // Icon + Label row (1-level flat, zero Box-in-Box)
            HStack(alignment: .top, spacing: 14) {
                VStack(spacing: 6) {
                    VoiceAvatarView(
                        icon: icon,
                        iconURL: vm.profileStore.iconURL(for: icon),
                        size: 56
                    )
                    Button("画像を選択…") { pickIconImage() }
                        .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
                }

                VStack(alignment: .leading, spacing: 10) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("ラベル名")
                            .font(.system(size: 11.5, weight: .medium))
                            .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                        TextField("例: ナレーション女性 (48k)", text: $label)
                            .textFieldStyle(.roundedBorder)
                    }

                    VStack(alignment: .leading, spacing: 4) {
                        Text("アイコン")
                            .font(.system(size: 11.5, weight: .medium))
                            .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                        LazyVGrid(columns: Array(repeating: GridItem(.fixed(28), spacing: 5), count: 6), alignment: .leading, spacing: 5) {
                            ForEach(VoiceIconPresets.symbols, id: \.self) { sym in
                                let active = (icon == .symbol(sym))
                                Button {
                                    icon = .symbol(sym)
                                } label: {
                                    Image(systemName: sym)
                                        .font(.system(size: 12))
                                        .frame(width: 28, height: 28)
                                        .foregroundStyle(active ? ShadcnTheme.primaryFg(scheme) : ShadcnTheme.foreground(scheme))
                                        .background(active ? ShadcnTheme.primaryBg(scheme) : ShadcnTheme.mutedSurface(scheme))
                                        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                                }
                                .buttonStyle(.plain)
                            }
                        }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }

            Divider().overlay(ShadcnTheme.border(scheme))

            // Checkpoint drop / picker
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("モデルファイル")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                    Spacer()
                    if let sz = fileSizeMB {
                        Text(String(format: "%@ · %.1f MB", archBadge, sz))
                            .font(.system(size: 10.5, design: .monospaced))
                            .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                    }
                }
                HStack(spacing: 8) {
                    Text(checkpointPath.isEmpty ? "未選択" : URL(fileURLWithPath: checkpointPath).lastPathComponent)
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(checkpointPath.isEmpty ? ShadcnTheme.mutedForeground(scheme) : ShadcnTheme.foreground(scheme))
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 8)
                        .background(ShadcnTheme.mutedSurface(scheme))
                        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 6, style: .continuous)
                                .stroke(ShadcnTheme.border(scheme), style: StrokeStyle(lineWidth: 1, dash: [4, 3]))
                        )
                        .onDrop(of: [.fileURL], isTargeted: nil) { providers in
                            handleDropCheckpoint(providers)
                        }

                    Button("選択…") { pickCheckpoint() }
                        .buttonStyle(ShadcnButtonStyle(variant: .outline))
                }
            }

            // Per-voice Target F0 & Default Pitch
            HStack(spacing: 16) {
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("基準 Target F0").font(.system(size: 11.5)).foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                        Spacer()
                        Text("\(Int(targetHz)) Hz").font(.system(size: 11, design: .monospaced))
                    }
                    Slider(value: $targetHz, in: 90...420, step: 5)
                }
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("既定 Pitch").font(.system(size: 11.5)).foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                        Spacer()
                        Text(String(format: "%+.1f st", defaultPitch)).font(.system(size: 11, design: .monospaced))
                    }
                    Slider(value: $defaultPitch, in: -12...12, step: 0.5)
                }
            }

            if let errorMessage {
                Text(errorMessage)
                    .font(.system(size: 11.5))
                    .foregroundStyle(ShadcnTheme.destructive)
            }

            Divider().overlay(ShadcnTheme.border(scheme))

            HStack {
                Spacer()
                Button("キャンセル") { dismiss() }
                    .buttonStyle(ShadcnButtonStyle(variant: .outline))
                Button(existing == nil ? "追加" : "保存") { save() }
                    .buttonStyle(ShadcnButtonStyle(variant: .primary))
                    .disabled(label.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        }
        .padding(20)
        .frame(width: 480)
        .background(ShadcnTheme.card(scheme))
        .onAppear {
            if let existing {
                label = existing.label
                serverKey = existing.serverKey
                checkpointPath = existing.checkpointPath ?? ""
                archBadge = existing.archBadge
                fileSizeMB = existing.fileSizeMB
                targetHz = existing.targetHz
                defaultPitch = existing.defaultPitchSemitones
                icon = existing.icon
            }
        }
    }

    private func pickIconImage() {
        let p = NSOpenPanel()
        p.allowedContentTypes = [.png, .jpeg, .heic, .image]
        p.allowsMultipleSelection = false
        if p.runModal() == .OK, let u = p.url {
            do {
                let filename = try vm.profileStore.importIconImage(from: u)
                icon = .image(filename)
                errorMessage = nil
            } catch {
                errorMessage = error.localizedDescription
            }
        }
    }

    private func pickCheckpoint() {
        let p = NSOpenPanel()
        p.allowsMultipleSelection = false
        p.canChooseDirectories = false
        if p.runModal() == .OK, let u = p.url {
            applyCheckpointURL(u)
        }
    }

    private func handleDropCheckpoint(_ providers: [NSItemProvider]) -> Bool {
        guard let item = providers.first else { return false }
        item.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { data, _ in
            guard let d = data as? Data, let url = URL(dataRepresentation: d, relativeTo: nil) else { return }
            Task { @MainActor in applyCheckpointURL(url) }
        }
        return true
    }

    private func applyCheckpointURL(_ url: URL) {
        checkpointPath = url.path
        let info = VoiceProfileStore.inspectCheckpointFile(url: url)
        fileSizeMB = info.sizeMB
        archBadge = info.archBadge
        if serverKey.isEmpty { serverKey = info.suggestedKey }
        if label.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            label = info.suggestedKey.replacingOccurrences(of: "_", with: " ").capitalized
        }
    }

    private func save() {
        let trimmedLabel = label.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedLabel.isEmpty else { return }
        let key = serverKey.isEmpty
            ? trimmedLabel.lowercased().replacingOccurrences(of: " ", with: "_")
            : serverKey
        let profile = VoiceModelProfile(
            id: existing?.id ?? UUID(),
            serverKey: key,
            label: trimmedLabel,
            checkpointPath: checkpointPath.isEmpty ? nil : checkpointPath,
            icon: icon,
            targetHz: targetHz,
            defaultPitchSemitones: defaultPitch,
            archBadge: archBadge,
            fileSizeMB: fileSizeMB
        )
        vm.saveProfile(profile, hotLoadIfReady: existing == nil)
        dismiss()
    }
}

// MARK: - Dedicated Page: Audio File & Batch Folder Conversion (Zero Box-in-Box)

struct FileConvertView: View {
    @Environment(\.colorScheme) private var scheme
    @ObservedObject var vm: StudioViewModel
    @State private var isDropTargeted = false

    private let columns = [
        GridItem(.flexible(), spacing: 10),
        GridItem(.flexible(), spacing: 10),
        GridItem(.flexible(), spacing: 10),
    ]

    private var dropTitle: String {
        if let folder = vm.batchInputFolderURL {
            return "\(folder.lastPathComponent)/  (\(vm.batchDiscoveredFiles.count) ファイル)"
        }
        return vm.selectedFileURL?.lastPathComponent ?? "音声ファイルまたはフォルダをドロップ"
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                HStack(spacing: 10) {
                    Text("ファイル変換")
                        .font(.system(size: 14, weight: .semibold))
                    Spacer()

                    Picker("", selection: $vm.exportFormat) {
                        ForEach(AudioExportFormat.allCases) { fmt in
                            Text(fmt.label).tag(fmt)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 120)
                    .disabled(vm.isConverting)

                    Picker("", selection: $vm.convertMode) {
                        ForEach(MVCConvertMode.allCases) { mode in
                            Text(mode.label).tag(mode)
                        }
                    }
                    .pickerStyle(.segmented)
                    .frame(width: 200)
                    .disabled(vm.isConverting)
                }

                VStack(spacing: 10) {
                    VStack(spacing: 5) {
                        Text(dropTitle)
                            .font(.system(size: 13, weight: .medium, design: .monospaced))
                            .lineLimit(1)
                            .truncationMode(.middle)
                        Text(vm.statusNote)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 26)
                    .padding(.horizontal, 16)
                    .background(isDropTargeted ? ShadcnTheme.border(scheme).opacity(0.45) : ShadcnTheme.mutedSurface(scheme))
                    .clipShape(RoundedRectangle(cornerRadius: ShadcnTheme.radius, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: ShadcnTheme.radius, style: .continuous)
                            .stroke(ShadcnTheme.border(scheme), style: StrokeStyle(lineWidth: 1, dash: [4, 3]))
                    )
                    .contentShape(Rectangle())
                    .onTapGesture { if !vm.isConverting { vm.pickAudioFile() } }
                    .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { providers in
                        guard !vm.isConverting, let item = providers.first else { return false }
                        item.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { data, _ in
                            guard let d = data as? Data, let url = URL(dataRepresentation: d, relativeTo: nil) else { return }
                            Task { @MainActor in vm.setConvertInputURL(url) }
                        }
                        return true
                    }

                    HStack(spacing: 8) {
                        Button("ファイルを選択…") { vm.pickAudioFile() }
                            .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
                            .disabled(vm.isConverting)
                        Button("フォルダを選択（一括）…") { vm.pickBatchFolder() }
                            .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
                            .disabled(vm.isConverting)

                        Spacer()

                        if let outDir = vm.batchOutputFolderURL {
                            Text("出力先: \(outDir.lastPathComponent)/")
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                                .lineLimit(1)
                                .truncationMode(.middle)
                            Button("変更…") { vm.pickBatchOutputFolder() }
                                .buttonStyle(ShadcnButtonStyle(variant: .ghost, compact: true))
                                .disabled(vm.isConverting)
                            if FileManager.default.fileExists(atPath: outDir.path) {
                                Button("開く") { NSWorkspace.shared.open(outDir) }
                                    .buttonStyle(ShadcnButtonStyle(variant: .ghost, compact: true))
                            }
                        }
                    }
                }

                if vm.isBatchMode, vm.batchTotalCount > 0, (vm.isConverting || vm.batchCompletedCount > 0) {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text(vm.batchCurrentFile.isEmpty ? vm.statusNote : vm.batchCurrentFile)
                                .font(.system(size: 11.5, design: .monospaced))
                                .lineLimit(1)
                                .truncationMode(.middle)
                            Spacer()
                            Text("\(vm.batchCompletedCount) / \(vm.batchTotalCount)")
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                        }
                        ProgressView(value: Double(vm.batchCompletedCount), total: Double(max(1, vm.batchTotalCount)))
                            .progressViewStyle(.linear)
                    }
                } else if !vm.isBatchMode, let res = vm.convertedResult {
                    HStack(spacing: 10) {
                        convertMetric("COMPUTE", String(format: "%.0f ms", res.computeMs))
                        convertMetric("SPEED", String(format: "%.1f× RT", res.rtf > 0 ? 1.0 / res.rtf : 0))
                        convertMetric("FORMAT", "\(vm.exportFormat.label) · 48k")
                    }
                }

                Divider().overlay(ShadcnTheme.border(scheme))

                VStack(alignment: .leading, spacing: 10) {
                    Text("ボイスモデル")
                        .font(.system(size: 13.5, weight: .semibold))
                    LazyVGrid(columns: columns, spacing: 10) {
                        ForEach(vm.profiles) { profile in
                            let isSelected = profile.serverKey == vm.activeVoiceKey
                            HStack(spacing: 10) {
                                VoiceAvatarView(
                                    icon: profile.icon,
                                    iconURL: vm.profileStore.iconURL(for: profile.icon),
                                    size: 32
                                )
                                VStack(alignment: .leading, spacing: 2) {
                                    HStack(spacing: 5) {
                                        Text(profile.label)
                                            .font(.system(size: 12.5, weight: .semibold))
                                            .lineLimit(1)
                                        if isSelected {
                                            Circle().fill(ShadcnTheme.positive).frame(width: 6, height: 6)
                                        }
                                    }
                                    Text("\(Int(profile.targetHz)) Hz")
                                        .font(.system(size: 10.5, design: .monospaced))
                                        .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                                }
                                Spacer(minLength: 0)
                            }
                            .padding(10)
                            .background(isSelected ? ShadcnTheme.mutedSurface(scheme) : ShadcnTheme.card(scheme))
                            .clipShape(RoundedRectangle(cornerRadius: ShadcnTheme.radius, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: ShadcnTheme.radius, style: .continuous)
                                    .stroke(isSelected ? ShadcnTheme.foreground(scheme) : ShadcnTheme.border(scheme), lineWidth: isSelected ? 1.25 : 1)
                            )
                            .contentShape(Rectangle())
                            .onTapGesture { if !vm.isConverting { vm.activateProfile(profile) } }
                        }
                    }
                }

                Divider().overlay(ShadcnTheme.border(scheme))

                HStack(spacing: 20) {
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text("Pitch Shift")
                                .font(.system(size: 12))
                                .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                            Spacer()
                            Text(String(format: "%+.1f st", vm.pitchSemitones))
                                .font(.system(size: 11.5, design: .monospaced))
                        }
                        Slider(value: $vm.pitchSemitones, in: -12...12, step: 0.5) { editing in
                            if !editing { vm.applyConfig() }
                        }
                        .disabled(vm.isConverting)
                    }
                    .frame(maxWidth: 280)

                    Spacer()

                    HStack(spacing: 8) {
                        if vm.isBatchMode {
                            if vm.isConverting {
                                Button("中止") { vm.cancelBatchConversion() }
                                    .buttonStyle(ShadcnButtonStyle(variant: .destructive))
                            }
                            Button(vm.isConverting ? "変換中…" : "一括変換") {
                                vm.startBatchConversion()
                            }
                            .buttonStyle(ShadcnButtonStyle(variant: .primary))
                            .disabled(!vm.isEngineLoaded || vm.batchDiscoveredFiles.isEmpty || vm.isConverting)
                        } else {
                            if let url = vm.selectedFileURL {
                                Button("▶ 原音") { vm.audio.playAudioFile(url: url) }
                                    .buttonStyle(ShadcnButtonStyle(variant: .outline))
                            }
                            if let res = vm.convertedResult {
                                Button("▶ 変換後") { vm.audio.playWavData(res.wavData) }
                                    .buttonStyle(ShadcnButtonStyle(variant: .secondary))
                                Button("書き出し…") { vm.exportConvertedAudio() }
                                    .buttonStyle(ShadcnButtonStyle(variant: .outline))
                            }
                            Button(vm.isConverting ? "変換中…" : "変換") {
                                vm.convertSelectedFile()
                            }
                            .buttonStyle(ShadcnButtonStyle(variant: .primary))
                            .disabled(!vm.isEngineLoaded || vm.selectedFileURL == nil || vm.isConverting)
                        }
                    }
                }
            }
            .padding(22)
        }
    }

    private func convertMetric(_ label: String, _ value: String) -> some View {
        FlatCard(padding: 11, muted: true) {
            VStack(alignment: .leading, spacing: 3) {
                Text(label)
                    .font(.system(size: 10, weight: .medium, design: .monospaced))
                    .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                Text(value)
                    .font(.system(size: 16, weight: .semibold, design: .monospaced))
                    .foregroundStyle(ShadcnTheme.foreground(scheme))
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

// MARK: - Dialog C: Model Downloader (Remote models.json)

struct BaseModelsSheet: View {
    @Environment(\.dismiss) private var dismiss
    @Environment(\.colorScheme) private var scheme
    @ObservedObject var vm: StudioViewModel
    @ObservedObject var downloader: ModelDownloadManager

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("標準モデル")
                        .font(.system(size: 15, weight: .semibold))
                    Text(downloader.manifestStatus)
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                        .lineLimit(1)
                }
                Spacer()
                Button(downloader.isSyncingManifest ? "同期中…" : "カタログ更新") {
                    Task { await downloader.refreshManifest() }
                }
                .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
                .disabled(downloader.isSyncingManifest)

                Button("すべて取得") { downloader.downloadAllMissing() }
                    .buttonStyle(ShadcnButtonStyle(variant: .primary, compact: true))
            }

            Divider().overlay(ShadcnTheme.border(scheme))

            // 1-level flat list of base models loaded from remote models.json (zero Box-in-Box)
            VStack(spacing: 0) {
                ForEach(downloader.items) { spec in
                    modelRow(spec)
                    Divider().overlay(ShadcnTheme.border(scheme))
                }
            }

            // Remote manifest JSON URL + direct HF URL downloader
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    Text("Manifest JSON")
                        .font(.system(size: 11.5))
                        .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                        .frame(width: 100, alignment: .leading)
                    TextField(BaseModelCatalog.defaultManifestURL, text: $downloader.manifestURLText)
                        .textFieldStyle(.roundedBorder)
                        .font(.system(size: 11, design: .monospaced))
                }

                HStack(spacing: 8) {
                    Text("任意 HF URL")
                        .font(.system(size: 11.5))
                        .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                        .frame(width: 100, alignment: .leading)
                    TextField("https://huggingface.co/.../resolve/main/model.safetensors", text: $downloader.customDirectURL)
                        .textFieldStyle(.roundedBorder)
                        .font(.system(size: 11, design: .monospaced))
                    Button("取得") {
                        downloader.downloadCustomHF(urlString: downloader.customDirectURL)
                    }
                    .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
                    .disabled(downloader.customDirectURL.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }

                if case .downloading(let prog, let w, let t) = downloader.customDirectState {
                    HStack(spacing: 8) {
                        ProgressView(value: prog).progressViewStyle(.linear)
                        Text(t > 0 ? String(format: "%.1f/%.1f MB", w, t) : String(format: "%.1f MB", w))
                            .font(.system(size: 10.5, design: .monospaced))
                            .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                        Button("中止") { downloader.cancel(itemID: "__custom__") }
                            .buttonStyle(ShadcnButtonStyle(variant: .ghost, compact: true))
                    }
                } else if case .installed(let mb) = downloader.customDirectState {
                    Text(String(format: "カスタムモデル保存完了 (%.1f MB)", mb))
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(ShadcnTheme.positive)
                } else if case .failed(let msg) = downloader.customDirectState {
                    Text(msg)
                        .font(.system(size: 11))
                        .foregroundStyle(ShadcnTheme.destructive)
                }
            }

            HStack {
                Button("Finder で開く") { NSWorkspace.shared.open(downloader.weightsDirectory) }
                    .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
                Spacer()
                Button("閉じる") {
                    downloader.persistManifestURL()
                    vm.loadEngineIfAvailable()
                    dismiss()
                }
                .buttonStyle(ShadcnButtonStyle(variant: .primary))
            }
        }
        .padding(20)
        .frame(width: 580)
        .background(ShadcnTheme.card(scheme))
        .task {
            downloader.refreshInstalledStates()
            await downloader.refreshManifest()
        }
    }

    @ViewBuilder
    private func modelRow(_ spec: BaseModelSpec) -> some View {
        let state = downloader.states[spec.id] ?? .notInstalled
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .center, spacing: 10) {
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 6) {
                        Text(spec.name).font(.system(size: 12.5, weight: .semibold))
                        StatusBadge(text: spec.license)
                        Text(spec.sizeHint)
                            .font(.system(size: 10.5, design: .monospaced))
                            .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                    }
                    Text("\(spec.subtitle) · \(spec.filename)")
                        .font(.system(size: 11))
                        .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                        .lineLimit(1)
                }
                Spacer()

                switch state {
                case .installed(let mb):
                    StatusBadge(text: String(format: "%.1f MB", mb), dotColor: ShadcnTheme.positive)
                    Button("再取得") { downloader.download(spec) }
                        .buttonStyle(ShadcnButtonStyle(variant: .ghost, compact: true))
                case .downloading:
                    Button("中止") { downloader.cancel(itemID: spec.id) }
                        .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
                case .notInstalled, .failed:
                    Button("ダウンロード") { downloader.download(spec) }
                        .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
                }
            }

            if case .downloading(let prog, let w, let t) = state {
                HStack(spacing: 8) {
                    ProgressView(value: prog).progressViewStyle(.linear)
                    Text(t > 0 ? String(format: "%.1f / %.1f MB", w, t) : String(format: "%.1f MB", w))
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                }
            } else if case .failed(let msg) = state {
                Text(msg)
                    .font(.system(size: 11))
                    .foregroundStyle(ShadcnTheme.destructive)
            }
        }
        .padding(.vertical, 10)
    }
}

// MARK: - Dialog E: Pure Swift Apple Silicon MLX LoRA Trainer (Zero Python)

struct LoRATrainSheet: View {
    @Environment(\.dismiss) private var dismiss
    @Environment(\.colorScheme) private var scheme
    @ObservedObject var vm: StudioViewModel
    @State private var isDropTargeted = false

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("LoRA 学習")
                .font(.system(size: 15, weight: .semibold))

            Divider().overlay(ShadcnTheme.border(scheme))

            // Folder dropzone / picker
            VStack(alignment: .leading, spacing: 6) {
                Text("音声フォルダ")
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                HStack(spacing: 8) {
                    Text(vm.loraFolderURL == nil
                         ? "フォルダを選択またはドロップ"
                         : "\(vm.loraFolderURL!.lastPathComponent)  (\(vm.loraDiscoveredCount) クリップ)")
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(vm.loraFolderURL == nil ? ShadcnTheme.mutedForeground(scheme) : ShadcnTheme.foreground(scheme))
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 9)
                        .background(isDropTargeted ? ShadcnTheme.border(scheme).opacity(0.45) : ShadcnTheme.mutedSurface(scheme))
                        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 6, style: .continuous)
                                .stroke(ShadcnTheme.border(scheme), style: StrokeStyle(lineWidth: 1, dash: [4, 3]))
                        )
                        .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { providers in
                            guard let item = providers.first else { return false }
                            item.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { data, _ in
                                guard let d = data as? Data, let url = URL(dataRepresentation: d, relativeTo: nil) else { return }
                                Task { @MainActor in vm.setLoRAFolder(url) }
                            }
                            return true
                        }
                    Button("フォルダ選択…") { vm.pickLoRAFolder() }
                        .buttonStyle(ShadcnButtonStyle(variant: .outline))
                        .disabled(vm.isTrainingLoRA)
                }
            }

            // Voice Label + Hyperparameters (1-level flat, zero Box-in-Box)
            HStack(spacing: 14) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("ボイス名")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                    TextField("MyVoice", text: $vm.loraVoiceLabel)
                        .textFieldStyle(.roundedBorder)
                        .disabled(vm.isTrainingLoRA)
                }

                VStack(alignment: .leading, spacing: 4) {
                    Text("LoRA Rank")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                    Picker("", selection: $vm.loraConfig.rank) {
                        Text("r=8").tag(8)
                        Text("r=16").tag(16)
                        Text("r=32").tag(32)
                    }
                    .pickerStyle(.segmented)
                    .frame(width: 150)
                    .disabled(vm.isTrainingLoRA)
                }

                VStack(alignment: .leading, spacing: 4) {
                    Text("Steps")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                    Picker("", selection: $vm.loraConfig.steps) {
                        Text("200").tag(200)
                        Text("400").tag(400)
                        Text("1000").tag(1000)
                        Text("2000").tag(2000)
                    }
                    .labelsHidden()
                    .frame(width: 90)
                    .disabled(vm.isTrainingLoRA)
                }
            }

            if let prog = vm.loraProgress {
                Divider().overlay(ShadcnTheme.border(scheme))
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text(prog.message)
                            .font(.system(size: 11.5, design: .monospaced))
                            .lineLimit(1)
                        Spacer()
                        if prog.phase == .training && prog.etaSeconds > 0 {
                            Text(String(format: "ETA %.0fs", prog.etaSeconds))
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                        }
                    }
                    let frac = prog.totalSteps > 0 ? min(1.0, max(0.0, Double(prog.step) / Double(prog.totalSteps))) : 0
                    ProgressView(value: frac).progressViewStyle(.linear)
                }
            }

            if let res = vm.loraResult {
                Text(String(format: "完了: %d クリップ (%.1f 秒) · 推定 F0 %.0f Hz · loss %.4f → %.4f · ボイス一覧へ自動登録済み",
                            res.clipCount, res.totalAudioSeconds, res.estimatedTargetHz, res.initialLoss, res.finalLoss))
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(ShadcnTheme.positive)
            }

            if let err = vm.loraError {
                Text(err)
                    .font(.system(size: 11.5))
                    .foregroundStyle(ShadcnTheme.destructive)
            }

            Divider().overlay(ShadcnTheme.border(scheme))

            HStack {
                if vm.isTrainingLoRA {
                    Button("学習を中止") { vm.cancelLoRATraining() }
                        .buttonStyle(ShadcnButtonStyle(variant: .destructive))
                }
                Spacer()
                Button("閉じる") { dismiss() }
                    .buttonStyle(ShadcnButtonStyle(variant: .outline))
                    .disabled(vm.isTrainingLoRA)
                Button(vm.isTrainingLoRA ? "学習中…" : "学習を開始") {
                    vm.startLoRATraining()
                }
                .buttonStyle(ShadcnButtonStyle(variant: .primary))
                .disabled(vm.isTrainingLoRA || vm.loraFolderURL == nil || vm.loraDiscoveredCount == 0)
            }
        }
        .padding(20)
        .frame(width: 560)
        .background(ShadcnTheme.card(scheme))
    }
}
