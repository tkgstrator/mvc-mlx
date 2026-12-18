import AppKit
import SwiftUI

struct FlatWaveBarsView: View {
    @Environment(\.colorScheme) private var scheme
    let samples: [Float]
    let isActive: Bool

    var body: some View {
        let barCount = 32
        let amps = computeBars(samples, count: barCount)
        HStack(alignment: .center, spacing: 3) {
            ForEach(0..<barCount, id: \.self) { idx in
                let h = max(0.10, min(1.0, CGFloat(amps[idx])))
                RoundedRectangle(cornerRadius: 2, style: .continuous)
                    .fill(ShadcnTheme.foreground(scheme).opacity(isActive ? (h > 0.25 ? 0.85 : 0.35) : 0.16))
                    .frame(maxWidth: .infinity)
                    .frame(height: 50 * h)
            }
        }
        .padding(.horizontal, 12)
        .frame(height: 62)
        .background(ShadcnTheme.mutedSurface(scheme))
        .clipShape(RoundedRectangle(cornerRadius: ShadcnTheme.radius, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: ShadcnTheme.radius, style: .continuous)
                .stroke(ShadcnTheme.border(scheme), lineWidth: 1)
        )
    }

    private func computeBars(_ arr: [Float], count: Int) -> [Float] {
        guard !arr.isEmpty else { return Array(repeating: 0.12, count: count) }
        var out = [Float](repeating: 0.12, count: count)
        let strideLen = max(1, arr.count / count)
        for i in 0..<count {
            let start = min(arr.count - 1, i * strideLen)
            let end = min(arr.count, start + strideLen)
            var peak: Float = 0
            for j in start..<end { peak = max(peak, abs(arr[j])) }
            out[i] = min(1.0, max(0.12, peak * 3.5))
        }
        return out
    }
}

struct RootShellView: View {
    @Environment(\.colorScheme) private var scheme
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        Group {
            if vm.needsInitialSetup {
                InitialSetupView(vm: vm, downloader: vm.downloader)
            } else {
                VStack(spacing: 0) {
                    topNavigationBar
                    Divider().overlay(ShadcnTheme.border(scheme))

                    Group {
                        switch vm.route {
                        case .live:
                            TopView(vm: vm)
                        case .convert:
                            FileConvertView(vm: vm)
                        case .settings:
                            SettingsView(vm: vm, embedded: true)
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
            }
        }
        .background(ShadcnTheme.background(scheme))
        .frame(minWidth: 760, minHeight: 560)
        .sheet(item: $vm.activeSheet) { sheet in
            switch sheet {
            case .addModel:
                AddEditModelSheet(vm: vm, existing: nil)
            case .editModel(let profile):
                AddEditModelSheet(vm: vm, existing: profile)
            case .trainLoRA:
                LoRATrainSheet(vm: vm)
            }
        }
        .onAppear { vm.startInitialSetupIfNeeded() }
    }

    private var topNavigationBar: some View {
        HStack(spacing: 12) {
            HStack(spacing: 8) {
                Text("MVC-MLX")
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(ShadcnTheme.foreground(scheme))

                StatusBadge(
                    text: vm.isLoadingEngine ? "Loading…" : (vm.isEngineLoaded ? "Ready" : "未読込"),
                    dotColor: vm.isEngineLoaded ? ShadcnTheme.positive : (vm.isLoadingEngine ? ShadcnTheme.warning : ShadcnTheme.destructive)
                )
            }

            Divider()
                .frame(height: 16)
                .overlay(ShadcnTheme.border(scheme))

            HStack(spacing: 4) {
                ForEach(RootRoute.allCases) { tab in
                    Button(tab.rawValue) { vm.route = tab }
                        .buttonStyle(ShadcnButtonStyle(variant: vm.route == tab ? .primary : .ghost, compact: true))
                }
            }

            Spacer()

            Button("LoRA 学習") { vm.activeSheet = .trainLoRA }
                .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 10)
        .background(ShadcnTheme.card(scheme))
    }
}

/// Automatic first-run setup screen shown only when required base models are missing (Zero Box-in-Box).
struct InitialSetupView: View {
    @Environment(\.colorScheme) private var scheme
    @ObservedObject var vm: StudioViewModel
    @ObservedObject var downloader: ModelDownloadManager

    private var hasError: Bool {
        downloader.hasAnyFailedRequired || vm.initialSetupError != nil
    }

    private var titleText: String {
        if vm.isLoadingEngine { return "エンジンを準備中…" }
        if hasError { return "初期設定エラー" }
        return "初期設定中…"
    }

    var body: some View {
        let stats = downloader.overallRequiredMB
        let progress = vm.isLoadingEngine ? 1.0 : downloader.overallRequiredProgress
        let pct = Int((progress * 100.0).rounded())

        VStack(spacing: 0) {
            Spacer()

            VStack(alignment: .leading, spacing: 20) {
                HStack(spacing: 14) {
                    if let appIcon = NSImage(named: NSImage.applicationIconName) {
                        Image(nsImage: appIcon)
                            .resizable()
                            .interpolation(.high)
                            .frame(width: 52, height: 52)
                            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                    }
                    VStack(alignment: .leading, spacing: 4) {
                        Text(titleText)
                            .font(.system(size: 18, weight: .semibold))
                            .foregroundStyle(ShadcnTheme.foreground(scheme))
                        Text(statusSubtitle(stats: stats, pct: pct))
                            .font(.system(size: 12, design: .monospaced))
                            .foregroundStyle(hasError ? ShadcnTheme.destructive : ShadcnTheme.mutedForeground(scheme))
                            .lineLimit(2)
                    }
                    Spacer()
                }

                VStack(alignment: .leading, spacing: 6) {
                    if vm.isLoadingEngine || downloader.isSyncingManifest {
                        ProgressView()
                            .progressViewStyle(.linear)
                            .tint(ShadcnTheme.foreground(scheme))
                    } else {
                        ProgressView(value: progress, total: 1.0)
                            .progressViewStyle(.linear)
                            .tint(hasError ? ShadcnTheme.destructive : ShadcnTheme.foreground(scheme))
                    }
                }

                VStack(spacing: 0) {
                    Divider().overlay(ShadcnTheme.border(scheme))
                    ForEach(downloader.requiredItems) { spec in
                        modelRow(spec)
                        Divider().overlay(ShadcnTheme.border(scheme))
                    }
                }

                HStack(spacing: 10) {
                    Spacer()
                    if hasError {
                        Button("あとで設定") {
                            vm.skipInitialSetup()
                            vm.route = .settings
                        }
                        .buttonStyle(ShadcnButtonStyle(variant: .outline))

                        Button("再試行") {
                            vm.retryInitialSetup()
                        }
                        .buttonStyle(ShadcnButtonStyle(variant: .primary))
                    } else {
                        Button("スキップ") {
                            vm.skipInitialSetup()
                        }
                        .buttonStyle(ShadcnButtonStyle(variant: .ghost, compact: true))
                    }
                }
            }
            .frame(maxWidth: 440)
            .padding(28)

            Spacer()
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(ShadcnTheme.background(scheme))
    }

    private func statusSubtitle(stats: (downloaded: Double, total: Double), pct: Int) -> String {
        if let err = vm.initialSetupError {
            return err
        }
        if vm.isLoadingEngine {
            return "Apple Silicon MLX 初期化中"
        }
        if downloader.isSyncingManifest {
            return "モデル一覧を取得中"
        }
        if downloader.hasAnyFailedRequired {
            return "ベースモデルのダウンロードに失敗しました"
        }
        return String(format: "%.1f / %.1f MB · %d%%", stats.downloaded, stats.total, pct)
    }

    private func modelRow(_ spec: BaseModelSpec) -> some View {
        let st = downloader.states[spec.id] ?? .notInstalled
        return HStack(spacing: 12) {
            Text(spec.name)
                .font(.system(size: 12.5, weight: .medium))
                .foregroundStyle(ShadcnTheme.foreground(scheme))
                .lineLimit(1)
            Spacer()
            switch st {
            case .installed(let sizeMB):
                HStack(spacing: 5) {
                    Image(systemName: "checkmark.circle.fill")
                        .font(.system(size: 11.5))
                        .foregroundStyle(ShadcnTheme.positive)
                    Text(String(format: "%.1f MB", sizeMB))
                        .font(.system(size: 11.5, design: .monospaced))
                        .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                }
            case .downloading(let prog, let writtenMB, let totalMB):
                HStack(spacing: 8) {
                    if totalMB > 0 {
                        Text(String(format: "%.1f / %.1f MB", writtenMB, totalMB))
                            .font(.system(size: 11.5, design: .monospaced))
                            .foregroundStyle(ShadcnTheme.foreground(scheme))
                    } else {
                        Text("\(Int((prog * 100).rounded()))%")
                            .font(.system(size: 11.5, design: .monospaced))
                            .foregroundStyle(ShadcnTheme.foreground(scheme))
                    }
                }
            case .failed(let msg):
                Text(msg)
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(ShadcnTheme.destructive)
                    .lineLimit(1)
                    .truncationMode(.tail)
                    .frame(maxWidth: 190, alignment: .trailing)
            case .notInstalled:
                Text(spec.sizeHint)
                    .font(.system(size: 11.5, design: .monospaced))
                    .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
            }
        }
        .padding(.vertical, 10)
    }
}

/// Top screen designed strictly with ZERO Box-in-Box nesting:
/// sections are separated by hairline dividers and whitespace; only interactive items carry 1px borders.
struct TopView: View {
    @Environment(\.colorScheme) private var scheme
    @ObservedObject var vm: StudioViewModel

    private let columns = [
        GridItem(.flexible(), spacing: 10),
        GridItem(.flexible(), spacing: 10),
        GridItem(.flexible(), spacing: 10),
    ]

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 22) {
                liveSection
                Divider().overlay(ShadcnTheme.border(scheme))
                voicesSection
                Divider().overlay(ShadcnTheme.border(scheme))
                quickControlsSection
            }
            .padding(22)
        }
    }

    private var liveSection: some View {
        let computeMs = vm.audio.liveComputeMs
        let chunkMs = 20.0
        let rtf = vm.audio.isRunning ? vm.audio.liveRTF : 0

        return VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .center) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("リアルタイム音声変換")
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(ShadcnTheme.foreground(scheme))
                    Text("\(vm.inputDevices.first(where: { $0.id == vm.selectedInputDeviceID })?.name ?? "Default Mic") → \(vm.outputDevices.first(where: { $0.id == vm.selectedOutputDeviceID })?.name ?? "Default Output")")
                        .font(.system(size: 11.5))
                        .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                }
                Spacer()
                HStack(spacing: 8) {
                    Button(vm.bypass ? "Bypass: ON" : "Bypass") {
                        vm.bypass.toggle()
                        vm.applyConfig()
                    }
                    .buttonStyle(ShadcnButtonStyle(variant: vm.bypass ? .secondary : .outline))
                    .disabled(!vm.isEngineLoaded)

                    Button(vm.audio.isRunning ? "■ 停止" : "● 変換を開始") {
                        vm.toggleLiveMic()
                    }
                    .buttonStyle(ShadcnButtonStyle(variant: vm.audio.isRunning ? .destructive : .primary))
                    .disabled(!vm.isEngineLoaded)
                }
            }

            FlatWaveBarsView(
                samples: vm.audio.isRunning ? vm.audio.outputWave : vm.audio.inputWave,
                isActive: vm.audio.isRunning
            )

            HStack(spacing: 10) {
                metricTile("COMPUTE / \(Int(chunkMs))ms", String(format: "%.1f ms", computeMs))
                metricTile("LIVE RTF", String(format: "%.2f×", rtf))
                metricTile("TOTAL LATENCY", "\(vm.latencyModeMs) ms")
            }
        }
    }

    private func metricTile(_ label: String, _ value: String) -> some View {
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

    private var voicesSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("ボイスモデル")
                    .font(.system(size: 13.5, weight: .semibold))
                Spacer()
            }

            LazyVGrid(columns: columns, spacing: 10) {
                ForEach(vm.profiles) { profile in
                    voiceTile(profile)
                }
                addVoiceTile
            }
        }
    }

    private func voiceTile(_ profile: VoiceModelProfile) -> some View {
        let isSelected = profile.serverKey == vm.activeVoiceKey
        return HStack(spacing: 10) {
            VoiceAvatarView(
                icon: profile.icon,
                iconURL: vm.profileStore.iconURL(for: profile.icon),
                size: 36
            )
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 5) {
                    Text(profile.label)
                        .font(.system(size: 12.5, weight: .semibold))
                        .foregroundStyle(ShadcnTheme.foreground(scheme))
                        .lineLimit(1)
                    if isSelected {
                        Circle()
                            .fill(ShadcnTheme.positive)
                            .frame(width: 6, height: 6)
                    }
                }
                Text("\(profile.archBadge) · \(Int(profile.targetHz)) Hz")
                    .font(.system(size: 10.5, design: .monospaced))
                    .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                    .lineLimit(1)
            }
            Spacer(minLength: 0)
            Menu {
                Button("ラベル・アイコンを編集…") { vm.activeSheet = .editModel(profile) }
                Divider()
                Button("削除", role: .destructive) { vm.deleteProfile(profile) }
            } label: {
                Image(systemName: "ellipsis")
                    .font(.system(size: 11))
                    .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                    .frame(width: 22, height: 22)
            }
            .menuStyle(.borderlessButton)
            .menuIndicator(.hidden)
            .frame(width: 22)
        }
        .padding(10)
        .background(isSelected ? ShadcnTheme.mutedSurface(scheme) : ShadcnTheme.card(scheme))
        .clipShape(RoundedRectangle(cornerRadius: ShadcnTheme.radius, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: ShadcnTheme.radius, style: .continuous)
                .stroke(isSelected ? ShadcnTheme.foreground(scheme) : ShadcnTheme.border(scheme), lineWidth: isSelected ? 1.25 : 1)
        )
        .contentShape(Rectangle())
        .onTapGesture { vm.activateProfile(profile) }
    }

    private var addVoiceTile: some View {
        Button {
            vm.activeSheet = .addModel
        } label: {
            HStack(spacing: 6) {
                Image(systemName: "plus")
                    .font(.system(size: 12, weight: .medium))
                Text("モデルを追加…")
                    .font(.system(size: 12.5, weight: .medium))
            }
            .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
            .frame(maxWidth: .infinity, minHeight: 56)
            .background(Color.clear)
            .clipShape(RoundedRectangle(cornerRadius: ShadcnTheme.radius, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: ShadcnTheme.radius, style: .continuous)
                    .stroke(ShadcnTheme.border(scheme), style: StrokeStyle(lineWidth: 1, dash: [4, 3]))
            )
        }
        .buttonStyle(.plain)
    }

    private var quickControlsSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("クイック調整")
                    .font(.system(size: 13.5, weight: .semibold))
                Spacer()
                HStack(spacing: 4) {
                    ForEach([80, 100, 120], id: \.self) { ms in
                        Button("\(ms) ms") {
                            vm.latencyModeMs = ms
                            vm.applyConfig()
                        }
                        .buttonStyle(ShadcnButtonStyle(variant: vm.latencyModeMs == ms ? .primary : .outline, compact: true))
                        .disabled(!vm.isEngineLoaded)
                    }
                }
            }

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
                }

                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Noise Gate")
                            .font(.system(size: 12))
                            .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                        Spacer()
                        Text("\(Int(vm.noiseGateDb)) dB")
                            .font(.system(size: 11.5, design: .monospaced))
                    }
                    Slider(value: $vm.noiseGateDb, in: -80...(-15), step: 1) { editing in
                        if !editing { vm.applyConfig() }
                    }
                }
            }
        }
    }
}
