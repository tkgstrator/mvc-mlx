import AppKit
import SwiftUI

enum SettingsSection: String, CaseIterable, Identifiable {
    case audio = "Audio I/O"
    case engine = "Engine"
    case models = "モデル"
    case diagnostics = "診断"
    var id: String { rawValue }
}

/// Settings screen with flat sidebar + 1-level form rows (zero Box-in-Box).
struct SettingsView: View {
    @Environment(\.colorScheme) private var scheme
    @ObservedObject var vm: StudioViewModel
    var embedded: Bool = false
    @State private var section: SettingsSection = .audio

    var body: some View {
        HStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 3) {
                ForEach(SettingsSection.allCases) { item in
                    Button {
                        section = item
                    } label: {
                        Text(item.rawValue)
                            .font(.system(size: 12.5, weight: section == item ? .semibold : .regular))
                            .foregroundStyle(section == item ? ShadcnTheme.foreground(scheme) : ShadcnTheme.mutedForeground(scheme))
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 7)
                            .background(section == item ? ShadcnTheme.mutedSurface(scheme) : Color.clear)
                            .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                    }
                    .buttonStyle(.plain)
                }
                Spacer()
            }
            .padding(14)
            .frame(width: 168)

            Divider().overlay(ShadcnTheme.border(scheme))

            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    switch section {
                    case .audio:
                        audioSettings
                    case .engine:
                        engineSettings
                    case .models:
                        modelsSettings
                    case .diagnostics:
                        diagnosticsSettings
                    }
                }
                .padding(22)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        }
        .background(ShadcnTheme.background(scheme))
        .frame(minWidth: embedded ? 640 : 620, minHeight: embedded ? 440 : 420)
    }

    private var audioSettings: some View {
        VStack(alignment: .leading, spacing: 0) {
            sectionHeader("Audio I/O")

            settingRow("入力デバイス") {
                Picker("", selection: $vm.selectedInputDeviceID) {
                    ForEach(vm.inputDevices) { dev in
                        Text(dev.name).tag(dev.id)
                    }
                }
                .labelsHidden()
                .frame(width: 220)
            }

            settingRow("出力デバイス") {
                Picker("", selection: $vm.selectedOutputDeviceID) {
                    ForEach(vm.outputDevices) { dev in
                        Text(dev.name).tag(dev.id)
                    }
                }
                .labelsHidden()
                .frame(width: 220)
            }

            settingRow("モニタ音量", String(format: "%.0f%%", vm.audio.monitorGain * 100)) {
                Slider(value: Binding(
                    get: { Double(vm.audio.monitorGain) },
                    set: { vm.audio.monitorGain = Float($0) }
                ), in: 0...1.5)
                .frame(width: 180)
            }

            settingRow("デバイス一覧") {
                Button("再スキャン") { vm.refreshDevices() }
                    .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
            }
        }
    }

    private var engineSettings: some View {
        VStack(alignment: .leading, spacing: 0) {
            sectionHeader("Engine")

            settingRow("状態", vm.isEngineLoaded ? "Ready" : "未読込") {
                Button(vm.isLoadingEngine ? "読込中…" : "再読込") {
                    vm.loadEngineIfAvailable()
                }
                .buttonStyle(ShadcnButtonStyle(variant: .primary, compact: true))
                .disabled(vm.isLoadingEngine)
            }

            settingRow("Target F0", "\(Int(vm.targetHz)) Hz") {
                Slider(value: $vm.targetHz, in: 90...420, step: 5) { editing in
                    if !editing { vm.applyConfig() }
                }
                .frame(width: 180)
            }

            settingRow("Noise Gate", "\(Int(vm.noiseGateDb)) dB") {
                Slider(value: $vm.noiseGateDb, in: -80...(-15), step: 1) { editing in
                    if !editing { vm.applyConfig() }
                }
                .frame(width: 180)
            }

            settingRow("バッファ") {
                Button("Reset") { vm.resetBuffers() }
                    .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
            }
        }
    }

    private var modelsSettings: some View {
        VStack(alignment: .leading, spacing: 0) {
            sectionHeader("モデル")

            settingRow("モデルフォルダ", vm.weightsDirectory.isEmpty ? "未指定" : vm.weightsDirectory) {
                HStack(spacing: 6) {
                    Button("Finder で開く") {
                        NSWorkspace.shared.open(vm.downloader.weightsDirectory)
                    }
                    .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
                    Button("変更…") {
                        let p = NSOpenPanel()
                        p.canChooseFiles = false
                        p.canChooseDirectories = true
                        if p.runModal() == .OK, let u = p.url {
                            vm.weightsDirectory = u.path
                            vm.persistSettings()
                        }
                    }
                    .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
                }
            }

            settingRow("標準モデル") {
                Button("ダウンロード…") { vm.activeSheet = .baseModels }
                    .buttonStyle(ShadcnButtonStyle(variant: .primary, compact: true))
            }

            HStack {
                Text("登録済みプロファイル (\(vm.profiles.count))")
                    .font(.system(size: 12, weight: .semibold))
                Spacer()
                Button("＋ モデルを追加…") { vm.activeSheet = .addModel }
                    .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
            }
            .padding(.top, 16)
            .padding(.bottom, 8)

            ForEach(vm.profiles) { profile in
                HStack(spacing: 10) {
                    VoiceAvatarView(
                        icon: profile.icon,
                        iconURL: vm.profileStore.iconURL(for: profile.icon),
                        size: 30
                    )
                    VStack(alignment: .leading, spacing: 1) {
                        Text(profile.label).font(.system(size: 12.5, weight: .medium))
                        Text("\(profile.serverKey) · \(profile.archBadge) · \(Int(profile.targetHz)) Hz")
                            .font(.system(size: 10.5, design: .monospaced))
                            .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                    }
                    Spacer()
                    Button("編集") { vm.activeSheet = .editModel(profile) }
                        .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
                    Button("削除") { vm.deleteProfile(profile) }
                        .buttonStyle(ShadcnButtonStyle(variant: .ghost, compact: true))
                }
                .padding(.vertical, 8)
                Divider().overlay(ShadcnTheme.border(scheme))
            }
        }
    }

    private var diagnosticsSettings: some View {
        VStack(alignment: .leading, spacing: 14) {
            sectionHeader("診断")

            HStack(spacing: 10) {
                diagMetric("ENGINE", "MLX")
                diagMetric("P50 / P95", String(format: "%.1f / %.1f ms", vm.p50LatencyMs, vm.p95LatencyMs))
                diagMetric("OUTPUT", "48 kHz")
            }

            ScrollView {
                Text(vm.logLines.isEmpty ? "No logs yet." : vm.logLines.joined(separator: "\n"))
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
            }
            .padding(10)
            .frame(height: 180)
            .background(ShadcnTheme.mutedSurface(scheme))
            .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .stroke(ShadcnTheme.border(scheme), lineWidth: 1)
            )

            HStack {
                Button("ログをコピー") {
                    let pb = NSPasteboard.general
                    pb.clearContents()
                    pb.setString(vm.logLines.joined(separator: "\n"), forType: .string)
                }
                .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))

                Spacer()

                Button("バッファ Reset") { vm.resetBuffers() }
                    .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
            }
        }
    }

    private func diagMetric(_ title: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.system(size: 10, weight: .medium, design: .monospaced))
                .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
            Text(value)
                .font(.system(size: 12.5, weight: .semibold, design: .monospaced))
                .lineLimit(1)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(ShadcnTheme.mutedSurface(scheme))
        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .stroke(ShadcnTheme.border(scheme), lineWidth: 1)
        )
    }

    private func sectionHeader(_ title: String) -> some View {
        Text(title)
            .font(.system(size: 15, weight: .semibold))
            .padding(.bottom, 12)
    }

    private func settingRow<Control: View>(_ title: String, _ subtitle: String? = nil, @ViewBuilder control: () -> Control) -> some View {
        VStack(spacing: 0) {
            HStack(alignment: .center, spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(title).font(.system(size: 12.5, weight: .medium))
                    if let subtitle {
                        Text(subtitle)
                            .font(.system(size: 11))
                            .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                }
                Spacer()
                control()
            }
            .padding(.vertical, 11)
            Divider().overlay(ShadcnTheme.border(scheme))
        }
    }
}
