import AppKit
import SwiftUI

enum SettingsSection: String, CaseIterable, Identifiable {
    case audio = "Audio I/O"
    case models = "ベースモデル"
    case diagnostics = "診断"
    case about = "バージョン情報"
    var id: String { rawValue }
}

/// Settings screen with flat sidebar + 1-level form rows (zero Box-in-Box).
struct SettingsView: View {
    @Environment(\.colorScheme) private var scheme
    @ObservedObject var vm: StudioViewModel
    var embedded: Bool = false
    @State private var section: SettingsSection

    init(vm: StudioViewModel, embedded: Bool = false, initialSection: SettingsSection = .audio) {
        self.vm = vm
        self.embedded = embedded
        _section = State(initialValue: initialSection)
    }

    var body: some View {
        HStack(spacing: 0) {
            SettingsSidebar(selection: $section)

            Divider().overlay(ShadcnTheme.border(scheme))

            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    switch section {
                        case .audio:
                            audioSettings
                        case .models:
                            InlineBaseModelsSection(vm: vm, downloader: vm.downloader)
                        case .diagnostics:
                            diagnosticsSettings
                        case .about:
                            aboutSettings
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

            settingRow("仮想マイク (MVC-MLX Virtual Mic)") {
                HStack(spacing: 8) {
                    if vm.isVirtualMicActive {
                        StatusBadge(text: "有効", dotColor: ShadcnTheme.positive)
                        Button("削除") { vm.uninstallVirtualMic() }
                            .buttonStyle(ShadcnButtonStyle(variant: .ghost, compact: true))
                    } else if vm.isVirtualMicInstalled {
                        StatusBadge(text: "導入済み", dotColor: ShadcnTheme.warning)
                        Button("再導入") { vm.installVirtualMic() }
                            .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
                        Button("削除") { vm.uninstallVirtualMic() }
                            .buttonStyle(ShadcnButtonStyle(variant: .ghost, compact: true))
                    } else {
                        Button("インストール") { vm.installVirtualMic() }
                            .buttonStyle(ShadcnButtonStyle(variant: .primary, compact: true))
                    }
                }
            }

            settingRow("入力デバイス") {
                Picker("", selection: $vm.selectedInputDeviceID) {
                    ForEach(vm.inputDevices) { dev in
                        Text(dev.name).tag(dev.id)
                    }
                }
                .labelsHidden()
                .pickerStyle(.menu)
                .frame(width: 230, alignment: .trailing)
            }

            settingRow("出力デバイス") {
                Picker("", selection: $vm.selectedOutputDeviceID) {
                    ForEach(vm.outputDevices) { dev in
                        Text(dev.name).tag(dev.id)
                    }
                }
                .labelsHidden()
                .pickerStyle(.menu)
                .frame(width: 230, alignment: .trailing)
            }

            settingRow("モニター出力") {
                Toggle("", isOn: $vm.monitorEnabled)
                    .toggleStyle(.switch)
                    .labelsHidden()
            }

            settingRow("モニター出力デバイス") {
                Picker("", selection: $vm.selectedMonitorDeviceID) {
                    ForEach(vm.outputDevices.filter { $0.uid != VirtualMicManager.deviceUID }) { dev in
                        Text(dev.name).tag(dev.id)
                    }
                }
                .labelsHidden()
                .pickerStyle(.menu)
                .frame(width: 230, alignment: .trailing)
                .disabled(!vm.monitorEnabled)
            }

            settingRow("モニター音量", String(format: "%.0f%%", vm.audio.monitorGain * 100)) {
                Slider(value: Binding(
                    get: { Double(vm.audio.monitorGain) },
                    set: { vm.audio.monitorGain = Float($0) },
                ), in: 0 ... 1.5)
                    .frame(width: 230)
                    .disabled(!vm.monitorEnabled)
            }

            settingRow("デバイス一覧") {
                Button("再スキャン") { vm.rescanDevices() }
                    .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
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
                    .stroke(ShadcnTheme.border(scheme), lineWidth: 1),
            )

            HStack {
                Button("ログをコピー") {
                    let pb = NSPasteboard.general
                    pb.clearContents()
                    pb.setString(vm.logLines.joined(separator: "\n"), forType: .string)
                    vm.toasts.show("ログをクリップボードにコピーしました", kind: .success)
                }
                .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))

                Spacer()

                Button("バッファ Reset") {
                    vm.resetBuffers()
                    vm.toasts.show("ストリーミングバッファをリセットしました", kind: .success)
                }
                .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
            }
        }
    }

    private var aboutSettings: some View {
        let shortVersion = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "0.1.2"
        let buildNumber = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "3"

        return VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 14) {
                if let appIcon = NSImage(named: NSImage.applicationIconName) {
                    Image(nsImage: appIcon)
                        .resizable()
                        .interpolation(.high)
                        .frame(width: 56, height: 56)
                        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                }
                VStack(alignment: .leading, spacing: 3) {
                    Text("MVC-MLX")
                        .font(.system(size: 16, weight: .semibold))
                    Text("Version \(shortVersion) (\(buildNumber))")
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                }
                Spacer()
            }
            .padding(.bottom, 16)

            Divider().overlay(ShadcnTheme.border(scheme))

            settingRow("ランタイム") {
                Text("Swift · mlx-swift")
                    .font(.system(size: 12, design: .monospaced))
                    .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
            }

            settingRow("ライセンス") {
                Text("MIT License")
                    .font(.system(size: 12, design: .monospaced))
                    .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
            }

            settingRow(titleView: {
                HStack(spacing: 7) {
                    Image("GitHubLogo")
                        .resizable()
                        .aspectRatio(contentMode: .fit)
                        .foregroundStyle(ShadcnTheme.foreground(scheme))
                        .frame(width: 16, height: 16)
                    Text("GitHub").font(.system(size: 12.5, weight: .medium))
                }
            }) {
                Link("github.com/tkgstrator/mvc-mlx ↗", destination: URL(string: "https://github.com/tkgstrator/mvc-mlx")!)
                    .font(.system(size: 12, design: .monospaced))
            }

            settingRow(titleView: {
                HStack(spacing: 7) {
                    Image("HuggingFaceLogo")
                        .resizable()
                        .aspectRatio(contentMode: .fit)
                        .frame(width: 17, height: 17)
                    Text("Hugging Face").font(.system(size: 12.5, weight: .medium))
                }
            }) {
                Link("huggingface.co/ultemica/mvc-mlx ↗", destination: URL(string: "https://huggingface.co/ultemica/mvc-mlx")!)
                    .font(.system(size: 12, design: .monospaced))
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
                .stroke(ShadcnTheme.border(scheme), lineWidth: 1),
        )
    }

    private func sectionHeader(_ title: String) -> some View {
        Text(title)
            .font(.system(size: 15, weight: .semibold))
            .padding(.bottom, 12)
    }

    private func settingRow(_ title: String, _ subtitle: String? = nil, @ViewBuilder control: () -> some View) -> some View {
        settingRow(titleView: {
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
        }, control: control)
    }

    private func settingRow(@ViewBuilder titleView: () -> some View, @ViewBuilder control: () -> some View) -> some View {
        VStack(spacing: 0) {
            HStack(alignment: .center, spacing: 12) {
                titleView()
                Spacer()
                control()
            }
            .padding(.vertical, 11)
            Divider().overlay(ShadcnTheme.border(scheme))
        }
    }
}
