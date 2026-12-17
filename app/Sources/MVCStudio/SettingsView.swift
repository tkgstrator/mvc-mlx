import AppKit
import SwiftUI

enum SettingsSection: String, CaseIterable, Identifiable {
    case audio = "Audio I/O"
    case engine = "MLX Engine"
    case models = "Models"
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
            sectionHeader("Audio I/O", "マイク入力・出力先デバイス・モニタリング設定")

            settingRow("入力デバイス (マイク)", "16 kHz モノラルへ自動リサンプリング") {
                Picker("", selection: $vm.selectedInputDeviceID) {
                    ForEach(vm.inputDevices) { dev in
                        Text(dev.name).tag(dev.id)
                    }
                }
                .labelsHidden()
                .frame(width: 220)
            }

            settingRow("出力デバイス", "配信・通話連携には BlackHole 2ch 等を指定") {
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

            settingRow("デバイス一覧を更新", "USB マイクや仮想デバイス接続後に再スキャン") {
                Button("再スキャン") { vm.refreshDevices() }
                    .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
            }
        }
    }

    private var engineSettings: some View {
        VStack(alignment: .leading, spacing: 0) {
            sectionHeader("MLX Engine", "Pure Swift (mlx-swift) インプロセス Apple Silicon GPU 推論")

            settingRow(
                "推論バックエンド",
                vm.isEngineLoaded
                    ? "MVC v6 (48 kHz VITS Flow + 512ch NSF-HiFiGAN ContPhase) 稼働中"
                    : "モデル未読込 — 重みディレクトリまたは Base Models (HF) を確認"
            ) {
                Button(vm.isLoadingEngine ? "読込中…" : "モデルを再読込") {
                    vm.loadEngineIfAvailable()
                }
                .buttonStyle(ShadcnButtonStyle(variant: .primary, compact: true))
                .disabled(vm.isLoadingEngine)
            }

            settingRow("Target Speaker F0", "\(Int(vm.targetHz)) Hz") {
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

            settingRow("ストリーミング状態", "ContPhase 位相アキュムレータ & FIFO を初期化") {
                Button("バッファ Reset") { vm.resetBuffers() }
                    .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
            }
        }
    }

    private var modelsSettings: some View {
        VStack(alignment: .leading, spacing: 0) {
            sectionHeader("Models & Paths", "登録済みボイスプロファイルと重みフォルダ")

            settingRow("重みディレクトリ", vm.weightsDirectory.isEmpty ? "未指定" : vm.weightsDirectory) {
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

            settingRow("ベースモデル (Hugging Face)", "ContentStudent-v3 / RMVPEStudent / MVC v6 (.safetensors) の管理") {
                Button("ダウンロード管理を開く…") { vm.activeSheet = .baseModels }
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

    private func sectionHeader(_ title: String, _ subtitle: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title).font(.system(size: 15, weight: .semibold))
            Text(subtitle)
                .font(.system(size: 11.5))
                .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
        }
        .padding(.bottom, 12)
    }

    private func settingRow<Control: View>(_ title: String, _ subtitle: String, @ViewBuilder control: () -> Control) -> some View {
        VStack(spacing: 0) {
            HStack(alignment: .center, spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(title).font(.system(size: 12.5, weight: .medium))
                    Text(subtitle)
                        .font(.system(size: 11))
                        .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
                Spacer()
                control()
            }
            .padding(.vertical, 11)
            Divider().overlay(ShadcnTheme.border(scheme))
        }
    }
}
