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
        self._section = State(initialValue: initialSection)
    }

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

    private var aboutSettings: some View {
        let shortVersion = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "0.6.0"
        let buildNumber = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "1"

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
                    GitHubMarkShape()
                        .fill(ShadcnTheme.foreground(scheme))
                        .frame(width: 15, height: 15)
                    Text("GitHub").font(.system(size: 12.5, weight: .medium))
                }
            }) {
                Link("github.com/tkgstrator/mvc-mlx ↗", destination: URL(string: "https://github.com/tkgstrator/mvc-mlx")!)
                    .font(.system(size: 12, design: .monospaced))
            }

            settingRow(titleView: {
                HStack(spacing: 7) {
                    HuggingFaceMarkView()
                        .frame(width: 16, height: 16)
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
                .stroke(ShadcnTheme.border(scheme), lineWidth: 1)
        )
    }

    private func sectionHeader(_ title: String) -> some View {
        Text(title)
            .font(.system(size: 15, weight: .semibold))
            .padding(.bottom, 12)
    }

    private func settingRow<Control: View>(_ title: String, _ subtitle: String? = nil, @ViewBuilder control: () -> Control) -> some View {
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

    private func settingRow<Title: View, Control: View>(@ViewBuilder titleView: () -> Title, @ViewBuilder control: () -> Control) -> some View {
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

/// Crisp vector GitHub Invertocat mark (normalized 24x24 SVG path).
private struct GitHubMarkShape: Shape {
    func path(in rect: CGRect) -> Path {
        let sx = rect.width / 24.0
        let sy = rect.height / 24.0
        func pt(_ x: CGFloat, _ y: CGFloat) -> CGPoint {
            CGPoint(x: rect.minX + x * sx, y: rect.minY + y * sy)
        }
        var p = Path()
        p.move(to: pt(12, 0.5))
        p.addCurve(to: pt(0, 12.5), control1: pt(5.37, 0.5), control2: pt(0, 5.87))
        p.addCurve(to: pt(8.21, 23.89), control1: pt(0, 17.8), control2: pt(3.44, 22.3))
        p.addCurve(to: pt(9, 23.3), control1: pt(8.81, 24.0), control2: pt(9, 23.63))
        p.addLine(to: pt(9, 21.08))
        p.addCurve(to: pt(4.84, 19.75), control1: pt(5.66, 21.81), control2: pt(4.96, 19.66))
        p.addCurve(to: pt(3.52, 18.01), control1: pt(4.3, 18.37), control2: pt(3.52, 18.01))
        p.addCurve(to: pt(3.6, 17.27), control1: pt(2.43, 17.27), control2: pt(3.6, 17.27))
        p.addCurve(to: pt(5.44, 18.51), control1: pt(4.8, 17.35), control2: pt(5.44, 18.51))
        p.addCurve(to: pt(9.05, 19.44), control1: pt(6.51, 20.34), control2: pt(8.25, 19.81))
        p.addCurve(to: pt(9.81, 17.85), control1: pt(9.16, 18.67), control2: pt(9.47, 18.14))
        p.addCurve(to: pt(4.34, 11.79), control1: pt(7.14, 17.55), control2: pt(4.34, 16.52))
        p.addCurve(to: pt(5.58, 8.58), control1: pt(4.34, 10.44), control2: pt(4.82, 9.34))
        p.addCurve(to: pt(5.7, 5.42), control1: pt(5.45, 8.28), control2: pt(5.04, 7.05))
        p.addCurve(to: pt(9, 6.65), control1: pt(5.7, 5.42), control2: pt(6.71, 5.1))
        p.addCurve(to: pt(12, 6.24), control1: pt(9.96, 6.38), control2: pt(10.99, 6.24))
        p.addCurve(to: pt(15, 6.65), control1: pt(13.02, 6.24), control2: pt(14.04, 6.38))
        p.addCurve(to: pt(18.3, 5.42), control1: pt(17.29, 5.1), control2: pt(18.3, 5.42))
        p.addCurve(to: pt(18.42, 8.58), control1: pt(18.96, 7.05), control2: pt(18.55, 8.28))
        p.addCurve(to: pt(19.66, 11.79), control1: pt(19.19, 9.34), control2: pt(19.66, 10.44))
        p.addCurve(to: pt(14.17, 17.84), control1: pt(19.66, 16.53), control2: pt(16.85, 17.54))
        p.addCurve(to: pt(15.05, 20.06), control1: pt(14.6, 18.21), control2: pt(15.05, 18.94))
        p.addLine(to: pt(15.05, 23.3))
        p.addCurve(to: pt(15.84, 23.89), control1: pt(15.05, 23.63), control2: pt(15.24, 24.0))
        p.addCurve(to: pt(24, 12.5), control1: pt(20.57, 22.3), control2: pt(24, 17.8))
        p.addCurve(to: pt(12, 0.5), control1: pt(24, 5.87), control2: pt(18.63, 0.5))
        p.closeSubpath()
        return p
    }
}

/// Crisp vector Hugging Face emblem (warm gold face + smiling eyes & hands).
private struct HuggingFaceMarkView: View {
    var body: some View {
        Canvas { ctx, size in
            let w = size.width
            let h = size.height
            let faceRect = CGRect(x: w * 0.08, y: h * 0.06, width: w * 0.84, height: h * 0.84)
            ctx.fill(Path(ellipseIn: faceRect), with: .color(Color(red: 1.0, green: 0.824, blue: 0.118)))
            ctx.stroke(Path(ellipseIn: faceRect), with: .color(Color(red: 0.72, green: 0.45, blue: 0.0)), lineWidth: max(0.75, w * 0.05))

            // Rosy cheeks
            let lCheek = CGRect(x: w * 0.20, y: h * 0.47, width: w * 0.14, height: h * 0.10)
            let rCheek = CGRect(x: w * 0.66, y: h * 0.47, width: w * 0.14, height: h * 0.10)
            ctx.fill(Path(ellipseIn: lCheek), with: .color(Color(red: 1.0, green: 0.54, blue: 0.22).opacity(0.65)))
            ctx.fill(Path(ellipseIn: rCheek), with: .color(Color(red: 1.0, green: 0.54, blue: 0.22).opacity(0.65)))

            // Smiling eyes
            let ink = Color(red: 0.22, green: 0.13, blue: 0.04)
            var lEye = Path()
            lEye.move(to: CGPoint(x: w * 0.28, y: h * 0.42))
            lEye.addQuadCurve(to: CGPoint(x: w * 0.42, y: h * 0.42), control: CGPoint(x: w * 0.35, y: h * 0.30))
            ctx.stroke(lEye, with: .color(ink), style: StrokeStyle(lineWidth: max(1.1, w * 0.08), lineCap: .round))

            var rEye = Path()
            rEye.move(to: CGPoint(x: w * 0.58, y: h * 0.42))
            rEye.addQuadCurve(to: CGPoint(x: w * 0.72, y: h * 0.42), control: CGPoint(x: w * 0.65, y: h * 0.30))
            ctx.stroke(rEye, with: .color(ink), style: StrokeStyle(lineWidth: max(1.1, w * 0.08), lineCap: .round))

            // Smile
            var smile = Path()
            smile.move(to: CGPoint(x: w * 0.36, y: h * 0.58))
            smile.addQuadCurve(to: CGPoint(x: w * 0.64, y: h * 0.58), control: CGPoint(x: w * 0.50, y: h * 0.73))
            ctx.stroke(smile, with: .color(ink), style: StrokeStyle(lineWidth: max(1.1, w * 0.08), lineCap: .round))

            // Hugging hands (bottom left & right)
            let lHand = Path(roundedRect: CGRect(x: w * 0.06, y: h * 0.62, width: w * 0.24, height: h * 0.28), cornerRadius: w * 0.11)
            let rHand = Path(roundedRect: CGRect(x: w * 0.70, y: h * 0.62, width: w * 0.24, height: h * 0.28), cornerRadius: w * 0.11)
            ctx.fill(lHand, with: .color(Color(red: 1.0, green: 0.77, blue: 0.08)))
            ctx.stroke(lHand, with: .color(Color(red: 0.72, green: 0.45, blue: 0.0)), lineWidth: max(0.7, w * 0.045))
            ctx.fill(rHand, with: .color(Color(red: 1.0, green: 0.77, blue: 0.08)))
            ctx.stroke(rHand, with: .color(Color(red: 0.72, green: 0.45, blue: 0.0)), lineWidth: max(0.7, w * 0.045))
        }
    }
}

/// Inline base model downloader embedded directly inside Settings (Zero Box-in-Box).
private struct InlineBaseModelsSection: View {
    @Environment(\.colorScheme) private var scheme
    @ObservedObject var vm: StudioViewModel
    @ObservedObject var downloader: ModelDownloadManager

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text("ベースモデル")
                    .font(.system(size: 15, weight: .semibold))
                Spacer()
                Button(downloader.isSyncingManifest ? "同期中…" : "更新") {
                    Task { await downloader.refreshManifest() }
                }
                .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
                .disabled(downloader.isSyncingManifest)

                Button("すべて取得") { downloader.downloadAllMissing() }
                    .buttonStyle(ShadcnButtonStyle(variant: .primary, compact: true))
            }

            Divider().overlay(ShadcnTheme.border(scheme))

            VStack(spacing: 0) {
                ForEach(downloader.items) { spec in
                    modelRow(spec)
                    Divider().overlay(ShadcnTheme.border(scheme))
                }
            }

            HStack(spacing: 8) {
                Text("保存先")
                    .font(.system(size: 12, weight: .medium))
                Text(vm.weightsDirectory.isEmpty ? downloader.weightsDirectory.path : vm.weightsDirectory)
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer()
                Button("Finder") { NSWorkspace.shared.open(downloader.weightsDirectory) }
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
                Button(vm.isLoadingEngine ? "読込中…" : "再読込") {
                    vm.loadEngineIfAvailable()
                }
                .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
                .disabled(vm.isLoadingEngine)
            }
        }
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
                        Text(spec.sizeHint)
                            .font(.system(size: 10.5, design: .monospaced))
                            .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                    }
                    Text(spec.filename)
                        .font(.system(size: 10.5, design: .monospaced))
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
