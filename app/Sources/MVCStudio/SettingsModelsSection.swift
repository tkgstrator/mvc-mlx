import AppKit
import SwiftUI

/// Inline base model downloader embedded directly inside Settings (Zero Box-in-Box).
struct InlineBaseModelsSection: View {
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
                    Task { await vm.refreshModelCatalog() }
                }
                .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
                .disabled(downloader.isSyncingManifest)

                Button("すべて取得") { downloader.downloadAllMissing() }
                    .buttonStyle(ShadcnButtonStyle(variant: .primary, compact: true))
            }

            if vm.isNewBaseModelAvailable,
               let spec = downloader.items.first(where: { $0.filename == BaseModelCatalog.knownBaseFilenames[0] })
            {
                HStack(spacing: 8) {
                    Text("新しい日本語 48 kHz ベースモデルを取得できます（\(spec.sizeHint)）。既存のボイスは今のまま使えます。")
                        .font(.system(size: 12))
                        .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                    Spacer()
                    Button("取得") { downloader.download(spec) }
                        .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
                }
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
                    case let .installed(mb):
                        StatusBadge(text: String(format: "%.1f MB", mb), dotColor: ShadcnTheme.positive)
                        Button("再取得") { downloader.download(spec) }
                            .buttonStyle(ShadcnButtonStyle(variant: .ghost, compact: true))
                    case .downloading:
                        Button("中止") { downloader.cancel(itemID: spec.id) }
                            .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
                    case let .failed(msg):
                        // Persistent state badge; the failure detail itself was delivered as a toast.
                        StatusBadge(text: "失敗", dotColor: ShadcnTheme.destructive)
                            .help(msg)
                        Button("再試行") { downloader.download(spec) }
                            .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
                    case .notInstalled:
                        Button("ダウンロード") { downloader.download(spec) }
                            .buttonStyle(ShadcnButtonStyle(variant: .outline, compact: true))
                }
            }

            if case let .downloading(prog, w, t) = state {
                HStack(spacing: 8) {
                    ProgressView(value: prog).progressViewStyle(.linear)
                    Text(t > 0 ? String(format: "%.1f / %.1f MB", w, t) : String(format: "%.1f MB", w))
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                }
            }
        }
        .padding(.vertical, 10)
    }
}
