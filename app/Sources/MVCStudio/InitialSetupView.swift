import AppKit
import SwiftUI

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
                case let .installed(sizeMB):
                    HStack(spacing: 5) {
                        Image(systemName: "checkmark.circle.fill")
                            .font(.system(size: 11.5))
                            .foregroundStyle(ShadcnTheme.positive)
                        Text(String(format: "%.1f MB", sizeMB))
                            .font(.system(size: 11.5, design: .monospaced))
                            .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                    }
                case let .downloading(prog, writtenMB, totalMB):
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
                case let .failed(msg):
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
