import MVCInference
import SwiftUI

/// リアルタイム音声変換: start/stop, rolling waveform and smoothed compute metrics.
/// Observes `LiveAudioEngine` directly so `isRunning` flips redraw this section (and only it).
struct LiveSectionView: View {
    @Environment(\.colorScheme) private var scheme
    @ObservedObject var vm: StudioViewModel
    @ObservedObject var audio: LiveAudioEngine

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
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

                    Button(audio.isRunning ? "■ 停止" : "● 変換を開始") {
                        vm.toggleLiveMic()
                    }
                    .buttonStyle(ShadcnButtonStyle(variant: audio.isRunning ? .destructive : .primary))
                    .disabled(!vm.isEngineLoaded)
                }
            }

            LiveWaveformView(model: audio.waveform, isActive: audio.isRunning)

            LiveMetricTiles(metrics: audio.metrics, isRunning: audio.isRunning, preset: vm.activeLatencyPreset)
        }
    }
}

/// Smoothed COMPUTE / RTF / estimated-latency tiles. Re-renders only when `LiveMetricsSampler`
/// publishes (≈2–3×/s) or the preset changes.
struct LiveMetricTiles: View {
    @Environment(\.colorScheme) private var scheme
    @ObservedObject var metrics: LiveMetricsSampler
    let isRunning: Bool
    let preset: MVCLatencyPreset

    var body: some View {
        HStack(spacing: 10) {
            metricTile("COMPUTE / \(preset.chunkMs)ms", String(format: "%.1f ms", metrics.computeMs))
                .help(String(format: "直近の平均 / ピーク %.1f ms", metrics.peakComputeMs))
            metricTile("LIVE RTF", String(format: "%.2f×", isRunning ? metrics.rtf : 0))
            metricTile("推定遅延 (I/O除く)", String(format: "%.0f ms", estimatedLatencyMs))
                .help(LatencyDisplay.estimatedLatencyHelp)
        }
    }

    private var estimatedLatencyMs: Double {
        LatencyDisplay.estimatedLatencyMs(preset: preset, isRunning: isRunning, smoothedComputeMs: metrics.computeMs)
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
}
