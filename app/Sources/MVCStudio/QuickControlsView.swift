import SwiftUI

/// クイック調整: latency preset, pitch, noise gate, monitor volume — each with its own ↺ reset
/// plus a single "すべてデフォルトに戻す". All defaults come from `LiveDefaults`.
struct QuickControlsView: View {
    @Environment(\.colorScheme) private var scheme
    @ObservedObject var vm: StudioViewModel
    @ObservedObject var audio: LiveAudioEngine

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text("クイック調整")
                    .font(.system(size: 13.5, weight: .semibold))
                Spacer()
                Button {
                    vm.resetAllLiveControlsToDefault()
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "arrow.counterclockwise")
                            .font(.system(size: 10, weight: .semibold))
                        Text("すべてデフォルトに戻す")
                    }
                }
                .buttonStyle(ShadcnButtonStyle(variant: .ghost, compact: true))
                .disabled(vm.isAllLiveControlsDefault)
                .opacity(vm.isAllLiveControlsDefault ? 0.45 : 1)
            }

            latencyControls

            HStack(alignment: .top, spacing: 24) {
                sliderColumn(
                    "Pitch Shift",
                    value: String(format: "%+.1f st", vm.pitchSemitones),
                    control: .pitch,
                ) {
                    Slider(value: $vm.pitchSemitones, in: LiveDefaults.pitchRange, step: LiveDefaults.pitchStep) { editing in
                        if !editing { vm.applyConfig() }
                    }
                }

                sliderColumn(
                    "Noise Gate",
                    value: "\(Int(vm.noiseGateDb)) dB",
                    control: .noiseGate,
                ) {
                    Slider(value: $vm.noiseGateDb, in: LiveDefaults.noiseGateRange, step: 1) { editing in
                        if !editing { vm.applyConfig() }
                    }
                }

                sliderColumn(
                    "モニター音量",
                    value: String(format: "%.0f%%", audio.monitorGain * 100),
                    control: .monitorGain,
                    enabled: vm.monitorEnabled,
                ) {
                    Slider(
                        value: Binding(
                            get: { Double(audio.monitorGain) },
                            set: { audio.monitorGain = Float($0) },
                        ),
                        in: LiveDefaults.monitorGainRange,
                    )
                }
            }
        }
    }

    /// Five preset buttons (from the engine's table) + ↺, then muted factual captions for the active
    /// preset. Flat: the 「実験的」 pill sits beside its button, never inside it.
    private var latencyControls: some View {
        let active = vm.activeLatencyPreset
        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Text("レイテンシ")
                    .font(.system(size: 12))
                    .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                ForEach(LiveDefaults.latencyModesMs, id: \.self) { ms in
                    Button("\(ms) ms") {
                        vm.latencyModeMs = ms
                        vm.applyConfig()
                    }
                    .buttonStyle(ShadcnButtonStyle(variant: vm.latencyModeMs == ms ? .primary : .outline, compact: true))
                    .disabled(!vm.isEngineLoaded)
                    if LiveDefaults.latencyPreset(for: ms).isExperimental {
                        TagPill(text: LatencyDisplay.experimentalTag)
                            .help(LatencyDisplay.experimentalHelp)
                    }
                }
                ResetToDefaultButton(isDefault: vm.isLiveControlDefault(.latency)) {
                    vm.resetLiveControl(.latency)
                }
                .disabled(!vm.isEngineLoaded || vm.isLiveControlDefault(.latency))
                Spacer(minLength: 0)
            }

            Text(LatencyDisplay.caption(for: active))
                .font(.system(size: 11.5))
                .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                .fixedSize(horizontal: false, vertical: true)
            if LatencyDisplay.showsMonitoringCaution(active) {
                Text(LatencyDisplay.monitoringCaution)
                    .font(.system(size: 11.5))
                    .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private func sliderColumn(
        _ title: String,
        value: String,
        control: LiveControl,
        enabled: Bool = true,
        @ViewBuilder slider: () -> some View,
    ) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Text(title)
                    .font(.system(size: 12))
                    .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                Spacer()
                Text(value)
                    .font(.system(size: 11.5, design: .monospaced))
                ResetToDefaultButton(isDefault: vm.isLiveControlDefault(control)) {
                    vm.resetLiveControl(control)
                }
                .disabled(!enabled || vm.isLiveControlDefault(control))
            }
            slider()
                .disabled(!enabled)
        }
        .frame(maxWidth: .infinity)
        .opacity(enabled ? 1 : 0.55)
    }
}
