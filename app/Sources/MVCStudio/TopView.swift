import AppKit
import SwiftUI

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
                case let .editModel(profile):
                    AddEditModelSheet(vm: vm, existing: profile)
                case .trainLoRA:
                    LoRATrainSheet(vm: vm)
            }
        }
        .onAppear { vm.startInitialSetupIfNeeded() }
        .studioNotifications(vm: vm)
    }

    private var topNavigationBar: some View {
        HStack(spacing: 12) {
            HStack(spacing: 8) {
                Text("MVC-MLX")
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(ShadcnTheme.foreground(scheme))

                StatusBadge(
                    text: vm.isLoadingEngine ? "Loading…" : (vm.isEngineLoaded ? "Ready" : "未読込"),
                    dotColor: vm.isEngineLoaded ? ShadcnTheme.positive : (vm.isLoadingEngine ? ShadcnTheme.warning : ShadcnTheme.destructive),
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

/// Top screen designed strictly with ZERO Box-in-Box nesting:
/// sections are separated by hairline dividers and whitespace; only interactive items carry 1px borders.
struct TopView: View {
    @Environment(\.colorScheme) private var scheme
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 22) {
                LiveSectionView(vm: vm, audio: vm.audio)
                Divider().overlay(ShadcnTheme.border(scheme))
                VoicesSectionView(vm: vm)
                Divider().overlay(ShadcnTheme.border(scheme))
                QuickControlsView(vm: vm, audio: vm.audio)
            }
            .padding(22)
        }
    }
}
