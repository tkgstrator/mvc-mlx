import SwiftUI

/// Flat toast stack (one surface level, 1px hairline border — zero Box-in-Box).
struct ToastHostView: View {
    @ObservedObject var center: ToastCenter
    var edge: VerticalEdge = .bottom

    var body: some View {
        VStack(spacing: 8) {
            ForEach(edge == .bottom ? center.visible : center.visible.reversed()) { item in
                ToastRow(item: item) { center.dismiss(item.id) }
                    .transition(.move(edge: edge == .bottom ? .bottom : .top).combined(with: .opacity))
            }
        }
        .padding(16)
        .onHover { center.setPaused($0) }
        .animation(.spring(response: 0.32, dampingFraction: 0.86), value: center.visible)
    }
}

private struct ToastRow: View {
    @Environment(\.colorScheme) private var scheme
    let item: ToastItem
    let onClose: () -> Void

    private var tint: Color {
        switch item.kind {
        case .success: return ShadcnTheme.positive
        case .info: return ShadcnTheme.mutedForeground(scheme)
        case .error: return ShadcnTheme.destructive
        }
    }

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 9) {
            Image(systemName: item.kind.symbolName)
                .font(.system(size: 12.5, weight: .semibold))
                .foregroundStyle(tint)
                .accessibilityHidden(true)
            Text(item.message)
                .font(.system(size: 12.5))
                .foregroundStyle(ShadcnTheme.foreground(scheme))
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
            if item.repeatCount > 1 {
                Text("×\(item.repeatCount)")
                    .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                    .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                    .accessibilityHidden(true)
            }
            Button(action: onClose) {
                Image(systemName: "xmark")
                    .font(.system(size: 9.5, weight: .semibold))
                    .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                    .frame(width: 18, height: 18)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("通知を閉じる")
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
        .frame(minWidth: 220, maxWidth: 380)
        .fixedSize(horizontal: true, vertical: false)
        .background(ShadcnTheme.card(scheme))
        .clipShape(RoundedRectangle(cornerRadius: ShadcnTheme.radius, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: ShadcnTheme.radius, style: .continuous)
                .stroke(ShadcnTheme.border(scheme), lineWidth: 1)
        )
        .shadow(color: Color.black.opacity(scheme == .dark ? 0.35 : 0.08), radius: 10, y: 3)
        .accessibilityElement(children: .contain)
        .accessibilityLabel(item.message)
    }
}

/// Where a notification presenter lives; controls which surface shows toasts / alerts
/// so the same notification is never presented twice at once.
enum NotificationPlacement {
    /// Main window root: active only while no sheet is covering it.
    case root
    /// A sheet presented from the main window (toasts at the top so they don't cover the button bar).
    case sheet
    /// Auxiliary window (standalone Settings scene): presents alerts only while it is the key window.
    case auxiliaryWindow
}

private struct StudioNotificationsModifier: ViewModifier {
    @ObservedObject var vm: StudioViewModel
    @ObservedObject var center: ToastCenter
    let placement: NotificationPlacement
    @Environment(\.controlActiveState) private var controlActiveState

    /// Same exclusivity as alerts: the key auxiliary (Settings) window shows toasts itself; otherwise the
    /// main window does (root only while no sheet covers it), so a toast is never rendered twice.
    private var showsToasts: Bool {
        switch placement {
        case .root: return vm.activeSheet == nil && !center.auxiliaryWindowIsKey
        case .sheet: return !center.auxiliaryWindowIsKey
        case .auxiliaryWindow: return controlActiveState == .key
        }
    }

    /// Exactly one surface presents the shared alert: the auxiliary (Settings) window while it is
    /// key, otherwise the top-most surface of the main window (an open sheet, else the root).
    private var presentsAlerts: Bool {
        switch placement {
        case .root: return vm.activeSheet == nil && !center.auxiliaryWindowIsKey
        case .sheet: return !center.auxiliaryWindowIsKey
        case .auxiliaryWindow: return controlActiveState == .key
        }
    }

    func body(content: Content) -> some View {
        let edge: VerticalEdge = placement == .sheet ? .top : .bottom
        content
            .overlay(alignment: edge == .top ? .top : .bottom) {
                if showsToasts {
                    ToastHostView(center: center, edge: edge)
                }
            }
            .alert(
                vm.alert?.title ?? "",
                isPresented: Binding(
                    get: { presentsAlerts && vm.alert != nil },
                    set: { shown in if !shown { vm.alert = nil } }
                ),
                presenting: vm.alert
            ) { _ in
                Button("OK", role: .cancel) { vm.alert = nil }
            } message: { alert in
                Text(alert.message)
            }
            .onChange(of: controlActiveState) { _, state in
                if placement == .auxiliaryWindow { center.auxiliaryWindowIsKey = (state == .key) }
            }
            .onAppear {
                // `onChange` does not fire for the initial state: a window that opens already key must register.
                if placement == .auxiliaryWindow { center.auxiliaryWindowIsKey = (controlActiveState == .key) }
            }
            .onDisappear {
                if placement == .auxiliaryWindow { center.auxiliaryWindowIsKey = false }
            }
    }
}

extension View {
    /// Attaches the shared toast overlay + error alert presenter for `vm`.
    func studioNotifications(vm: StudioViewModel, placement: NotificationPlacement = .root) -> some View {
        modifier(StudioNotificationsModifier(vm: vm, center: vm.toasts, placement: placement))
    }
}
