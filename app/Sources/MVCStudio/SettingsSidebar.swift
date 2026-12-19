import SwiftUI

/// Flat settings sidebar. The whole row (padding + trailing empty space) is the hit target,
/// not just the text glyphs — `.buttonStyle(.plain)` only hit-tests opaque content, so the
/// row declares an explicit `contentShape`.
struct SettingsSidebar: View {
    @Binding var selection: SettingsSection

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            ForEach(SettingsSection.allCases) { item in
                SettingsSidebarRow(title: item.rawValue, isSelected: selection == item) {
                    selection = item
                }
            }
            Spacer()
        }
        .padding(14)
        .frame(width: 168)
    }
}

private struct SettingsSidebarRow: View {
    @Environment(\.colorScheme) private var scheme
    let title: String
    let isSelected: Bool
    let action: () -> Void
    @State private var isHovered = false

    private var rowShape: RoundedRectangle {
        RoundedRectangle(cornerRadius: 6, style: .continuous)
    }

    private var fill: Color {
        if isSelected { return ShadcnTheme.mutedSurface(scheme) }
        if isHovered { return ShadcnTheme.mutedSurface(scheme).opacity(0.6) }
        return Color.clear
    }

    var body: some View {
        Button(action: action) {
            Text(title)
                .font(.system(size: 12.5, weight: isSelected ? .semibold : .regular))
                .foregroundStyle(isSelected || isHovered ? ShadcnTheme.foreground(scheme) : ShadcnTheme.mutedForeground(scheme))
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 10)
                .padding(.vertical, 7)
                .background(fill, in: rowShape)
                .contentShape(rowShape)
        }
        .buttonStyle(.plain)
        .onHover { isHovered = $0 }
        .accessibilityAddTraits(isSelected ? [.isSelected] : [])
    }
}
