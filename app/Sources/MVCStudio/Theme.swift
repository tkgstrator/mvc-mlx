import AppKit
import SwiftUI

/// Minimal shadcn/ui-inspired Zinc flat design tokens (1px hairline borders, crisp monochrome surfaces).
enum ShadcnTheme {
    static func background(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? Color(red: 0.035, green: 0.035, blue: 0.043) : Color(red: 0.980, green: 0.980, blue: 0.984)
    }

    static func card(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? Color(red: 0.067, green: 0.067, blue: 0.075) : Color.white
    }

    static func mutedSurface(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? Color(red: 0.118, green: 0.118, blue: 0.133) : Color(red: 0.957, green: 0.957, blue: 0.965)
    }

    static func border(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? Color(red: 0.153, green: 0.153, blue: 0.165) : Color(red: 0.894, green: 0.894, blue: 0.906)
    }

    static func foreground(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? Color(red: 0.980, green: 0.980, blue: 0.984) : Color(red: 0.035, green: 0.035, blue: 0.043)
    }

    static func mutedForeground(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? Color(red: 0.631, green: 0.631, blue: 0.667) : Color(red: 0.443, green: 0.443, blue: 0.478)
    }

    static func primaryBg(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? Color(red: 0.980, green: 0.980, blue: 0.984) : Color(red: 0.094, green: 0.094, blue: 0.106)
    }

    static func primaryFg(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? Color(red: 0.035, green: 0.035, blue: 0.043) : Color.white
    }

    static let positive = Color(red: 0.086, green: 0.639, blue: 0.290)
    static let warning = Color(red: 0.851, green: 0.467, blue: 0.024)
    static let destructive = Color(red: 0.863, green: 0.149, blue: 0.149)
    static let radius: CGFloat = 8
}

struct FlatCard<Content: View>: View {
    @Environment(\.colorScheme) private var scheme
    var padding: CGFloat = 14
    var muted: Bool = false
    let content: Content

    init(padding: CGFloat = 14, muted: Bool = false, @ViewBuilder content: () -> Content) {
        self.padding = padding
        self.muted = muted
        self.content = content()
    }

    var body: some View {
        content
            .padding(padding)
            .background(muted ? ShadcnTheme.mutedSurface(scheme) : ShadcnTheme.card(scheme))
            .clipShape(RoundedRectangle(cornerRadius: ShadcnTheme.radius, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: ShadcnTheme.radius, style: .continuous)
                    .stroke(ShadcnTheme.border(scheme), lineWidth: 1)
            )
    }
}

struct ShadcnButtonStyle: ButtonStyle {
    enum Variant { case primary, secondary, outline, destructive, ghost }
    @Environment(\.colorScheme) private var scheme
    let variant: Variant
    var compact: Bool = false

    func makeBody(configuration: Configuration) -> some View {
        let bg: Color = {
            switch variant {
            case .primary: return ShadcnTheme.primaryBg(scheme)
            case .secondary: return ShadcnTheme.mutedSurface(scheme)
            case .outline: return ShadcnTheme.card(scheme)
            case .destructive: return ShadcnTheme.destructive
            case .ghost: return Color.clear
            }
        }()
        let fg: Color = {
            switch variant {
            case .primary: return ShadcnTheme.primaryFg(scheme)
            case .secondary, .outline, .ghost: return ShadcnTheme.foreground(scheme)
            case .destructive: return .white
            }
        }()
        let strokeColor: Color = (variant == .outline || variant == .secondary)
            ? ShadcnTheme.border(scheme)
            : Color.clear

        return configuration.label
            .font(.system(size: compact ? 11.5 : 12.5, weight: .medium))
            .padding(.horizontal, compact ? 9 : 13)
            .padding(.vertical, compact ? 5 : 7)
            .foregroundStyle(fg)
            .background(bg.opacity(configuration.isPressed ? 0.80 : 1.0))
            .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
            // `.ghost` has a clear background; make the padding clickable, not just the glyphs.
            .contentShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .stroke(strokeColor, lineWidth: 1)
            )
    }
}

struct StatusBadge: View {
    @Environment(\.colorScheme) private var scheme
    let text: String
    var dotColor: Color? = nil

    var body: some View {
        HStack(spacing: 5) {
            if let dotColor {
                Circle().fill(dotColor).frame(width: 6, height: 6)
            }
            Text(text)
                .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                .foregroundStyle(ShadcnTheme.foreground(scheme))
        }
        .padding(.horizontal, 7)
        .padding(.vertical, 3.5)
        .background(ShadcnTheme.mutedSurface(scheme))
        .clipShape(RoundedRectangle(cornerRadius: 5, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 5, style: .continuous)
                .stroke(ShadcnTheme.border(scheme), lineWidth: 1)
        )
    }
}

/// Renders either a user-selected custom icon image or an SF Symbol inside a flat Zinc tile.
struct VoiceAvatarView: View {
    @Environment(\.colorScheme) private var scheme
    let icon: VoiceIconKind
    let iconURL: URL?
    var size: CGFloat = 34

    var body: some View {
        Group {
            if case .image = icon, let iconURL, let nsImage = NSImage(contentsOf: iconURL) {
                Image(nsImage: nsImage)
                    .resizable()
                    .scaledToFill()
            } else {
                let symbolName: String = {
                    if case .symbol(let s) = icon { return s }
                    return "waveform"
                }()
                Image(systemName: symbolName)
                    .font(.system(size: size * 0.44, weight: .medium))
                    .foregroundStyle(ShadcnTheme.foreground(scheme))
            }
        }
        .frame(width: size, height: size)
        .background(ShadcnTheme.mutedSurface(scheme))
        .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 7, style: .continuous)
                .stroke(ShadcnTheme.border(scheme), lineWidth: 1)
        )
    }
}

/// Small ↺ icon button: restores a single control to its default; dimmed + inert when already default.
/// Reuse next to any slider/value (`ResetToDefaultButton(isDefault: …) { … }`).
struct ResetToDefaultButton: View {
    @Environment(\.colorScheme) private var scheme
    let isDefault: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Image(systemName: "arrow.counterclockwise")
                .font(.system(size: 10.5, weight: .semibold))
                .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                .frame(width: 20, height: 20)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .opacity(isDefault ? 0.3 : 1)
        .disabled(isDefault)
        .help("デフォルトに戻す")
        .accessibilityLabel("デフォルトに戻す")
    }
}

/// Flat text pill (single tinted fill, no stroke → never a box inside a box).
struct TagPill: View {
    @Environment(\.colorScheme) private var scheme
    let text: String
    var emphasized: Bool = false

    var body: some View {
        Text(text)
            .font(.system(size: 9.5, weight: .semibold))
            .foregroundStyle(emphasized ? ShadcnTheme.foreground(scheme) : ShadcnTheme.mutedForeground(scheme))
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(ShadcnTheme.foreground(scheme).opacity(emphasized ? 0.13 : 0.07))
            .clipShape(Capsule())
            .lineLimit(1)
    }
}
