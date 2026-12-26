import SwiftUI

/// Rolling level history (≈4 s) of the converted output (filled, mirrored envelope) and the raw
/// microphone input (faint outline). Redraws at a steady 30 fps from a `TimelineView` that pauses
/// while idle; the 50 Hz audio path only pushes into `LiveWaveformModel` and never touches SwiftUI.
struct LiveWaveformView: View {
    @Environment(\.colorScheme) private var scheme
    let model: LiveWaveformModel
    let isActive: Bool

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30.0, paused: !isActive)) { _ in
            Canvas(rendersAsynchronously: false) { ctx, size in
                draw(&ctx, size: size)
            }
        }
        .frame(height: 76)
        .frame(maxWidth: .infinity)
        .background(ShadcnTheme.mutedSurface(scheme))
        .clipShape(RoundedRectangle(cornerRadius: ShadcnTheme.radius, style: .continuous))
        .overlay(alignment: .topLeading) { legend }
    }

    private var legend: some View {
        HStack(spacing: 10) {
            legendItem("変換後", opacity: 0.85, filled: true)
            legendItem("入力", opacity: 0.45, filled: false)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .opacity(isActive ? 1 : 0)
    }

    private func legendItem(_ text: String, opacity: Double, filled: Bool) -> some View {
        HStack(spacing: 4) {
            Capsule()
                .fill(ShadcnTheme.foreground(scheme).opacity(opacity))
                .frame(width: 8, height: filled ? 5 : 1.5)
            Text(text)
                .font(.system(size: 9.5, weight: .medium))
                .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
        }
    }

    private func draw(_ ctx: inout GraphicsContext, size: CGSize) {
        let fg = ShadcnTheme.foreground(scheme)
        let midY = size.height / 2
        let halfH = midY - 4
        let n = model.output.count
        guard n > 1, size.width > 1 else { return }
        let dx = size.width / CGFloat(n - 1)

        // Hairline center axis (always visible → idle state).
        var axis = Path()
        axis.move(to: CGPoint(x: 0, y: midY))
        axis.addLine(to: CGPoint(x: size.width, y: midY))
        ctx.stroke(axis, with: .color(fg.opacity(isActive ? 0.12 : 0.22)), lineWidth: 1)
        guard isActive else { return }

        // Output: filled mirrored envelope, older → fainter.
        var fill = Path()
        fill.move(to: CGPoint(x: 0, y: midY))
        for i in 0 ..< n {
            fill.addLine(to: CGPoint(x: CGFloat(i) * dx, y: midY - Self.extent(model.output.value(at: i), halfH)))
        }
        for i in stride(from: n - 1, through: 0, by: -1) {
            fill.addLine(to: CGPoint(x: CGFloat(i) * dx, y: midY + Self.extent(model.output.value(at: i), halfH)))
        }
        fill.closeSubpath()
        ctx.fill(
            fill,
            with: .linearGradient(
                Gradient(colors: [fg.opacity(0.14), fg.opacity(0.82)]),
                startPoint: .zero,
                endPoint: CGPoint(x: size.width, y: 0),
            ),
        )

        // Input: faint outline (upper + mirrored lower edge).
        var upper = Path()
        var lower = Path()
        for i in 0 ..< n {
            let e = Self.extent(model.input.value(at: i), halfH)
            let x = CGFloat(i) * dx
            if i == 0 {
                upper.move(to: CGPoint(x: x, y: midY - e))
                lower.move(to: CGPoint(x: x, y: midY + e))
            } else {
                upper.addLine(to: CGPoint(x: x, y: midY - e))
                lower.addLine(to: CGPoint(x: x, y: midY + e))
            }
        }
        let line = GraphicsContext.Shading.color(fg.opacity(0.45))
        ctx.stroke(upper, with: line, style: StrokeStyle(lineWidth: 1, lineJoin: .round))
        ctx.stroke(lower, with: line, style: StrokeStyle(lineWidth: 1, lineJoin: .round))
    }

    /// Half-height in points for a normalized 0…1 level (≥ 0.5 pt so silence stays a visible hairline).
    private static func extent(_ level: Float, _ halfH: CGFloat) -> CGFloat {
        max(0.5, CGFloat(level) * halfH)
    }
}
