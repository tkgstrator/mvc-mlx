import SwiftUI

/// ボイスモデル: base voices and LoRA-trained voices in separate labelled groups, each tile also carrying a
/// flat ベース / LoRA pill (+ "ベース: <name>" for LoRA voices whose base is recorded).
struct VoicesSectionView: View {
    @Environment(\.colorScheme) private var scheme
    @ObservedObject var vm: StudioViewModel

    private let columns = [
        GridItem(.flexible(), spacing: 10),
        GridItem(.flexible(), spacing: 10),
        GridItem(.flexible(), spacing: 10),
    ]

    private var baseProfiles: [VoiceModelProfile] { vm.profiles.filter { !$0.isLoRA } }
    private var loraProfiles: [VoiceModelProfile] { vm.profiles.filter(\.isLoRA) }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("ボイスモデル")
                .font(.system(size: 13.5, weight: .semibold))

            if !baseProfiles.isEmpty {
                group("ベース", count: baseProfiles.count, profiles: baseProfiles) { EmptyView() }
            }
            group("LoRA", count: loraProfiles.count, profiles: loraProfiles) { addVoiceTile }
        }
    }

    private func group(_ title: String, count: Int, profiles: [VoiceModelProfile], @ViewBuilder trailing: () -> some View) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("\(title) · \(count)")
                .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
            LazyVGrid(columns: columns, spacing: 10) {
                ForEach(profiles) { voiceTile($0) }
                trailing()
            }
        }
    }

    private func baseDisplayName(for profile: VoiceModelProfile) -> String? {
        guard let file = profile.baseModelFilename else { return nil }
        return vm.downloader.items.first(where: { $0.filename == file })?.name
            ?? (file as NSString).deletingPathExtension
    }

    private func voiceTile(_ profile: VoiceModelProfile) -> some View {
        let isSelected = profile.serverKey == vm.activeVoiceKey
        let baseName = baseDisplayName(for: profile)
        return HStack(spacing: 10) {
            VoiceAvatarView(
                icon: profile.icon,
                iconURL: vm.profileStore.iconURL(for: profile.icon),
                size: 36,
            )
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 5) {
                    Text(profile.label)
                        .font(.system(size: 12.5, weight: .semibold))
                        .foregroundStyle(ShadcnTheme.foreground(scheme))
                        .lineLimit(1)
                    TagPill(text: profile.isLoRA ? "LoRA" : "ベース", emphasized: profile.isLoRA)
                    if isSelected {
                        Circle()
                            .fill(ShadcnTheme.positive)
                            .frame(width: 6, height: 6)
                    }
                }
                Text("\(profile.archBadge) · \(Int(profile.targetHz)) Hz")
                    .font(.system(size: 10.5, design: .monospaced))
                    .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                    .lineLimit(1)
                if let baseName {
                    Text("ベース: \(baseName)")
                        .font(.system(size: 10))
                        .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
            }
            Spacer(minLength: 0)
            Menu {
                Button("ラベル・アイコンを編集…") { vm.activeSheet = .editModel(profile) }
                Divider()
                Button("削除", role: .destructive) { vm.deleteProfile(profile) }
            } label: {
                Image(systemName: "ellipsis")
                    .font(.system(size: 11))
                    .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
                    .frame(width: 22, height: 22)
            }
            .menuStyle(.borderlessButton)
            .menuIndicator(.hidden)
            .frame(width: 22)
        }
        .padding(10)
        .background(isSelected ? ShadcnTheme.mutedSurface(scheme) : ShadcnTheme.card(scheme))
        .clipShape(RoundedRectangle(cornerRadius: ShadcnTheme.radius, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: ShadcnTheme.radius, style: .continuous)
                .stroke(isSelected ? ShadcnTheme.foreground(scheme) : ShadcnTheme.border(scheme), lineWidth: isSelected ? 1.25 : 1),
        )
        .contentShape(Rectangle())
        .onTapGesture { vm.activateProfile(profile) }
    }

    private var addVoiceTile: some View {
        Button {
            vm.activeSheet = .addModel
        } label: {
            HStack(spacing: 6) {
                Image(systemName: "plus")
                    .font(.system(size: 12, weight: .medium))
                Text("モデルを追加…")
                    .font(.system(size: 12.5, weight: .medium))
            }
            .foregroundStyle(ShadcnTheme.mutedForeground(scheme))
            .frame(maxWidth: .infinity, minHeight: 56)
            .background(Color.clear)
            .clipShape(RoundedRectangle(cornerRadius: ShadcnTheme.radius, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: ShadcnTheme.radius, style: .continuous)
                    .stroke(ShadcnTheme.border(scheme), style: StrokeStyle(lineWidth: 1, dash: [4, 3])),
            )
        }
        .buttonStyle(.plain)
    }
}
