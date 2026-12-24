import AppKit
import Foundation

public enum VoiceIconKind: Codable, Equatable, Sendable {
    case symbol(String)
    case image(String) // filename stored inside Application Support/MVCStudio/icons/
}

public struct VoiceModelProfile: Codable, Identifiable, Equatable, Sendable {
    public var id: UUID
    public var serverKey: String
    public var label: String
    public var checkpointPath: String?
    public var icon: VoiceIconKind
    public var targetHz: Double
    public var defaultPitchSemitones: Double
    public var archBadge: String
    public var fileSizeMB: Double?
    /// Filename of the base checkpoint a LoRA voice was trained from (nil for base voices and
    /// for profiles saved before this field existed — `Codable` decodes a missing key as nil).
    public var baseModelFilename: String?

    /// `true` for LoRA-trained voices. Legacy profiles carry no explicit marker, so fall back to the
    /// badge ("LoRA r16", "v6 48k LoRA") and the `_lora_` filename convention.
    public var isLoRA: Bool {
        if baseModelFilename != nil { return true }
        if archBadge.localizedCaseInsensitiveContains("lora") { return true }
        return (checkpointPath ?? "").localizedCaseInsensitiveContains("_lora_")
    }

    public init(
        id: UUID = UUID(),
        serverKey: String,
        label: String,
        checkpointPath: String? = nil,
        icon: VoiceIconKind = .symbol("waveform"),
        targetHz: Double = 285.0,
        defaultPitchSemitones: Double = 0.0,
        archBadge: String = "v6 48k",
        fileSizeMB: Double? = nil,
        baseModelFilename: String? = nil
    ) {
        self.id = id
        self.serverKey = serverKey
        self.label = label
        self.checkpointPath = checkpointPath
        self.icon = icon
        self.targetHz = targetHz
        self.defaultPitchSemitones = defaultPitchSemitones
        self.archBadge = archBadge
        self.fileSizeMB = fileSizeMB
        self.baseModelFilename = baseModelFilename
    }
}

public enum VoiceIconPresets {
    public static let symbols: [String] = [
        "waveform",
        "mic.fill",
        "person.wave.2.fill",
        "sparkles",
        "music.note",
        "headphones",
        "radio.fill",
        "bolt.fill",
        "star.fill",
        "moon.stars.fill",
        "flame.fill",
        "cpu",
    ]
}

/// Persists custom voice labels, icon images, and per-voice DSP defaults to Application Support.
public final class VoiceProfileStore {
    public let baseDirectory: URL
    public let iconsDirectory: URL
    public let profilesFile: URL

    public init(baseDirectory: URL? = nil) {
        if let baseDirectory {
            self.baseDirectory = baseDirectory
        } else {
            let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
                ?? URL(fileURLWithPath: NSTemporaryDirectory())
            self.baseDirectory = appSupport.appendingPathComponent("MVCStudio", isDirectory: true)
        }
        self.iconsDirectory = self.baseDirectory.appendingPathComponent("icons", isDirectory: true)
        self.profilesFile = self.baseDirectory.appendingPathComponent("profiles.json")
        try? FileManager.default.createDirectory(at: self.iconsDirectory, withIntermediateDirectories: true)
    }

    public func loadProfiles() -> [VoiceModelProfile] {
        guard let data = try? Data(contentsOf: profilesFile),
              let decoded = try? JSONDecoder().decode([VoiceModelProfile].self, from: data) else {
            return []
        }
        return decoded
    }

    public func saveProfiles(_ profiles: [VoiceModelProfile]) {
        try? FileManager.default.createDirectory(at: baseDirectory, withIntermediateDirectories: true)
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? enc.encode(profiles) {
            try? data.write(to: profilesFile, options: .atomic)
        }
    }

    public func iconURL(for icon: VoiceIconKind) -> URL? {
        guard case .image(let filename) = icon else { return nil }
        let url = iconsDirectory.appendingPathComponent(filename)
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    /// Crops/scales a user-chosen image into a crisp 160x160 PNG stored in the local icons directory.
    public func importIconImage(from sourceURL: URL) throws -> String {
        guard let image = NSImage(contentsOf: sourceURL) else {
            throw NSError(domain: "MVCStudio", code: 20, userInfo: [NSLocalizedDescriptionKey: "Unsupported image format"])
        }
        let targetSize = NSSize(width: 160, height: 160)
        let rep = NSBitmapImageRep(
            bitmapDataPlanes: nil,
            pixelsWide: Int(targetSize.width),
            pixelsHigh: Int(targetSize.height),
            bitsPerSample: 8,
            samplesPerPixel: 4,
            hasAlpha: true,
            isPlanar: false,
            colorSpaceName: .deviceRGB,
            bytesPerRow: 0,
            bitsPerPixel: 0
        )
        guard let rep, let ctx = NSGraphicsContext(bitmapImageRep: rep) else {
            throw NSError(domain: "MVCStudio", code: 21, userInfo: [NSLocalizedDescriptionKey: "Failed to create icon bitmap"])
        }
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = ctx
        let srcSize = image.size
        let side = min(srcSize.width, srcSize.height)
        let srcRect = NSRect(
            x: (srcSize.width - side) * 0.5,
            y: (srcSize.height - side) * 0.5,
            width: side,
            height: side
        )
        image.draw(in: NSRect(origin: .zero, size: targetSize), from: srcRect, operation: .copy, fraction: 1.0)
        NSGraphicsContext.restoreGraphicsState()

        guard let pngData = rep.representation(using: .png, properties: [:]) else {
            throw NSError(domain: "MVCStudio", code: 22, userInfo: [NSLocalizedDescriptionKey: "Failed to encode PNG icon"])
        }
        let filename = "\(UUID().uuidString.lowercased()).png"
        let dst = iconsDirectory.appendingPathComponent(filename)
        try FileManager.default.createDirectory(at: iconsDirectory, withIntermediateDirectories: true)
        try pngData.write(to: dst, options: .atomic)
        return filename
    }

    public func deleteIconIfCustom(_ icon: VoiceIconKind) {
        if case .image(let filename) = icon {
            try? FileManager.default.removeItem(at: iconsDirectory.appendingPathComponent(filename))
        }
    }

    public static func inspectCheckpointFile(url: URL) -> (sizeMB: Double, archBadge: String, suggestedKey: String) {
        let attrs = try? FileManager.default.attributesOfItem(atPath: url.path)
        let bytes = (attrs?[.size] as? NSNumber)?.doubleValue ?? 0
        let sizeMB = bytes / (1024.0 * 1024.0)
        let stem = url.deletingPathExtension().lastPathComponent
        let lower = stem.lowercased()
        let arch: String
        if lower.contains("v6") || lower.contains("vits") {
            arch = "v6 48k"
        } else if lower.contains("nsfhifi") || lower.contains("large48") {
            arch = "v5 48k"
        } else if lower.contains("oq4e") {
            arch = "oQ4e"
        } else {
            arch = "48k/24k"
        }
        let cleaned = stem
            .replacingOccurrences(of: "mvc_v6_", with: "")
            .replacingOccurrences(of: "_48k_infer_fp16", with: "")
            .replacingOccurrences(of: "_infer_fp16", with: "")
        return (sizeMB, arch, cleaned.isEmpty ? stem : cleaned)
    }
}
