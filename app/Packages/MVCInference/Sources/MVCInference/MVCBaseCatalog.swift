import Foundation

/// Known base checkpoint / frontend filenames shared by the engine, the LoRA trainer and the app's model catalog.
public enum MVCBaseCatalog {
    /// Legacy English VCTK base. Provenance-less (pre-multi-base) LoRA adapters are bound strictly to this file.
    public static let legacyFilename = "mvc_v6_base_48k.safetensors"
    /// Japanese 48 kHz base.
    public static let japaneseFilename = "mvc_v6_base_jp_48k.safetensors"
    /// Every checkpoint that may serve as a LoRA training / adapter base, newest first.
    public static let knownFilenames: [String] = [japaneseFilename, legacyFilename]
    public static let contentFrontendFilename = "content_student_v3.safetensors"
    public static let pitchFrontendFilename = "rmvpe_student.safetensors"

    /// Filenames a trained LoRA artifact must NEVER be written to (bases + frontends), compared case-insensitively
    /// because the default macOS file system is case-insensitive.
    public static let reservedFilenames: Set<String> = Set(
        (knownFilenames + [contentFrontendFilename, pitchFrontendFilename]).map { $0.lowercased() },
    )
}

extension SafetensorsHeader {
    /// Header-level keys every usable (full, non-adapter) v6 base checkpoint must carry.
    public static let requiredBaseKeys: [String] = [
        "dec.src_lin", "meta.mrf_modes", "front.emb_w", "front.proj_w", "front.pitch_emb",
        "flow.f0.pre_w", "dec.pre_w", "dec.post_w", "dec.s0.up_w",
    ]

    private final class BaseValidityCache: @unchecked Sendable {
        let lock = NSLock()
        var entries: [String: (identity: FileIdentity, usable: Bool)] = [:]
    }

    private static let validityCache = BaseValidityCache()

    /// `true` when `url` is a regular file with a valid `.safetensors` header, is NOT a LoRA adapter, and carries the
    /// required v6 base tensors. Header-only (cheap) and cached by file identity, so a corrupt / truncated / partially
    /// downloaded file is never treated as an installed base.
    public static func isUsableBase(url: URL) -> Bool {
        guard let identity = try? FileIdentity.of(url), identity.isRegularFile else { return false }
        validityCache.lock.lock()
        if let hit = validityCache.entries[identity.key], hit.identity == identity {
            validityCache.lock.unlock()
            return hit.usable
        }
        validityCache.lock.unlock()
        var usable = false
        if let info = try? inspect(url: url), !info.isLoRAAdapter {
            usable = requiredBaseKeys.allSatisfy { info.tensors[$0] != nil }
        }
        validityCache.lock.lock()
        validityCache.entries[identity.key] = (identity, usable)
        validityCache.lock.unlock()
        return usable
    }
}
