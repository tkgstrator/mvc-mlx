import Foundation
import MVCInference

/// Result of binding one discovered `.safetensors` voice to the base checkpoint it needs.
enum AdapterBaseBinding: Equatable {
    /// Full / merged voice: loads without any base.
    case selfContained
    /// Standalone LoRA adapter bound to this installed base.
    case base(URL)
    /// Standalone LoRA adapter whose required base is not installed / not trustworthy — or a file whose header / declared
    /// provenance cannot be read. Must NOT be loaded and never enters any fallback path.
    case unresolved(reason: String)
}

/// Airtight 3-tier base resolution for standalone LoRA adapters (EVERY discovered file, with or without a profile):
///
/// 1. **Artifact provenance** — `meta.base_sha256_u8` / header `base_sha256` (exact SHA-256 match against the installed
///    known bases), then `base_model` filename. A SHA-bearing filename hit with a differing SHA is still returned (for a
///    KNOWN base) so the loader throws an explicit provenance-mismatch error. A filename WITHOUT a digest is restricted to
///    `knownBaseFilenames` (it can never point at an arbitrary merged voice); renamed / external bases need the SHA-256.
/// 2. **Trusted profile provenance** — `profile.baseModelFilename`, only when it names a known base.
/// 3. **Legacy** — provenance-less adapter without a (trusted) profile base → STRICTLY `mvc_v6_base_48k.safetensors`.
///
/// It never falls back to a newer base ("newest wins") for an unresolved adapter, and an unreadable header or malformed
/// declared provenance is `.unresolved` — never `.selfContained` / legacy.
enum AdapterBaseResolver {
    static func resolve(
        voiceURL: URL,
        profileBaseFilename: String?,
        weightsDirectory: URL,
        knownBaseFilenames: [String] = BaseModelCatalog.knownBaseFilenames,
        legacyBaseFilename: String = BaseModelCatalog.legacyBaseFilename,
    ) -> AdapterBaseBinding {
        resolveDetailed(
            voiceURL: voiceURL, profileBaseFilename: profileBaseFilename, weightsDirectory: weightsDirectory,
            knownBaseFilenames: knownBaseFilenames, legacyBaseFilename: legacyBaseFilename,
        ).binding
    }

    /// Same as `resolve`, plus the failure category (drives distinct skip toasts).
    static func resolveDetailed(
        voiceURL: URL,
        profileBaseFilename: String?,
        weightsDirectory: URL,
        knownBaseFilenames: [String] = BaseModelCatalog.knownBaseFilenames,
        legacyBaseFilename: String = BaseModelCatalog.legacyBaseFilename,
    ) -> (binding: AdapterBaseBinding, kind: MVCVoiceSkipKind?) {
        let adapterName = voiceURL.lastPathComponent
        func fail(_ reason: String, _ kind: MVCVoiceSkipKind) -> (AdapterBaseBinding, MVCVoiceSkipKind?) {
            (.unresolved(reason: reason), kind)
        }

        let info: SafetensorsHeaderInfo
        do { info = try SafetensorsHeader.inspect(url: voiceURL) } catch {
            return fail("「\(adapterName)」のヘッダを読み込めません（ファイルが破損している可能性があります）: \(error.localizedDescription)", .invalidFile)
        }
        guard info.isLoRAAdapter else { return (.selfContained, nil) }

        let provenance: AdapterProvenance
        do { provenance = try SafetensorsHeader.provenance(of: info, url: voiceURL) } catch {
            return fail("「\(adapterName)」のベース情報が不正です: \(error.localizedDescription)", .invalidFile)
        }

        let fm = FileManager.default
        // Outcome of looking a base filename up in the weights directory.
        enum Lookup { case usable(URL), missing, invalid }
        func lookup(_ filename: String) -> Lookup {
            // A bare filename inside the weights directory only (no path traversal).
            guard filename == (filename as NSString).lastPathComponent, !filename.isEmpty, filename != ".", filename != ".." else { return .missing }
            let url = weightsDirectory.appendingPathComponent(filename)
            guard fm.fileExists(atPath: url.path) else { return .missing }
            return SafetensorsHeader.isUsableBase(url: url) ? .usable(url) : .invalid
        }
        func unusable(_ name: String) -> (AdapterBaseBinding, MVCVoiceSkipKind?) {
            fail("「\(adapterName)」のベースモデル \(name) が破損しているか、ベースモデルとして無効です。再取得してください", .invalidFile)
        }

        // Tier 1: artifact provenance.
        if !provenance.isEmpty {
            if let sha = provenance.baseSHA256s.first {
                for name in knownBaseFilenames {
                    guard case let .usable(url) = lookup(name), let actual = try? SafetensorsHeader.sha256Hex(url: url) else { continue }
                    if provenance.baseSHA256s.allSatisfy({ $0 == actual }) { return (.base(url), nil) }
                }
                guard let name = provenance.baseModel else {
                    return fail(missingBaseReason(adapterName, base: nil, sha: sha), .missingBase)
                }
                switch lookup(name) {
                    case .missing: return fail(missingBaseReason(adapterName, base: name, sha: sha), .missingBase)
                    case .invalid: return unusable(name)
                    case let .usable(url):
                        // Known base with a differing digest: hand it to the loader so it throws the explicit mismatch error.
                        if knownBaseFilenames.contains(name) { return (.base(url), nil) }
                        // A renamed / external base is accepted only when its SHA-256 verifies.
                        if let actual = try? SafetensorsHeader.sha256Hex(url: url), provenance.baseSHA256s.allSatisfy({ $0 == actual }) {
                            return (.base(url), nil)
                        }
                        return fail("「\(adapterName)」のベースモデル \(name) の SHA-256 が一致しません", .baseMismatch)
                }
            }
            // Filename-only provenance: never an arbitrary file.
            guard let name = provenance.baseModel else {
                return fail(missingBaseReason(adapterName, base: nil, sha: nil), .missingBase)
            }
            guard knownBaseFilenames.contains(name) else {
                return fail("「\(adapterName)」のベースモデル \(name) は SHA-256 が記録されていないため、未対応のベース名として読み込みません", .baseMismatch)
            }
            switch lookup(name) {
                case let .usable(url): return (.base(url), nil)
                case .missing: return fail(missingBaseReason(adapterName, base: name, sha: nil), .missingBase)
                case .invalid: return unusable(name)
            }
        }

        // Tier 2: trusted profile provenance.
        if let name = profileBaseFilename?.trimmingCharacters(in: .whitespacesAndNewlines), !name.isEmpty {
            guard knownBaseFilenames.contains(name) else {
                return fail("「\(adapterName)」のベースモデル \(name) は未対応のため読み込みません", .baseMismatch)
            }
            switch lookup(name) {
                case let .usable(url): return (.base(url), nil)
                case .missing: return fail(missingBaseReason(adapterName, base: name, sha: nil), .missingBase)
                case .invalid: return unusable(name)
            }
        }

        // Tier 3: unmarked legacy adapter -> strictly the legacy base. Never a newer base.
        switch lookup(legacyBaseFilename) {
            case let .usable(url): return (.base(url), nil)
            case .missing: return fail(missingBaseReason(adapterName, base: legacyBaseFilename, sha: nil), .missingBase)
            case .invalid: return unusable(legacyBaseFilename)
        }
    }

    private static func missingBaseReason(_ adapter: String, base: String?, sha: String?) -> String {
        let name = base ?? (sha.map { "SHA-256 \($0.prefix(12))… のベースモデル" } ?? "対応するベースモデル")
        return "「\(adapter)」には \(name) が必要です。設定 › ベースモデルで取得してください"
    }
}

/// Everything `loadEngineIfAvailable` needs to hand to the engine, computed from the weights directory + profiles.
/// `build` is a pure function of its (value-type) inputs and performs blocking file I/O (directory scan, header
/// inspection, SHA-256) — call it OFF the main actor with an immutable snapshot.
struct VoiceLoadPlan: Equatable, Sendable {
    var voiceURLs: [String: URL] = [:]
    var voiceBaseURLs: [String: URL] = [:]
    /// Voices excluded up-front because their required base is unavailable / they are invalid (voice key -> reason).
    var skipped: [String: String] = [:]
    var skippedKinds: [String: MVCVoiceSkipKind] = [:]
}

extension VoiceLoadPlan {
    private static let nonVoiceStems = ["content_student", "rmvpe_student"]

    /// One voice key's checkpoint together with the profile provenance that came WITH that checkpoint (never mixed
    /// across duplicate keys).
    private struct Entry {
        var url: URL
        var profileBase: String?
        var fromProfile: Bool
    }

    private static func canonical(_ url: URL) -> String {
        url.resolvingSymlinksInPath().standardizedFileURL.path
    }

    /// Scans `directory` for voices, overlays profile checkpoints, then binds every standalone adapter to its base.
    ///
    /// - Scan results are processed in filename order so the outcome never depends on directory enumeration order.
    /// - A profile owns its checkpoint: a scan-discovered voice that resolves (symlinks included) to the same physical file
    ///   is dropped, so one file is never loaded twice under two different base bindings.
    /// - When two profiles share a `serverKey` the LAST one wins as a unit (checkpoint + its own provenance); the earlier
    ///   profile's `baseModelFilename` can never leak onto the later checkpoint.
    static func build(directory: URL, profiles: [VoiceModelProfile]) -> VoiceLoadPlan {
        var entries: [String: Entry] = [:]
        var plan = VoiceLoadPlan()
        if let files = try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil) {
            for f in files.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) where f.pathExtension.lowercased() == "safetensors" {
                let name = f.deletingPathExtension().lastPathComponent
                if nonVoiceStems.contains(where: name.contains) || name == "golden_ref" { continue }
                let key = name.replacingOccurrences(of: "mvc_v6_", with: "")
                if entries[key] != nil {
                    plan.skipped["\(key) (\(f.lastPathComponent))"] = "「\(f.lastPathComponent)」は同名キー「\(key)」の別ファイルと重複しているため読み込みません"
                    plan.skippedKinds["\(key) (\(f.lastPathComponent))"] = .invalidFile
                    continue
                }
                entries[key] = Entry(url: f, profileBase: nil, fromProfile: false)
            }
        }
        for p in profiles {
            guard let path = p.checkpointPath, path.lowercased().hasSuffix(".safetensors"),
                  FileManager.default.fileExists(atPath: path) else { continue }
            let url = URL(fileURLWithPath: path)
            let resolved = canonical(url)
            for (k, e) in entries where k != p.serverKey && !e.fromProfile && canonical(e.url) == resolved {
                entries.removeValue(forKey: k)
            }
            // Replace the whole entry: checkpoint and provenance always travel together.
            entries[p.serverKey] = Entry(url: url, profileBase: p.baseModelFilename, fromProfile: true)
        }
        for (key, e) in entries {
            let r = AdapterBaseResolver.resolveDetailed(voiceURL: e.url, profileBaseFilename: e.profileBase, weightsDirectory: directory)
            switch r.binding {
                case .selfContained: plan.voiceURLs[key] = e.url
                case let .base(base):
                    plan.voiceURLs[key] = e.url
                    plan.voiceBaseURLs[key] = base
                case let .unresolved(reason):
                    plan.skipped[key] = reason
                    plan.skippedKinds[key] = r.kind ?? .invalidFile
            }
        }
        return plan
    }
}
