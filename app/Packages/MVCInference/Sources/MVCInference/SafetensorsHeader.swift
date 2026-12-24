import CryptoKit
import Foundation
import MLX

// MARK: - Errors

/// Errors raised when a LoRA adapter cannot be bound to a verified base checkpoint.
/// Adapters are NEVER merged onto an unverified / mismatching base (zero silent corruption).
public enum MVCAdapterBaseError: LocalizedError, Equatable, Sendable {
    /// The adapter needs a base checkpoint but none was supplied.
    case baseRequired(adapter: String, expectedBase: String?)
    /// The supplied base checkpoint does not exist on disk.
    case baseMissing(adapter: String, baseFilename: String)
    /// The supplied base checkpoint's SHA-256 differs from the one recorded in the adapter (or expected by the caller).
    case provenanceMismatch(adapter: String, expectedBase: String?, expectedSHA256: String, actualBase: String, actualSHA256: String)
    /// The adapter records only a base FILENAME (no SHA-256), and the supplied base file carries a different name.
    case baseNameMismatch(adapter: String, expectedBase: String, actualBase: String)
    /// Provenance is declared (`meta.base_sha256_u8` / `base_sha256` / `base_model`) but malformed, inconsistent or unreadable.
    /// It is NEVER silently downgraded to a legacy (provenance-less) adapter.
    case malformedProvenance(adapter: String, reason: String)

    public var errorDescription: String? {
        switch self {
        case .baseNameMismatch(let adapter, let expected, let actual):
            return "LoRA adapter '\(adapter)' records only the base filename \(expected) (no SHA-256) but '\(actual)' was supplied — refusing to merge"
        case .malformedProvenance(let adapter, let reason):
            return "LoRA adapter '\(adapter)' declares base provenance that is malformed (\(reason)) — refusing to load"
        case .baseRequired(let adapter, let expected):
            return "LoRA adapter '\(adapter)' requires its base model \(expected ?? "(unknown base)") but no base model was provided"
        case .baseMissing(let adapter, let base):
            return "Base model '\(base)' required by LoRA adapter '\(adapter)' is not installed"
        case .provenanceMismatch(let adapter, let expected, let expectedSHA, let actualBase, let actualSHA):
            return "LoRA adapter '\(adapter)' was trained on \(expected ?? "a different base model") (SHA-256 \(expectedSHA.prefix(12))…) "
                + "but '\(actualBase)' (SHA-256 \(actualSHA.prefix(12))…) was supplied — refusing to merge onto the wrong base"
        }
    }
}

public enum SafetensorsHeaderError: LocalizedError, Equatable, Sendable {
    case truncated(String)
    case oversizedHeader(Int)
    case malformedHeader(String)
    /// The file's size / mtime / inode changed while it was being read or hashed (TOCTOU guard).
    case fileChanged(String)

    public var errorDescription: String? {
        switch self {
        case .fileChanged(let name): return "'\(name)' changed while it was being read — retry once the file is stable"
        case .truncated(let name): return "'\(name)' is not a valid .safetensors file (truncated)"
        case .oversizedHeader(let n): return "Refusing to read a \(n)-byte .safetensors header (limit \(SafetensorsHeader.maxHeaderBytes))"
        case .malformedHeader(let why): return "Malformed .safetensors header: \(why)"
        }
    }
}

/// Structurally invalid (but parseable) model weights: missing tensors, bad scalars, mismatching LoRA dimensions…
public enum MVCWeightsError: LocalizedError, Equatable, Sendable {
    case invalid(file: String, reason: String)

    public var errorDescription: String? {
        switch self {
        case .invalid(let file, let reason): return "Invalid MVC v6 weights '\(file)': \(reason)"
        }
    }
}

// MARK: - File identity (TOCTOU guard)

/// Device + inode + size + nanosecond mtime of the symlink-RESOLVED file. Two reads that bracket an operation and yield the
/// same identity saw the same file; a difference means the file was replaced / modified mid-operation.
public struct FileIdentity: Equatable, Sendable {
    public let device: UInt64
    public let inode: UInt64
    public let size: UInt64
    public let mtimeSec: Int64
    public let mtimeNsec: Int64
    public let isRegularFile: Bool

    /// Stable `dev:inode` key (one physical file == one key, regardless of symlinks / hard links).
    public var key: String { "\(device):\(inode)" }

    public static func of(_ url: URL) throws -> FileIdentity {
        let resolved = url.resolvingSymlinksInPath()
        var st = stat()
        guard stat(resolved.path, &st) == 0 else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno), userInfo: [
                NSLocalizedDescriptionKey: "Cannot stat '\(url.lastPathComponent)': \(String(cString: strerror(errno)))",
            ])
        }
        return FileIdentity(
            device: UInt64(bitPattern: Int64(st.st_dev)), inode: UInt64(st.st_ino), size: UInt64(max(0, st.st_size)),
            mtimeSec: Int64(st.st_mtimespec.tv_sec), mtimeNsec: Int64(st.st_mtimespec.tv_nsec),
            isRegularFile: (st.st_mode & S_IFMT) == S_IFREG
        )
    }
}

// MARK: - Header info

public struct SafetensorsTensorInfo: Sendable, Equatable {
    public let dtype: String
    public let shape: [Int]
    /// Byte range relative to the start of the tensor data section.
    public let dataOffsets: [Int]
}

/// Base provenance recorded in an adapter, from header `__metadata__` and/or the compact `meta.*` tensors.
public struct AdapterProvenance: Sendable, Equatable {
    public var baseModel: String?
    /// Lowercase hex digests. Normally one; two entries (metadata + tensor) when both are present and differ.
    public var baseSHA256s: [String]

    public var isEmpty: Bool { baseModel == nil && baseSHA256s.isEmpty }
}

public struct SafetensorsHeaderInfo: Sendable, Equatable {
    public let metadata: [String: String]
    public let tensors: [String: SafetensorsTensorInfo]
    /// Absolute file offset at which the tensor data section starts.
    public let dataStart: Int

    public var tensorKeys: Set<String> { Set(tensors.keys) }
    /// Standalone LoRA adapters carry `meta.lora_rank` (see `MVCLoRATrainer`).
    public var isLoRAAdapter: Bool { tensors["meta.lora_rank"] != nil }
}

// MARK: - Header-only reader + cached SHA-256

/// Pure Swift, header-only `.safetensors` reader. Reads the 8-byte little-endian header length and the UTF-8 JSON
/// header (never any tensor payload except explicitly requested tiny `uint8` provenance tensors).
public enum SafetensorsHeader {
    public static let maxHeaderBytes = 64 * 1024 * 1024
    public static let sha256TensorKey = "meta.base_sha256_u8"
    public static let baseModelTensorKey = "meta.base_model_utf8"
    public static let metadataBaseModelKey = "base_model"
    public static let metadataBaseSHA256Key = "base_sha256"
    private static let maxSmallTensorBytes = 4096
    /// Longest base filename accepted in provenance (bytes).
    public static let maxBaseModelNameBytes = 255

    private static let dtypeByteSize: [String: Int] = [
        "BOOL": 1, "U8": 1, "I8": 1, "F8_E5M2": 1, "F8_E4M3": 1,
        "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
        "I32": 4, "U32": 4, "F32": 4,
        "I64": 8, "U64": 8, "F64": 8, "C64": 8,
    ]

    /// JSON integer ≥ 0 only: rejects booleans, fractional / exponent numbers, negatives and anything non-numeric.
    static func strictNonNegativeInt(_ any: Any) -> Int? {
        guard let n = any as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID() else { return nil }
        switch String(cString: n.objCType) {
        case "d", "f": return nil
        case "Q":
            let u = n.uint64Value
            return u <= UInt64(Int.max) ? Int(u) : nil
        default:
            let i = n.int64Value
            return i >= 0 ? Int(exactly: i) : nil
        }
    }

    public static func inspect(url: URL) throws -> SafetensorsHeaderInfo {
        let name = url.lastPathComponent
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        let fileSize = Int(try handle.seekToEnd())
        try handle.seek(toOffset: 0)
        guard let lenData = try handle.read(upToCount: 8), lenData.count == 8 else {
            throw SafetensorsHeaderError.truncated(name)
        }
        var headerLen: UInt64 = 0
        for (i, b) in lenData.enumerated() { headerLen |= UInt64(b) << (8 * UInt64(i)) }
        guard headerLen <= UInt64(maxHeaderBytes) else {
            throw SafetensorsHeaderError.oversizedHeader(headerLen > UInt64(Int.max) ? Int.max : Int(headerLen))
        }
        let n = Int(headerLen)
        guard n > 1, 8 + n <= fileSize else { throw SafetensorsHeaderError.truncated(name) }
        guard let jsonData = try handle.read(upToCount: n), jsonData.count == n else {
            throw SafetensorsHeaderError.truncated(name)
        }
        guard jsonData.first == UInt8(ascii: "{"),
              let obj = try? JSONSerialization.jsonObject(with: jsonData),
              let root = obj as? [String: Any] else {
            throw SafetensorsHeaderError.malformedHeader("header is not a JSON object")
        }

        var metadata: [String: String] = [:]
        var tensors: [String: SafetensorsTensorInfo] = [:]
        let dataStart = 8 + n
        let dataSize = fileSize - dataStart
        for (key, value) in root {
            if key == "__metadata__" {
                // `__metadata__` is optional; writers may emit null / an empty value when there is no metadata.
                if let md = value as? [String: Any] {
                    for (mk, mv) in md {
                        if let s = mv as? String {
                            metadata[mk] = s
                        } else if mk == metadataBaseModelKey || mk == metadataBaseSHA256Key {
                            // Declared provenance must never be silently dropped (it would downgrade to "legacy").
                            throw SafetensorsHeaderError.malformedHeader("metadata '\(mk)' is not a string")
                        }
                    }
                }
                continue
            }
            guard let t = value as? [String: Any], let dtype = t["dtype"] as? String,
                  let shapeRaw = t["shape"] as? [Any], let offsRaw = t["data_offsets"] as? [Any] else {
                throw SafetensorsHeaderError.malformedHeader("invalid tensor entry '\(key)'")
            }
            var shape: [Int] = []
            for e in shapeRaw {
                guard let d = strictNonNegativeInt(e) else {
                    throw SafetensorsHeaderError.malformedHeader("tensor '\(key)' has an invalid shape element")
                }
                shape.append(d)
            }
            var offs: [Int] = []
            for e in offsRaw {
                guard let o = strictNonNegativeInt(e) else {
                    throw SafetensorsHeaderError.malformedHeader("tensor '\(key)' has an invalid data offset")
                }
                offs.append(o)
            }
            guard offs.count == 2, offs[0] <= offs[1], offs[1] <= dataSize else {
                throw SafetensorsHeaderError.malformedHeader("tensor '\(key)' has out-of-range data offsets")
            }
            guard let elemSize = dtypeByteSize[dtype] else {
                throw SafetensorsHeaderError.malformedHeader("tensor '\(key)' has unsupported dtype '\(dtype)'")
            }
            var count = 1
            for d in shape {
                let (m, o) = count.multipliedReportingOverflow(by: d)
                guard !o else { throw SafetensorsHeaderError.malformedHeader("tensor '\(key)' shape overflows") }
                count = m
            }
            let (bytes, bo) = count.multipliedReportingOverflow(by: elemSize)
            guard !bo, bytes == offs[1] - offs[0] else {
                throw SafetensorsHeaderError.malformedHeader("tensor '\(key)' dtype×shape does not match its data span")
            }
            tensors[key] = SafetensorsTensorInfo(dtype: dtype, shape: shape, dataOffsets: offs)
        }
        return SafetensorsHeaderInfo(metadata: metadata, tensors: tensors, dataStart: dataStart)
    }

    /// Reads a tiny tensor's raw bytes (provenance tensors only). `nil` only when the tensor is ABSENT; an oversized or
    /// unreadable tensor throws, so it can never be mistaken for "no provenance".
    public static func readRawBytes(of key: String, info: SafetensorsHeaderInfo, url: URL) throws -> Data? {
        guard let t = info.tensors[key] else { return nil }
        let len = t.dataOffsets[1] - t.dataOffsets[0]
        guard len >= 0, len <= maxSmallTensorBytes else {
            throw SafetensorsHeaderError.malformedHeader("tensor '\(key)' is too large for a provenance tensor (\(len) bytes)")
        }
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        try handle.seek(toOffset: UInt64(info.dataStart + t.dataOffsets[0]))
        guard let d = try handle.read(upToCount: len), d.count == len else {
            throw SafetensorsHeaderError.truncated(url.lastPathComponent)
        }
        return d
    }

    private static func isHex64(_ s: String) -> Bool {
        s.utf8.count == 64 && s.utf8.allSatisfy { ($0 >= 48 && $0 <= 57) || ($0 >= 97 && $0 <= 102) || ($0 >= 65 && $0 <= 70) }
    }

    /// Validates a caller-supplied expected digest (nil/empty -> nil; otherwise exactly 64 hex chars, lowercased).
    public static func normalizedSHA256(_ s: String?) throws -> String? {
        guard let t = s?.trimmingCharacters(in: .whitespacesAndNewlines), !t.isEmpty else { return nil }
        guard isHex64(t) else {
            throw MVCAdapterBaseError.malformedProvenance(adapter: "(caller)", reason: "expected SHA-256 is not 64 hex characters")
        }
        return t.lowercased()
    }

    /// Dual provenance (header metadata + `meta.base_*` tensors) of an adapter, header-only, three-state:
    /// ABSENT (empty `AdapterProvenance`, legacy), VALID, or MALFORMED (throws `MVCAdapterBaseError.malformedProvenance`).
    /// Anything declared must be exact: `base_sha256` = 64 hex chars, `meta.base_sha256_u8` = `U8[32]`, base name = a bare
    /// UTF-8 filename; when both a metadata and a tensor form exist they must agree.
    public static func provenance(of info: SafetensorsHeaderInfo, url: URL) throws -> AdapterProvenance {
        let adapter = url.lastPathComponent
        func bad(_ reason: String) -> MVCAdapterBaseError { .malformedProvenance(adapter: adapter, reason: reason) }
        func validName(_ n: String) -> Bool {
            !n.isEmpty && n.utf8.count <= maxBaseModelNameBytes && n == (n as NSString).lastPathComponent
                && n != "." && n != ".." && !n.unicodeScalars.contains { $0.value < 32 || $0.value == 127 }
        }

        var mdSHA: String?
        if let s = info.metadata[metadataBaseSHA256Key] {
            guard isHex64(s) else { throw bad("header base_sha256 is not 64 hex characters") }
            mdSHA = s.lowercased()
        }
        var tensorSHA: String?
        if let t = info.tensors[sha256TensorKey] {
            guard t.dtype == "U8", t.shape == [32] else { throw bad("\(sha256TensorKey) must be U8[32], found \(t.dtype)\(t.shape)") }
            let raw: Data?
            do { raw = try readRawBytes(of: sha256TensorKey, info: info, url: url) } catch { throw bad("unreadable \(sha256TensorKey): \(error.localizedDescription)") }
            guard let raw, raw.count == 32 else { throw bad("\(sha256TensorKey) is unreadable") }
            tensorSHA = hexString([UInt8](raw))
        }
        if let a = mdSHA, let b = tensorSHA, a != b { throw bad("header base_sha256 and \(sha256TensorKey) disagree") }

        var mdModel: String?
        if let m = info.metadata[metadataBaseModelKey] {
            guard validName(m) else { throw bad("header base_model is not a bare filename") }
            mdModel = m
        }
        var tensorModel: String?
        if let t = info.tensors[baseModelTensorKey] {
            guard t.dtype == "U8", t.shape.count == 1, t.shape[0] >= 1, t.shape[0] <= maxBaseModelNameBytes else {
                throw bad("\(baseModelTensorKey) must be a non-empty U8 vector of at most \(maxBaseModelNameBytes) bytes")
            }
            let raw: Data?
            do { raw = try readRawBytes(of: baseModelTensorKey, info: info, url: url) } catch { throw bad("unreadable \(baseModelTensorKey): \(error.localizedDescription)") }
            guard let raw, let str = String(data: raw, encoding: .utf8), validName(str) else {
                throw bad("\(baseModelTensorKey) is not a valid UTF-8 bare filename")
            }
            tensorModel = str
        }
        if let a = mdModel, let b = tensorModel, a != b { throw bad("header base_model and \(baseModelTensorKey) disagree") }

        let sha = mdSHA ?? tensorSHA
        return AdapterProvenance(baseModel: mdModel ?? tensorModel, baseSHA256s: sha.map { [$0] } ?? [])
    }

    /// Provenance of the adapter at `url` (throws on an unreadable header or malformed declared provenance).
    public static func provenance(of url: URL) throws -> AdapterProvenance {
        try provenance(of: try inspect(url: url), url: url)
    }

    // MARK: Hex / tensor encoding

    public static func hexString(_ bytes: [UInt8]) -> String {
        bytes.map { String(format: "%02x", $0) }.joined()
    }

    public static func bytes(fromHex hex: String) -> [UInt8]? {
        let chars = Array(hex.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().utf8)
        guard chars.count % 2 == 0 else { return nil }
        func nib(_ c: UInt8) -> UInt8? {
            switch c {
            case 48...57: return c - 48
            case 97...102: return c - 87
            default: return nil
            }
        }
        var out: [UInt8] = []
        out.reserveCapacity(chars.count / 2)
        var i = 0
        while i < chars.count {
            guard let hi = nib(chars[i]), let lo = nib(chars[i + 1]) else { return nil }
            out.append(hi << 4 | lo)
            i += 2
        }
        return out
    }

    /// 32-byte digest as a `uint8[32]` tensor (`meta.base_sha256_u8`).
    public static func sha256Tensor(_ digest: [UInt8]) -> MLXArray {
        precondition(digest.count == 32, "SHA-256 digest must be 32 bytes")
        return MLXArray(digest, [32])
    }

    /// Decodes a `meta.base_sha256_u8` tensor (nil unless exactly 32 bytes).
    public static func decodeSHA256Tensor(_ array: MLXArray) -> [UInt8]? {
        guard array.ndim == 1, array.dim(0) == 32 else { return nil }
        return array.asType(.uint8).asArray(UInt8.self)
    }

    /// UTF-8 string as a `uint8[n]` tensor (`meta.base_model_utf8`).
    public static func utf8Tensor(_ string: String) -> MLXArray {
        let bytes = [UInt8](string.utf8)
        return MLXArray(bytes, [bytes.count])
    }

    public static func decodeUTF8Tensor(_ array: MLXArray) -> String? {
        guard array.ndim == 1, array.dim(0) > 0 else { return nil }
        return String(bytes: array.asType(.uint8).asArray(UInt8.self), encoding: .utf8)
    }

    // MARK: SHA-256 (streaming, cached by RESOLVED path + file identity)

    private final class Cache: @unchecked Sendable {
        let lock = NSLock()
        var entries: [String: (identity: FileIdentity, digest: [UInt8])] = [:]
    }

    private static let cache = Cache()

    /// 32-byte SHA-256 of the whole file (streamed, constant memory). Symlinks are resolved FIRST so the cache key and the
    /// identity stamp always describe the same physical file. The identity (inode/size/mtime) is compared before and after
    /// hashing; if the file changed mid-hash it is hashed once more and, if still unstable, `fileChanged` is thrown —
    /// a digest of a moving target is never returned or cached.
    public static func sha256Digest(url: URL) throws -> [UInt8] {
        let resolved = url.resolvingSymlinksInPath().standardizedFileURL
        let key = resolved.path
        for _ in 0..<2 {
            let before = try FileIdentity.of(resolved)
            cache.lock.lock()
            if let hit = cache.entries[key], hit.identity == before {
                cache.lock.unlock()
                return hit.digest
            }
            cache.lock.unlock()

            let handle = try FileHandle(forReadingFrom: resolved)
            defer { try? handle.close() }
            var hasher = SHA256()
            while true {
                let chunk: Data? = try autoreleasepool { try handle.read(upToCount: 4 << 20) }
                guard let chunk, !chunk.isEmpty else { break }
                hasher.update(data: chunk)
            }
            let digest = [UInt8](hasher.finalize())
            if let after = try? FileIdentity.of(resolved), after == before {
                cache.lock.lock()
                cache.entries[key] = (before, digest)
                cache.lock.unlock()
                return digest
            }
        }
        throw SafetensorsHeaderError.fileChanged(url.lastPathComponent)
    }

    /// Lowercase hex SHA-256 of the whole file (cached, see `sha256Digest`).
    public static func sha256Hex(url: URL) throws -> String {
        hexString(try sha256Digest(url: url))
    }
}
