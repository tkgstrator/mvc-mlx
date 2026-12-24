import Foundation
import UniformTypeIdentifiers

public enum AudioExportFormat: String, CaseIterable, Identifiable, Sendable {
    case wav24 = "wav24"
    case wav16 = "wav16"
    case flac = "flac"
    case m4a = "m4a"

    public var id: String { rawValue }

    public var label: String {
        switch self {
        case .wav24: return "WAV 24-bit"
        case .wav16: return "WAV 16-bit"
        case .flac: return "FLAC"
        case .m4a: return "M4A (AAC)"
        }
    }

    public var fileExtension: String {
        switch self {
        case .wav24, .wav16: return "wav"
        case .flac: return "flac"
        case .m4a: return "m4a"
        }
    }

    public var utType: UTType {
        switch self {
        case .wav24, .wav16: return .wav
        case .flac: return UTType(filenameExtension: "flac") ?? .audio
        case .m4a: return .mpeg4Audio
        }
    }
}
