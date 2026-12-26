import Foundation
import UniformTypeIdentifiers

public enum AudioExportFormat: String, CaseIterable, Identifiable, Sendable {
    case wav24
    case wav16
    case flac
    case m4a

    public var id: String { rawValue }

    public var label: String {
        switch self {
            case .wav24: "WAV 24-bit"
            case .wav16: "WAV 16-bit"
            case .flac: "FLAC"
            case .m4a: "M4A (AAC)"
        }
    }

    public var fileExtension: String {
        switch self {
            case .wav24, .wav16: "wav"
            case .flac: "flac"
            case .m4a: "m4a"
        }
    }

    public var utType: UTType {
        switch self {
            case .wav24, .wav16: .wav
            case .flac: UTType(filenameExtension: "flac") ?? .audio
            case .m4a: .mpeg4Audio
        }
    }
}
