import AppKit
import MVCInference
import XCTest
@testable import MVCStudio

final class MVCStudioTests: XCTestCase {
    func testWavEncodingHeaderAndLength() {
        let samples = [Float](repeating: 0.25, count: 160)
        let wav = LiveAudioEngine.encodeWavPcm16(samples, sampleRate: 16000)
        XCTAssertEqual(wav.count, 44 + 160 * 2)
        XCTAssertEqual(String(data: wav.prefix(4), encoding: .ascii), "RIFF")
        XCTAssertEqual(String(data: wav.subdata(in: 8..<12), encoding: .ascii), "WAVE")
    }

    func testResampleLinearLengthAndIdentity() {
        let src = (0..<480).map { sin(Float($0) * 0.05) }
        let id = LiveAudioEngine.resampleLinear(src, from: 48000, to: 48000)
        XCTAssertEqual(id.count, 480)
        let down = LiveAudioEngine.resampleLinear(src, from: 48000, to: 16000)
        XCTAssertEqual(down.count, 160)
    }

    func testMVCEngineSnapshotAndConfigUpdate() {
        let engine = MVCEngine()
        let snap0 = engine.snapshot()
        XCTAssertFalse(snap0.isLoaded)
        XCTAssertEqual(snap0.sampleRateIn, 16000)
        XCTAssertEqual(snap0.sampleRateOut, 48000)
        XCTAssertEqual(snap0.chunkSamplesIn, 320)

        let updated = engine.updateConfig { cfg in
            cfg.latencyModeMs = 100
            cfg.targetHz = 290.0
            cfg.pitchSemitones = 2.0
            cfg.bypass = true
        }
        XCTAssertEqual(updated.config.latencyModeMs, 100)
        XCTAssertEqual(updated.config.targetHz, 290.0, accuracy: 1e-6)
        XCTAssertEqual(updated.config.pitchSemitones, 2.0, accuracy: 1e-6)
        XCTAssertTrue(updated.config.bypass)
    }

    func testVoiceProfileLabelAndCustomIconPersistence() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("mvc-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let store = VoiceProfileStore(baseDirectory: tmp)

        // Create a temporary 64x64 PNG and import it as a custom voice icon
        let srcPng = tmp.appendingPathComponent("src.png")
        let rep = NSBitmapImageRep(
            bitmapDataPlanes: nil,
            pixelsWide: 64,
            pixelsHigh: 64,
            bitsPerSample: 8,
            samplesPerPixel: 4,
            hasAlpha: true,
            isPlanar: false,
            colorSpaceName: .deviceRGB,
            bytesPerRow: 0,
            bitsPerPixel: 0
        )!
        let pngData = rep.representation(using: .png, properties: [:])!
        try pngData.write(to: srcPng)

        let iconFile = try store.importIconImage(from: srcPng)
        let profile = VoiceModelProfile(
            serverKey: "narrator_v6",
            label: "ナレーション (48k)",
            checkpointPath: "/tmp/mvc_v6_narrator_48k_infer_fp16.pt",
            icon: .image(iconFile),
            targetHz: 260.0,
            defaultPitchSemitones: 1.5,
            archBadge: "v6 48k",
            fileSizeMB: 55.2
        )
        store.saveProfiles([profile])

        let reloaded = store.loadProfiles()
        XCTAssertEqual(reloaded.count, 1)
        XCTAssertEqual(reloaded[0].label, "ナレーション (48k)")
        XCTAssertEqual(reloaded[0].icon, .image(iconFile))
        XCTAssertNotNil(store.iconURL(for: reloaded[0].icon))
    }

    func testCheckpointInspectionDetectsV6() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("mvc_v6_demo_48k.safetensors")
        try Data(repeating: 0, count: 1024).write(to: tmp)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let info = VoiceProfileStore.inspectCheckpointFile(url: tmp)
        XCTAssertEqual(info.archBadge, "v6 48k")
        XCTAssertEqual(info.suggestedKey, "demo_48k")
    }

    @MainActor
    func testRemoteManifestDecodingCachingAndInstalledDetection() throws {
        let manifestJSON = """
        {
          "schema_version": 1,
          "updated_at": "2026-12-18T00:00:00Z",
          "models": [
            {
              "id": "f0g48k",
              "name": "MVC v6 Base (f0G48k)",
              "filename": "f0G48k.pth",
              "subtitle": "48 kHz base",
              "size_hint": "~72 MB",
              "license": "MIT",
              "category": "base",
              "required": true,
              "hf_repo": "lj1995/VoiceConversionWebUI",
              "hf_path": "pretrained_v2/f0G48k.pth",
              "url": "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/pretrained_v2/f0G48k.pth?download=true",
              "sha256": null
            },
            {
              "id": "demo_extra",
              "name": "Dynamic Model Added via JSON",
              "filename": "demo_extra.pt",
              "subtitle": "Added without app update",
              "size_hint": "~10 MB",
              "license": "MIT",
              "category": "frontend",
              "required": false,
              "hf_repo": null,
              "hf_path": null,
              "url": "https://huggingface.co/org/repo/blob/main/demo_extra.pt",
              "sha256": null
            }
          ]
        }
        """.data(using: .utf8)!

        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("mvc-dl-test-\(UUID().uuidString)")
        let cacheURL = tmpDir.appendingPathComponent("models.cache.json")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        try manifestJSON.write(to: cacheURL)

        let mgr = ModelDownloadManager(weightsDirectory: tmpDir, manifestCacheURL: cacheURL)
        XCTAssertEqual(mgr.items.count, 2)
        XCTAssertEqual(mgr.items[1].id, "demo_extra")
        XCTAssertEqual(
            mgr.items[1].resolveURL()?.absoluteString,
            "https://huggingface.co/org/repo/resolve/main/demo_extra.pt"
        )
        XCTAssertEqual(mgr.missingRequiredCount, 1)

        let dummy = tmpDir.appendingPathComponent("f0G48k.pth")
        try Data(repeating: 7, count: 4096).write(to: dummy)
        mgr.refreshInstalledStates()
        XCTAssertTrue(mgr.states["f0g48k"]?.isInstalled == true)
        XCTAssertEqual(mgr.missingRequiredCount, 0)
        XCTAssertEqual(try ModelDownloadManager.sha256Hex(of: dummy).count, 64)
    }
}
