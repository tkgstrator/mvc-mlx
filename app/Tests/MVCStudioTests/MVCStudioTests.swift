import AppKit
import AVFoundation
import CoreAudio
import Darwin
import MVCInference
@testable import MVCStudio
import SwiftUI
import XCTest

final class MVCStudioTests: XCTestCase {
    func testWavEncodingHeaderAndLength() {
        let samples = [Float](repeating: 0.25, count: 160)
        let wav = LiveAudioEngine.encodeWavPcm16(samples, sampleRate: 16000)
        XCTAssertEqual(wav.count, 44 + 160 * 2)
        XCTAssertEqual(String(data: wav.prefix(4), encoding: .ascii), "RIFF")
        XCTAssertEqual(String(data: wav.subdata(in: 8 ..< 12), encoding: .ascii), "WAVE")
    }

    func testResampleLinearLengthAndIdentity() {
        let src = (0 ..< 480).map { sin(Float($0) * 0.05) }
        let id = LiveAudioEngine.resampleLinear(src, from: 48000, to: 48000)
        XCTAssertEqual(id.count, 480)
        let down = LiveAudioEngine.resampleLinear(src, from: 48000, to: 16000)
        XCTAssertEqual(down.count, 160)
    }

    @MainActor
    func testInputTapRunsOffMainActorWithoutIsolationTrap() throws {
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 2))
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 480))
        buffer.frameLength = 480
        for ch in 0 ..< 2 {
            let ptr = try XCTUnwrap(buffer.floatChannelData?[ch])
            for i in 0 ..< 480 { ptr[i] = 0.25 }
        }
        let time = AVAudioTime(sampleTime: 0, atRate: 48_000)

        let exp = expectation(description: "tap callback executes on background audio queue")
        let tapBlock = LiveAudioEngine.makeInputTapBlock(sampleRate: 48_000, channelCount: 2) { pcm16 in
            XCTAssertEqual(pcm16.count, 160)
            exp.fulfill()
        }
        DispatchQueue(label: "test.RealtimeMessenger.mServiceQueue").async {
            tapBlock(buffer, time)
        }
        wait(for: [exp], timeout: 2.0)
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
        let rep = try XCTUnwrap(NSBitmapImageRep(
            bitmapDataPlanes: nil,
            pixelsWide: 64,
            pixelsHigh: 64,
            bitsPerSample: 8,
            samplesPerPixel: 4,
            hasAlpha: true,
            isPlanar: false,
            colorSpaceName: .deviceRGB,
            bytesPerRow: 0,
            bitsPerPixel: 0,
        ))
        let pngData = try XCTUnwrap(rep.representation(using: .png, properties: [:]))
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
            fileSizeMB: 55.2,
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
        let manifestJSON = try XCTUnwrap("""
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
        """.data(using: .utf8))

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
            "https://huggingface.co/org/repo/resolve/main/demo_extra.pt",
        )
        XCTAssertEqual(mgr.missingRequiredCount, 1)

        let dummy = tmpDir.appendingPathComponent("f0G48k.pth")
        try Data(repeating: 7, count: 4096).write(to: dummy)
        mgr.refreshInstalledStates()
        XCTAssertTrue(mgr.states["f0g48k"]?.isInstalled == true)
        XCTAssertEqual(mgr.missingRequiredCount, 0)
        XCTAssertEqual(try ModelDownloadManager.sha256Hex(of: dummy).count, 64)
    }

    func testMultiFormatAudioExportAndFolderDiscovery() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("mvc-fmt-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let sr = 48000
        let samples = (0 ..< sr).map { Float(sin(2.0 * Double.pi * 440.0 * Double($0) / Double(sr))) * 0.30 }

        // 1. Create real audio inputs covering ALL supported extensions (.wav 16/24-bit, .flac, .m4a, .aiff, .caf)
        var inputFiles: [(name: String, url: URL)] = []
        for fmt in AudioExportFormat.allCases {
            let u = tmp.appendingPathComponent("in_\(fmt.rawValue).\(fmt.fileExtension)")
            try LiveAudioEngine.writeAudioFile(samples, sampleRate: sr, format: fmt, to: u)
            inputFiles.append((fmt.rawValue, u))
        }
        // Also generate .aiff and .caf inputs via AVAudioFile
        let pcmFmt = try XCTUnwrap(AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Double(sr), channels: 1, interleaved: false))
        let buf = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: pcmFmt, frameCapacity: AVAudioFrameCount(samples.count)))
        buf.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer { buf.floatChannelData![0].update(from: $0.baseAddress!, count: samples.count) }

        let aiffURL = tmp.appendingPathComponent("in_aiff.aiff")
        do {
            let aiffFile = try AVAudioFile(forWriting: aiffURL, settings: [
                AVFormatIDKey: kAudioFormatLinearPCM,
                AVSampleRateKey: Double(sr),
                AVNumberOfChannelsKey: 1,
                AVLinearPCMBitDepthKey: 16,
                AVLinearPCMIsBigEndianKey: true,
                AVLinearPCMIsFloatKey: false,
            ], commonFormat: .pcmFormatFloat32, interleaved: false)
            try aiffFile.write(from: buf)
        }
        inputFiles.append(("aiff", aiffURL))

        let cafURL = tmp.appendingPathComponent("in_caf.caf")
        do {
            let cafFile = try AVAudioFile(forWriting: cafURL, settings: [
                AVFormatIDKey: kAudioFormatLinearPCM,
                AVSampleRateKey: Double(sr),
                AVNumberOfChannelsKey: 1,
                AVLinearPCMBitDepthKey: 32,
                AVLinearPCMIsFloatKey: true,
            ], commonFormat: .pcmFormatFloat32, interleaved: false)
            try cafFile.write(from: buf)
        }
        inputFiles.append(("caf", cafURL))

        // 2. Full 6-input x 4-output extension conversion matrix (24 real combinations)
        let matrixOut = tmp.appendingPathComponent("matrix_out")
        try FileManager.default.createDirectory(at: matrixOut, withIntermediateDirectories: true)
        for (inLabel, inURL) in inputFiles {
            let pcm16k = try LiveAudioEngine.loadAs16kMonoPCM(url: inURL)
            XCTAssertGreaterThan(pcm16k.count, 14_000, "Decoded length too short for \(inLabel)")
            XCTAssertLessThan(pcm16k.count, 18_000, "Decoded length too long for \(inLabel)")
            let rms = sqrt(pcm16k.reduce(0.0) { $0 + Double($1 * $1) } / Double(pcm16k.count))
            XCTAssertGreaterThan(rms, 0.08, "Silent decode for \(inLabel)")

            let out48k = LiveAudioEngine.resampleLinear(pcm16k, from: 16000.0, to: 48000.0)
            for outFmt in AudioExportFormat.allCases {
                let dst = matrixOut.appendingPathComponent("\(inLabel)_to_\(outFmt.rawValue).\(outFmt.fileExtension)")
                try LiveAudioEngine.writeAudioFile(out48k, sampleRate: 48000, format: outFmt, to: dst)
                let attrs = try FileManager.default.attributesOfItem(atPath: dst.path)
                XCTAssertGreaterThan((attrs[.size] as? NSNumber)?.intValue ?? 0, 100)
                let readable = try AVAudioFile(forReading: dst)
                XCTAssertEqual(Int(readable.processingFormat.sampleRate), 48000, "Wrong SR for \(inLabel)->\(outFmt.rawValue)")
                XCTAssertGreaterThan(readable.length, 40_000, "Truncated output for \(inLabel)->\(outFmt.rawValue)")
            }
        }
    }

    func testNestedBatchFolderConversionPreservesStructureAndSkipsNonAudio() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("mvc-batch-test-\(UUID().uuidString)")
        let inRoot = tmp.appendingPathComponent("input")
        let subA = inRoot.appendingPathComponent("groupA")
        let subB = inRoot.appendingPathComponent("groupB/nested")
        try FileManager.default.createDirectory(at: subA, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: subB, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let sr = 48000
        let samples = (0 ..< (sr / 2)).map { Float(sin(2.0 * Double.pi * 330.0 * Double($0) / Double(sr))) * 0.28 }
        try LiveAudioEngine.writeAudioFile(samples, sampleRate: sr, format: .wav16, to: subA.appendingPathComponent("clip1.wav"))
        try LiveAudioEngine.writeAudioFile(samples, sampleRate: sr, format: .flac, to: subA.appendingPathComponent("clip2.flac"))
        try LiveAudioEngine.writeAudioFile(samples, sampleRate: sr, format: .m4a, to: subB.appendingPathComponent("clip3.m4a"))
        try LiveAudioEngine.writeAudioFile(samples, sampleRate: sr, format: .wav24, to: inRoot.appendingPathComponent("root_clip.wav"))
        // Non-audio & hidden files must be ignored
        try Data("not audio".utf8).write(to: inRoot.appendingPathComponent("notes.txt"))
        try LiveAudioEngine.writeAudioFile(samples, sampleRate: sr, format: .wav16, to: inRoot.appendingPathComponent(".hidden.wav"))

        let discovered = LiveAudioEngine.discoverAudioFiles(in: inRoot)
        XCTAssertEqual(discovered.count, 4)
        XCTAssertFalse(discovered.contains { $0.lastPathComponent == "notes.txt" || $0.lastPathComponent == ".hidden.wav" })

        let engine = MVCEngine()
        _ = engine.updateConfig { $0.bypass = true }
        let inRootPath = inRoot.standardizedFileURL.path

        for outFmt in AudioExportFormat.allCases {
            let outRoot = tmp.appendingPathComponent("out_\(outFmt.rawValue)")
            for src in discovered {
                let srcPath = src.standardizedFileURL.path
                let relPath = String(srcPath.dropFirst(inRootPath.count + 1))
                let dst = outRoot
                    .appendingPathComponent(relPath)
                    .deletingPathExtension()
                    .appendingPathExtension(outFmt.fileExtension)
                let pcm16k = try LiveAudioEngine.loadAs16kMonoPCM(url: src)
                let (out48k, _) = engine.convertUtterance(pcm16k, mode: .offline)
                try LiveAudioEngine.writeAudioFile(out48k, sampleRate: 48000, format: outFmt, to: dst)
            }

            let expectedRel = [
                "groupA/clip1.\(outFmt.fileExtension)",
                "groupA/clip2.\(outFmt.fileExtension)",
                "groupB/nested/clip3.\(outFmt.fileExtension)",
                "root_clip.\(outFmt.fileExtension)",
            ]
            for rel in expectedRel {
                let f = outRoot.appendingPathComponent(rel)
                XCTAssertTrue(FileManager.default.fileExists(atPath: f.path), "Missing batch output \(rel)")
                let readable = try AVAudioFile(forReading: f)
                XCTAssertEqual(Int(readable.processingFormat.sampleRate), 48000)
                XCTAssertGreaterThan(readable.length, 20_000)
            }
        }
    }

    func testVirtualMicDriverBundleAndLoopbackIO() throws {
        guard let driverURL = VirtualMicManager.bundledDriverURL else {
            XCTFail("MVCVirtualMic.driver was not bundled into MVCStudio.app/Contents/Library/Audio/")
            return
        }
        let binaryURL = driverURL.appendingPathComponent("Contents/MacOS/MVCVirtualMic")
        let plistURL = driverURL.appendingPathComponent("Contents/Info.plist")
        XCTAssertTrue(FileManager.default.fileExists(atPath: binaryURL.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: plistURL.path))

        // Verify Info.plist registers kAudioServerPlugInTypeUUID factory
        let plistData = try Data(contentsOf: plistURL)
        let plist = try PropertyListSerialization.propertyList(from: plistData, format: nil) as? [String: Any]
        let factories = plist?["CFPlugInFactories"] as? [String: String]
        XCTAssertEqual(factories?["7A8B1C42-3E94-4D6F-A921-5C4E8B2F1D01"], "MVCVirtualMic_Create")

        guard let handle = dlopen(binaryURL.path, RTLD_NOW | RTLD_LOCAL) else {
            let err = dlerror().map { String(cString: $0) } ?? "unknown"
            XCTFail("dlopen failed: \(err)")
            return
        }
        defer { dlclose(handle) }

        XCTAssertNotNil(dlsym(handle, "MVCVirtualMic_Create"), "Missing MVCVirtualMic_Create factory symbol")
        guard let selfTestSym = dlsym(handle, "MVCVirtualMic_SelfTest") else {
            XCTFail("Missing MVCVirtualMic_SelfTest symbol")
            return
        }
        typealias SelfTestFn = @convention(c) () -> OSStatus
        let runSelfTest = unsafeBitCast(selfTestSym, to: SelfTestFn.self)
        XCTAssertEqual(runSelfTest(), noErr, "MVCVirtualMic CoreAudio HAL loopback self-test failed")
    }

    @MainActor
    func testInitialSetupStateTransitionsAndWeightedProgress() throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("mvc-setup-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        // Isolated manifest cache: the built-in catalog is under test, not whatever this machine synced last.
        let vm = StudioViewModel(downloader: ModelDownloadManager(
            weightsDirectory: tmpDir, manifestCacheURL: tmpDir.appendingPathComponent("models.cache.json"),
        ))
        vm.isEngineLoaded = false
        vm.didSkipInitialSetup = false
        vm.isRunningInitialSetup = false

        XCTAssertEqual(vm.downloader.missingRequiredCount, 3)
        XCTAssertTrue(vm.needsInitialSetup)
        XCTAssertEqual(vm.downloader.overallRequiredProgress, 0.0, accuracy: 1e-6)

        // Partial download progress should be weighted by MB
        vm.downloader.states = [
            "mvc_v6_base_jp_48k": .installed(sizeMB: 77.0),
            "content_student_v3": .installed(sizeMB: 36.0),
            "rmvpe_student": .downloading(progress: 4.1 / 6.0, writtenMB: 4.1, totalMB: 6.0),
        ]
        XCTAssertEqual(vm.downloader.overallRequiredProgress, (77.0 + 36.0 + 4.1) / 119.0, accuracy: 1e-3)
        XCTAssertTrue(vm.downloader.isDownloadingAnyRequired)
        XCTAssertFalse(vm.downloader.hasAnyFailedRequired)

        // Failed state detection
        vm.downloader.states["rmvpe_student"] = .failed("Offline")
        XCTAssertTrue(vm.downloader.hasAnyFailedRequired)

        // Skipping dismisses initial setup cleanly
        vm.skipInitialSetup()
        XCTAssertFalse(vm.needsInitialSetup)

        // Once all required weights are present on disk, setup is no longer needed
        vm.didSkipInitialSetup = false
        for spec in vm.downloader.requiredItems {
            try Data(repeating: 1, count: 4096).write(to: tmpDir.appendingPathComponent(spec.filename))
        }
        vm.downloader.refreshInstalledStates()
        XCTAssertEqual(vm.downloader.missingRequiredCount, 0)
        XCTAssertEqual(vm.downloader.overallRequiredProgress, 1.0, accuracy: 1e-6)
        XCTAssertFalse(vm.needsInitialSetup)
    }

    @MainActor
    func testExportScreenshotsIfRequested() throws {
        guard let outPath = ProcessInfo.processInfo.environment["MVC_EXPORT_SCREENSHOTS_DIR"], !outPath.isEmpty else {
            return
        }
        let outDir = URL(fileURLWithPath: outPath, isDirectory: true)
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

        // Verify newly exported base model bundle loads cleanly if MVC_VERIFY_BASE_DIR is provided
        if let baseDirPath = ProcessInfo.processInfo.environment["MVC_VERIFY_BASE_DIR"], !baseDirPath.isEmpty {
            let baseDir = URL(fileURLWithPath: baseDirPath, isDirectory: true)
            let eng = MVCEngine()
            try eng.loadModels(
                contentURL: baseDir.appendingPathComponent("content_student_v3.safetensors"),
                rmvpeURL: baseDir.appendingPathComponent("rmvpe_student.safetensors"),
                voiceURLs: ["base_48k": baseDir.appendingPathComponent("mvc_v6_base_48k.safetensors")],
                warmup: true,
            )
            XCTAssertTrue(eng.snapshot().isLoaded)
        }

        // Build clean demo state for README screenshots
        let vm = StudioViewModel()
        vm.isEngineLoaded = true
        vm.isLoadingEngine = false
        vm.latencyModeMs = 120
        vm.pitchSemitones = 0.0
        vm.targetHz = 270.0
        vm.noiseGateDb = -60.0
        vm.devices = [
            AudioDeviceInfo(id: 101, uid: "usb-mic", name: "Studio USB Microphone", hasInput: true, hasOutput: false),
            AudioDeviceInfo(id: 202, uid: VirtualMicManager.deviceUID, name: VirtualMicManager.deviceName, hasInput: true, hasOutput: true),
            AudioDeviceInfo(id: 303, uid: "headphones", name: "Mac Studio Headphones", hasInput: false, hasOutput: true),
        ]
        vm.selectedInputDeviceID = 101
        vm.selectedOutputDeviceID = 202
        vm.selectedMonitorDeviceID = 303
        vm.monitorEnabled = true
        vm.isVirtualMicInstalled = true
        vm.isVirtualMicActive = true
        vm.profiles = [
            VoiceModelProfile(
                serverKey: "narrator_lora",
                label: "Narrator (LoRA)",
                checkpointPath: "/Models/mvc_v6_narrator_lora_48k.safetensors",
                icon: .symbol("sparkles"),
                targetHz: 270.0,
                defaultPitchSemitones: 0.0,
                archBadge: "LoRA r16",
                fileSizeMB: 77.0,
                baseModelFilename: "mvc_v6_base_48k.safetensors",
            ),
            VoiceModelProfile(
                serverKey: "clear_voice",
                label: "Clear Voice",
                checkpointPath: "/Models/mvc_v6_clear_48k.safetensors",
                icon: .symbol("waveform"),
                targetHz: 235.0,
                defaultPitchSemitones: -1.5,
                archBadge: "v6 48k LoRA",
                fileSizeMB: 77.0,
            ),
            VoiceModelProfile(
                serverKey: "base_48k",
                label: "Base 48 kHz",
                checkpointPath: "/Models/mvc_v6_base_48k.safetensors",
                icon: .symbol("mic.fill"),
                targetHz: 210.0,
                defaultPitchSemitones: 0.0,
                archBadge: "v6 48k Base",
                fileSizeMB: 77.0,
            ),
        ]
        vm.activeVoiceKey = "narrator_lora"
        vm.audio.isRunning = true
        vm.audio.metrics.setDisplay(computeMs: 16.5, rtf: 0.83)
        vm.audio.waveform.seed { i, isOutput in
            let t = Float(i) / 199.0
            let env = sin(t * Float.pi) * (0.45 + 0.55 * abs(sin(t * 9.5 + 0.6)))
            return min(1, max(0, env * (isOutput ? 0.85 : 0.6)))
        }

        // LoRA sheet demo state
        vm.loraFolderURL = URL(fileURLWithPath: "/Users/studio/Dataset/speaker_clips_48k")
        vm.loraDiscoveredCount = 128
        vm.loraVoiceLabel = "MyVoice (48k LoRA)"
        vm.loraConfig.rank = 16
        vm.loraConfig.steps = 400
        vm.isTrainingLoRA = true
        vm.loraProgress = MVCLoRAProgress(
            phase: .training,
            step: 240,
            totalSteps: 400,
            loss: 0.4120,
            avgStepMs: 580.0,
            etaSeconds: 93.0,
            message: "Step 240/400 · loss=0.4120 · 580 ms/step",
        )

        func renderPNG(_ view: some View, size: CGSize, scheme: ColorScheme, to url: URL, afterAppear: (() -> Void)? = nil) throws {
            let framed = view
                .frame(width: size.width, height: size.height)
                .environment(\.colorScheme, scheme)
            let appearanceName: NSAppearance.Name = (scheme == .dark) ? .darkAqua : .aqua
            let hosting = NSHostingView(rootView: framed)
            hosting.appearance = NSAppearance(named: appearanceName)
            hosting.frame = NSRect(origin: .zero, size: size)

            let win = NSWindow(
                contentRect: NSRect(origin: .zero, size: size),
                styleMask: [.titled, .closable, .miniaturizable],
                backing: .buffered,
                defer: false,
            )
            win.appearance = NSAppearance(named: appearanceName)
            win.title = "MVC-MLX"
            win.contentView = hosting
            win.layoutIfNeeded()
            hosting.layoutSubtreeIfNeeded()
            RunLoop.current.run(until: Date().addingTimeInterval(0.08))
            afterAppear?()
            hosting.layoutSubtreeIfNeeded()
            RunLoop.current.run(until: Date().addingTimeInterval(0.06))

            let scale: CGFloat = 2.0
            let pxW = Int(size.width * scale)
            let pxH = Int(size.height * scale)
            guard let rep = NSBitmapImageRep(
                bitmapDataPlanes: nil,
                pixelsWide: pxW,
                pixelsHigh: pxH,
                bitsPerSample: 8,
                samplesPerPixel: 4,
                hasAlpha: true,
                isPlanar: false,
                colorSpaceName: .deviceRGB,
                bytesPerRow: 0,
                bitsPerPixel: 0,
            ) else {
                XCTFail("Failed to allocate NSBitmapImageRep")
                return
            }
            rep.size = size
            hosting.cacheDisplay(in: hosting.bounds, to: rep)
            guard let png = rep.representation(using: .png, properties: [:]) else {
                XCTFail("Failed to encode PNG")
                return
            }
            try png.write(to: url)
        }

        // File Convert page demo state
        vm.selectedFileURL = URL(fileURLWithPath: "/Users/studio/Audio/narration_take04.wav")
        vm.exportFormat = .flac
        vm.statusNote = "3.3 s · 48 kHz"
        vm.convertedResult = FileConversionResult(
            samples: [],
            wavData: Data(),
            computeMs: 176.0,
            rtf: 1.0 / 18.8,
            sampleRate: 48000,
        )

        let restoreLive = {
            vm.route = .live
            vm.isEngineLoaded = true
            vm.isLoadingEngine = false
            vm.activeVoiceKey = "narrator_lora"
        }
        let restoreConvert = {
            vm.route = .convert
            vm.isEngineLoaded = true
            vm.isLoadingEngine = false
            vm.activeVoiceKey = "narrator_lora"
        }

        vm.route = .live
        try renderPNG(RootShellView(vm: vm), size: CGSize(width: 820, height: 590), scheme: .light,
                      to: outDir.appendingPathComponent("screenshot-live-light.png"), afterAppear: restoreLive)
        try renderPNG(RootShellView(vm: vm), size: CGSize(width: 820, height: 590), scheme: .dark,
                      to: outDir.appendingPathComponent("screenshot-live-dark.png"), afterAppear: restoreLive)

        vm.route = .convert
        try renderPNG(RootShellView(vm: vm), size: CGSize(width: 820, height: 575), scheme: .light,
                      to: outDir.appendingPathComponent("screenshot-convert-light.png"), afterAppear: restoreConvert)
        try renderPNG(RootShellView(vm: vm), size: CGSize(width: 820, height: 575), scheme: .dark,
                      to: outDir.appendingPathComponent("screenshot-convert-dark.png"), afterAppear: restoreConvert)

        try renderPNG(LoRATrainSheet(vm: vm), size: CGSize(width: 560, height: 356), scheme: .light,
                      to: outDir.appendingPathComponent("screenshot-lora-light.png"))
        try renderPNG(LoRATrainSheet(vm: vm), size: CGSize(width: 560, height: 356), scheme: .dark,
                      to: outDir.appendingPathComponent("screenshot-lora-dark.png"))

        try renderPNG(AddEditModelSheet(vm: vm, existing: vm.profiles.first), size: CGSize(width: 480, height: 420), scheme: .light,
                      to: outDir.appendingPathComponent("screenshot-edit-light.png"))
        try renderPNG(AddEditModelSheet(vm: vm, existing: vm.profiles.first), size: CGSize(width: 480, height: 420), scheme: .dark,
                      to: outDir.appendingPathComponent("screenshot-edit-dark.png"))

        // Settings screenshots (Base Models + About)
        vm.weightsDirectory = "/Users/studio/Library/Application Support/MVCStudio/weights"
        vm.downloader.states = [
            "mvc_v6_base_jp_48k": .installed(sizeMB: 77.0),
            "content_student_v3": .installed(sizeMB: 36.0),
            "rmvpe_student": .downloading(progress: 0.68, writtenMB: 4.1, totalMB: 6.0),
        ]
        try renderPNG(SettingsView(vm: vm, embedded: true, initialSection: .audio), size: CGSize(width: 760, height: 470), scheme: .light,
                      to: outDir.appendingPathComponent("screenshot-settings-audio-light.png"))
        try renderPNG(SettingsView(vm: vm, embedded: true, initialSection: .audio), size: CGSize(width: 760, height: 470), scheme: .dark,
                      to: outDir.appendingPathComponent("screenshot-settings-audio-dark.png"))
        try renderPNG(SettingsView(vm: vm, embedded: true, initialSection: .models), size: CGSize(width: 760, height: 440), scheme: .light,
                      to: outDir.appendingPathComponent("screenshot-settings-models-light.png"))
        try renderPNG(SettingsView(vm: vm, embedded: true, initialSection: .models), size: CGSize(width: 760, height: 440), scheme: .dark,
                      to: outDir.appendingPathComponent("screenshot-settings-models-dark.png"))
        try renderPNG(SettingsView(vm: vm, embedded: true, initialSection: .about), size: CGSize(width: 760, height: 440), scheme: .light,
                      to: outDir.appendingPathComponent("screenshot-settings-about-light.png"))
        try renderPNG(SettingsView(vm: vm, embedded: true, initialSection: .about), size: CGSize(width: 760, height: 440), scheme: .dark,
                      to: outDir.appendingPathComponent("screenshot-settings-about-dark.png"))

        // Initial Setup screen screenshots (auto-download on first launch)
        vm.isEngineLoaded = false
        vm.isLoadingEngine = false
        vm.isRunningInitialSetup = true
        vm.didSkipInitialSetup = false
        vm.initialSetupError = nil
        vm.downloader.states = [
            "mvc_v6_base_jp_48k": .installed(sizeMB: 77.0),
            "content_student_v3": .downloading(progress: 0.62, writtenMB: 22.3, totalMB: 36.0),
            "rmvpe_student": .notInstalled,
        ]
        try renderPNG(InitialSetupView(vm: vm, downloader: vm.downloader), size: CGSize(width: 760, height: 480), scheme: .light,
                      to: outDir.appendingPathComponent("screenshot-setup-light.png"))
        try renderPNG(InitialSetupView(vm: vm, downloader: vm.downloader), size: CGSize(width: 760, height: 480), scheme: .dark,
                      to: outDir.appendingPathComponent("screenshot-setup-dark.png"))
    }
}
