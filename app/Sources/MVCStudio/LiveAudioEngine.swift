import AVFoundation
import AudioToolbox
import CoreAudio
import Foundation
import MVCInference

@MainActor
final class LiveAudioEngine: ObservableObject {
    @Published var isRunning = false
    /// Throttled/smoothed compute stats (published ~2–3×/s, not per chunk).
    let metrics = LiveMetricsSampler()
    /// Rolling level history for the live waveform; polled by `TimelineView`, never `@Published`.
    let waveform = LiveWaveformModel()
    @Published var monitorGain: Float = LiveDefaults.monitorGain {
        didSet { monitorPlayer.volume = monitorGain }
    }
    @Published var outputGain: Float = LiveDefaults.outputGain {
        didSet { outputPlayer.volume = outputGain }
    }
    @Published var lastError: String?
    var onChunkLatency: ((Double) -> Void)?

    private var inputEngine = AVAudioEngine()
    private var outputEngine = AVAudioEngine()
    private var outputPlayer = AVAudioPlayerNode()
    private var monitorEngine: AVAudioEngine?
    private var monitorPlayer = AVAudioPlayerNode()
    private var outputFormat: AVAudioFormat?
    private var pending16k: [Float] = []
    private(set) var inflight = false
    /// 16 kHz samples per engine step; follows the active latency preset (see `reconfigureChunk`).
    private(set) var chunkSamplesIn = MVCLatencyPreset.default.chunkSamplesIn
    /// Results dropped because the preset changed while their chunk was in flight (diagnostics / tests).
    private(set) var droppedStaleChunks = 0
    /// Bumped on start / stop / chunk reconfiguration. An inference result carries the generation it was
    /// dispatched under; a mismatch means its session no longer exists, so it must not play or touch state.
    private var sessionGeneration = 0
    var pendingSampleCount: Int { pending16k.count }
    private var outSampleRate = MVCConstants.outSR
    private var mvcEngine: MVCEngine?

    private var filePlayer: AVAudioPlayer?

    /// Builds a strictly non-isolated `AVAudioNodeTapBlock` so CoreAudio's
    /// `RealtimeMessenger.mServiceQueue` never triggers Swift 6's `@MainActor`
    /// queue assertion (`_swift_task_checkIsolatedSwift` / `EXC_BREAKPOINT`).
    internal nonisolated static func makeInputTapBlock(
        sampleRate hwSr: Double,
        channelCount hwCh: Int,
        onPCM16: @escaping @Sendable ([Float]) -> Void
    ) -> AVAudioNodeTapBlock {
        let chCount = max(1, hwCh)
        return { buffer, _ in
            guard let chData = buffer.floatChannelData else { return }
            let count = Int(buffer.frameLength)
            guard count > 0 else { return }
            var mono = [Float](repeating: 0, count: count)
            let scale = 1.0 / Float(chCount)
            for c in 0..<chCount {
                let ptr = chData[c]
                for i in 0..<count { mono[i] += ptr[i] * scale }
            }
            let pcm16 = Self.resampleLinear(mono, from: hwSr, to: Double(MVCConstants.inSR))
            onPCM16(pcm16)
        }
    }

    private static func bindDevice(_ deviceID: AudioDeviceID, to audioUnit: AudioUnit?) throws {
        guard deviceID != 0, let au = audioUnit else { return }
        var dev = deviceID
        let status = AudioUnitSetProperty(
            au,
            kAudioOutputUnitProperty_CurrentDevice,
            kAudioUnitScope_Global,
            0,
            &dev,
            UInt32(MemoryLayout<AudioDeviceID>.size)
        )
        guard status == noErr else {
            throw NSError(
                domain: NSOSStatusErrorDomain,
                code: Int(status),
                userInfo: [NSLocalizedDescriptionKey: "オーディオデバイスの設定に失敗しました (OSStatus \(status))"]
            )
        }
    }

    func start(
        engine: MVCEngine,
        inputDeviceID: AudioDeviceID = 0,
        outputDeviceID: AudioDeviceID = 0,
        monitorDeviceID: AudioDeviceID = 0,
        monitorEnabled: Bool = false
    ) {
        guard !isRunning else { return }
        sessionGeneration += 1
        let snap = engine.snapshot()
        guard snap.isLoaded else {
            lastError = "モデルが未ロードです。"
            return
        }
        self.mvcEngine = engine
        self.chunkSamplesIn = snap.chunkSamplesIn
        self.outSampleRate = snap.sampleRateOut
        self.pending16k.removeAll(keepingCapacity: true)
        self.lastError = nil
        metrics.reset()
        waveform.clear()

        do {
            engine.reset()

            // 1. Dedicated Input Engine bound to selected microphone
            inputEngine = AVAudioEngine()
            let inputNode = inputEngine.inputNode
            try Self.bindDevice(inputDeviceID, to: inputNode.audioUnit)
            let hwFormat = inputNode.outputFormat(forBus: 0)
            guard hwFormat.sampleRate > 0 else {
                lastError = "有効なマイク入力デバイスが見つかりません。"
                return
            }

            // 2. Dedicated 48 kHz Stereo Output Engine bound to selected output (e.g. MVC-MLX Audio)
            outputEngine = AVAudioEngine()
            outputPlayer = AVAudioPlayerNode()
            try Self.bindDevice(outputDeviceID, to: outputEngine.outputNode.audioUnit)
            guard let outFmt = AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: Double(outSampleRate),
                channels: 2,
                interleaved: false
            ) else {
                lastError = "出力フォーマットの初期化に失敗しました。"
                return
            }
            self.outputFormat = outFmt
            outputEngine.attach(outputPlayer)
            outputEngine.connect(outputPlayer, to: outputEngine.mainMixerNode, format: outFmt)
            outputPlayer.volume = outputGain

            // 3. Optional independent headphone Monitor Engine (avoids feedback into OBS/virtual mic)
            monitorEngine = nil
            if monitorEnabled && monitorDeviceID != 0 && monitorDeviceID != outputDeviceID {
                let mEng = AVAudioEngine()
                let mPlayer = AVAudioPlayerNode()
                try Self.bindDevice(monitorDeviceID, to: mEng.outputNode.audioUnit)
                mEng.attach(mPlayer)
                mEng.connect(mPlayer, to: mEng.mainMixerNode, format: outFmt)
                mPlayer.volume = monitorGain
                mEng.prepare()
                try mEng.start()
                mPlayer.play()
                self.monitorEngine = mEng
                self.monitorPlayer = mPlayer
            }

            inputNode.removeTap(onBus: 0)
            let tapBlock = Self.makeInputTapBlock(
                sampleRate: hwFormat.sampleRate,
                channelCount: Int(hwFormat.channelCount)
            ) { [weak self] pcm16 in
                Task { @MainActor [weak self] in
                    self?.enqueueInput(pcm16)
                }
            }
            inputNode.installTap(onBus: 0, bufferSize: 1024, format: hwFormat, block: tapBlock)

            outputEngine.prepare()
            try outputEngine.start()
            outputPlayer.play()

            inputEngine.prepare()
            try inputEngine.start()
            isRunning = true
        } catch {
            lastError = error.localizedDescription
            stop()
        }
    }

    func stop() {
        inputEngine.inputNode.removeTap(onBus: 0)
        inputEngine.stop()
        outputPlayer.stop()
        outputEngine.stop()
        monitorPlayer.stop()
        monitorEngine?.stop()
        monitorEngine = nil
        sessionGeneration += 1
        pending16k.removeAll()
        inflight = false
        isRunning = false
        metrics.flush()
    }

    /// Applies a new chunk size (latency preset switch) while running: drops buffered input cut for the
    /// old size and restarts the per-chunk statistics. An in-flight old-sized chunk is rejected by
    /// `MVCEngine.step(expectedChunkSamples:)` and dropped in `pumpNextChunk`.
    func reconfigureChunk(_ samples: Int) {
        chunkSamplesIn = samples
        // Obsolete the in-flight chunk (its completion will be ignored) and free the pump for the new size.
        sessionGeneration += 1
        inflight = false
        pending16k.removeAll(keepingCapacity: true)
        metrics.reset()
        waveform.clear()
    }

    /// Test seam: binds an engine without touching CoreAudio so the pump path can be driven directly.
    func bindEngineWithoutAudioIO(_ engine: MVCEngine) {
        mvcEngine = engine
        chunkSamplesIn = engine.snapshot().chunkSamplesIn
    }

    /// `MVCEngine.step` returns `([], 0)` only for a chunk whose size no longer matches the preset.
    nonisolated static func isStaleChunkResult(_ samples: [Float], computeMs: Double) -> Bool {
        samples.isEmpty && computeMs == 0
    }

    func enqueueInput(_ pcm16: [Float]) {
        guard isRunning else { return }
        pending16k.append(contentsOf: pcm16)
        if pending16k.count > MVCConstants.inSR {
            pending16k.removeFirst(pending16k.count - chunkSamplesIn * 2)
        }
        pumpNextChunk()
    }

    private func pumpNextChunk() {
        guard isRunning, !inflight, pending16k.count >= chunkSamplesIn, let mvcEngine else { return }
        inflight = true
        let expected = chunkSamplesIn
        let chunk = Array(pending16k.prefix(expected))
        pending16k.removeFirst(expected)
        waveform.pushInput(chunk)
        let chunkMs = Double(expected) * 1000.0 / Double(MVCConstants.inSR)
        let generation = sessionGeneration

        Task.detached(priority: .userInitiated) { [weak self] in
            let (outSamples, computeMs) = mvcEngine.step(chunk, padInitial: true, expectedChunkSamples: expected)
            await MainActor.run { [weak self] in
                guard let self else { return }
                // The session this chunk belonged to ended (stop/start or preset reconfiguration): its audio
                // and timing are obsolete and `inflight` now belongs to the new session — touch nothing.
                guard generation == self.sessionGeneration else {
                    self.droppedStaleChunks += 1
                    return
                }
                if Self.isStaleChunkResult(outSamples, computeMs: computeMs) {
                    self.droppedStaleChunks += 1
                } else {
                    if self.isRunning {
                        self.metrics.record(computeMs: computeMs, chunkMs: chunkMs)
                        self.waveform.pushOutput(outSamples)
                        self.onChunkLatency?(computeMs)
                    }
                    self.schedulePlayback(outSamples)
                }
                self.inflight = false
                self.pumpNextChunk()
            }
        }
    }

    private func schedulePlayback(_ samples: [Float]) {
        guard isRunning, let fmt = outputFormat, !samples.isEmpty else { return }
        guard let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(samples.count)) else { return }
        buf.frameLength = AVAudioFrameCount(samples.count)
        let chCount = Int(fmt.channelCount)
        if let chData = buf.floatChannelData {
            samples.withUnsafeBufferPointer { src in
                guard let base = src.baseAddress else { return }
                for c in 0..<chCount {
                    chData[c].update(from: base, count: samples.count)
                }
            }
        }
        outputPlayer.scheduleBuffer(buf, completionHandler: nil)
        if monitorEngine != nil {
            monitorPlayer.scheduleBuffer(buf, completionHandler: nil)
        }
    }

    func playAudioFile(url: URL) {
        stopFilePlayback()
        do {
            filePlayer = try AVAudioPlayer(contentsOf: url)
            filePlayer?.play()
        } catch {
            lastError = error.localizedDescription
        }
    }

    func playWavData(_ data: Data) {
        stopFilePlayback()
        do {
            filePlayer = try AVAudioPlayer(data: data)
            filePlayer?.play()
        } catch {
            lastError = error.localizedDescription
        }
    }

    func stopFilePlayback() {
        filePlayer?.stop()
        filePlayer = nil
    }

    nonisolated static func resampleLinear(_ input: [Float], from srcSr: Double, to dstSr: Double) -> [Float] {
        guard !input.isEmpty else { return [] }
        if abs(srcSr - dstSr) < 1.0 { return input }
        let nOut = max(1, Int((Double(input.count) * dstSr / srcSr).rounded()))
        var out = [Float](repeating: 0, count: nOut)
        let ratio = Double(input.count - 1) / Double(max(1, nOut - 1))
        for i in 0..<nOut {
            let pos = Double(i) * ratio
            let lo = Int(pos)
            let hi = min(input.count - 1, lo + 1)
            let frac = Float(pos - Double(lo))
            out[i] = input[lo] * (1.0 - frac) + input[hi] * frac
        }
        return out
    }

    nonisolated static func loadAs16kMonoPCM(url: URL) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        let format = file.processingFormat
        let chCount = max(1, Int(format.channelCount))
        let chunkCap: AVAudioFrameCount = 65_536
        guard let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: chunkCap) else {
            throw NSError(domain: "MVCStudio", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to allocate audio buffer"])
        }
        var mono: [Float] = []
        if file.length > 0 { mono.reserveCapacity(Int(file.length)) }
        let scale = 1.0 / Float(chCount)
        while true {
            buf.frameLength = 0
            try file.read(into: buf, frameCount: chunkCap)
            let n = Int(buf.frameLength)
            if n == 0 { break }
            if let chData = buf.floatChannelData {
                let base = mono.count
                mono.append(contentsOf: repeatElement(Float(0), count: n))
                for c in 0..<chCount {
                    let ptr = chData[c]
                    for i in 0..<n { mono[base + i] += ptr[i] * scale }
                }
            }
            if n < Int(chunkCap) && file.framePosition >= file.length { break }
        }
        guard !mono.isEmpty else {
            throw NSError(domain: "MVCStudio", code: 3, userInfo: [NSLocalizedDescriptionKey: "音声データが空です: \(url.lastPathComponent)"])
        }
        return resampleLinear(mono, from: format.sampleRate, to: Double(MVCConstants.inSR))
    }

    nonisolated static func encodeWavPcm16(_ samples: [Float], sampleRate: Int) -> Data {
        let byteCount = samples.count * 2
        var data = Data(capacity: 44 + byteCount)
        func appendLE<T: FixedWidthInteger>(_ val: T) {
            var v = val.littleEndian
            withUnsafeBytes(of: &v) { data.append(contentsOf: $0) }
        }
        data.append(contentsOf: "RIFF".utf8)
        appendLE(UInt32(36 + byteCount))
        data.append(contentsOf: "WAVE".utf8)
        data.append(contentsOf: "fmt ".utf8)
        appendLE(UInt32(16))
        appendLE(UInt16(1))
        appendLE(UInt16(1))
        appendLE(UInt32(sampleRate))
        appendLE(UInt32(sampleRate * 2))
        appendLE(UInt16(2))
        appendLE(UInt16(16))
        data.append(contentsOf: "data".utf8)
        appendLE(UInt32(byteCount))
        for s in samples {
            let clamped = max(-1.0, min(1.0, s))
            let i16 = Int16((clamped * 32767.0).rounded())
            appendLE(i16)
        }
        return data
    }

    nonisolated static let supportedAudioExtensions: Set<String> = ["wav", "m4a", "mp3", "flac", "aiff", "aif", "caf"]

    nonisolated static func discoverAudioFiles(in folder: URL) -> [URL] {
        guard let enumerator = FileManager.default.enumerator(
            at: folder,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else {
            return []
        }
        var found: [URL] = []
        for case let fileURL as URL in enumerator {
            let ext = fileURL.pathExtension.lowercased()
            if supportedAudioExtensions.contains(ext) {
                found.append(fileURL)
            }
        }
        return found.sorted { $0.path.localizedStandardCompare($1.path) == .orderedAscending }
    }

    nonisolated static func writeAudioFile(
        _ samples: [Float],
        sampleRate: Int,
        format: AudioExportFormat,
        to url: URL
    ) throws {
        if FileManager.default.fileExists(atPath: url.path) {
            try FileManager.default.removeItem(at: url)
        }
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)

        if format == .wav16 {
            let wav = encodeWavPcm16(samples, sampleRate: sampleRate)
            try wav.write(to: url)
            return
        }

        guard let pcmFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: Double(sampleRate),
            channels: 1,
            interleaved: false
        ), let buffer = AVAudioPCMBuffer(pcmFormat: pcmFormat, frameCapacity: AVAudioFrameCount(max(1, samples.count))) else {
            throw NSError(domain: "MVCStudio", code: 2, userInfo: [NSLocalizedDescriptionKey: "Failed to create audio buffer"])
        }
        buffer.frameLength = AVAudioFrameCount(samples.count)
        if let ch = buffer.floatChannelData?[0] {
            for i in 0..<samples.count {
                ch[i] = max(-1.0, min(1.0, samples[i]))
            }
        }

        let settings: [String: Any]
        switch format {
        case .wav16:
            settings = [
                AVFormatIDKey: kAudioFormatLinearPCM,
                AVSampleRateKey: Double(sampleRate),
                AVNumberOfChannelsKey: 1,
                AVLinearPCMBitDepthKey: 16,
                AVLinearPCMIsFloatKey: false,
                AVLinearPCMIsBigEndianKey: false,
                AVLinearPCMIsNonInterleaved: false,
            ]
        case .wav24:
            settings = [
                AVFormatIDKey: kAudioFormatLinearPCM,
                AVSampleRateKey: Double(sampleRate),
                AVNumberOfChannelsKey: 1,
                AVLinearPCMBitDepthKey: 24,
                AVLinearPCMIsFloatKey: false,
                AVLinearPCMIsBigEndianKey: false,
                AVLinearPCMIsNonInterleaved: false,
            ]
        case .flac:
            settings = [
                AVFormatIDKey: kAudioFormatFLAC,
                AVSampleRateKey: Double(sampleRate),
                AVNumberOfChannelsKey: 1,
                AVLinearPCMBitDepthKey: 24,
            ]
        case .m4a:
            settings = [
                AVFormatIDKey: kAudioFormatMPEG4AAC,
                AVSampleRateKey: Double(sampleRate),
                AVNumberOfChannelsKey: 1,
                AVEncoderBitRateKey: 256_000,
            ]
        }

        let outFile = try AVAudioFile(
            forWriting: url,
            settings: settings,
            commonFormat: .pcmFormatFloat32,
            interleaved: false
        )
        try outFile.write(from: buffer)
    }
}
