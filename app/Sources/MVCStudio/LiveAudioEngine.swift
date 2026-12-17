import AVFoundation
import Foundation
import MVCInference

@MainActor
final class LiveAudioEngine: ObservableObject {
    @Published var isRunning = false
    @Published var liveComputeMs: Double = 0
    @Published var liveRTF: Double = 0
    @Published var inputWave: [Float] = Array(repeating: 0, count: 128)
    @Published var outputWave: [Float] = Array(repeating: 0, count: 128)
    @Published var monitorGain: Float = 1.0 {
        didSet { playerNode.volume = monitorGain }
    }
    @Published var lastError: String?
    var onChunkLatency: ((Double) -> Void)?

    private let audioEngine = AVAudioEngine()
    private let playerNode = AVAudioPlayerNode()
    private var outputFormat: AVAudioFormat?
    private var pending16k: [Float] = []
    private var inflight = false
    private var chunkSamplesIn = MVCConstants.inHop * 2
    private var outSampleRate = MVCConstants.outSR
    private var mvcEngine: MVCEngine?

    private var filePlayer: AVAudioPlayer?

    func start(engine: MVCEngine) {
        guard !isRunning else { return }
        let snap = engine.snapshot()
        guard snap.isLoaded else {
            lastError = "モデルが未ロードです。ベースモデルを取得または追加してください。"
            return
        }
        self.mvcEngine = engine
        self.chunkSamplesIn = snap.chunkSamplesIn
        self.outSampleRate = snap.sampleRateOut
        self.pending16k.removeAll(keepingCapacity: true)
        self.lastError = nil

        do {
            engine.reset()
            let inputNode = audioEngine.inputNode
            let hwFormat = inputNode.outputFormat(forBus: 0)
            guard hwFormat.sampleRate > 0 else {
                lastError = "有効なマイク入力デバイスが見つかりません。"
                return
            }

            let outFmt = AVAudioFormat(standardFormatWithSampleRate: Double(outSampleRate), channels: 1)!
            self.outputFormat = outFmt
            if !audioEngine.attachedNodes.contains(playerNode) {
                audioEngine.attach(playerNode)
            }
            audioEngine.connect(playerNode, to: audioEngine.mainMixerNode, format: outFmt)
            playerNode.volume = monitorGain

            inputNode.removeTap(onBus: 0)
            let hwSr = hwFormat.sampleRate
            inputNode.installTap(onBus: 0, bufferSize: 1024, format: hwFormat) { [weak self] buffer, _ in
                guard let ch = buffer.floatChannelData?[0] else { return }
                let count = Int(buffer.frameLength)
                guard count > 0 else { return }
                let mono = Array(UnsafeBufferPointer(start: ch, count: count))
                let pcm16 = Self.resampleLinear(mono, from: hwSr, to: Double(MVCConstants.inSR))
                Task { @MainActor [weak self] in
                    self?.enqueueInput(pcm16)
                }
            }

            audioEngine.prepare()
            try audioEngine.start()
            playerNode.play()
            isRunning = true
        } catch {
            lastError = error.localizedDescription
            stop()
        }
    }

    func stop() {
        audioEngine.inputNode.removeTap(onBus: 0)
        playerNode.stop()
        audioEngine.stop()
        pending16k.removeAll()
        inflight = false
        isRunning = false
    }

    private func enqueueInput(_ pcm16: [Float]) {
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
        let chunk = Array(pending16k.prefix(chunkSamplesIn))
        pending16k.removeFirst(chunkSamplesIn)
        inputWave = Self.downsampleForScope(chunk, target: 128)
        let chunkMs = Double(chunkSamplesIn) * 1000.0 / Double(MVCConstants.inSR)

        Task.detached(priority: .userInitiated) { [weak self] in
            let (outSamples, computeMs) = mvcEngine.step(chunk, padInitial: true)
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.liveComputeMs = computeMs
                self.liveRTF = chunkMs > 0 ? computeMs / chunkMs : 0
                self.onChunkLatency?(computeMs)
                self.outputWave = Self.downsampleForScope(outSamples, target: 128)
                self.schedulePlayback(outSamples)
                self.inflight = false
                self.pumpNextChunk()
            }
        }
    }

    private func schedulePlayback(_ samples: [Float]) {
        guard isRunning, let fmt = outputFormat, !samples.isEmpty else { return }
        guard let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(samples.count)) else { return }
        buf.frameLength = AVAudioFrameCount(samples.count)
        if let dst = buf.floatChannelData?[0] {
            samples.withUnsafeBufferPointer { src in
                dst.update(from: src.baseAddress!, count: samples.count)
            }
        }
        playerNode.scheduleBuffer(buf, completionHandler: nil)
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

    nonisolated static func downsampleForScope(_ samples: [Float], target: Int) -> [Float] {
        guard !samples.isEmpty, target > 0 else { return Array(repeating: 0, count: max(0, target)) }
        var out = [Float](repeating: 0, count: target)
        let step = Double(samples.count) / Double(target)
        for i in 0..<target {
            let idx = min(samples.count - 1, Int(Double(i) * step))
            out[i] = samples[idx]
        }
        return out
    }

    nonisolated static func loadAs16kMonoPCM(url: URL) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        let format = file.processingFormat
        let frameCount = AVAudioFrameCount(file.length)
        guard let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount) else {
            throw NSError(domain: "MVCStudio", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to allocate audio buffer"])
        }
        try file.read(into: buf)
        let n = Int(buf.frameLength)
        let chCount = Int(format.channelCount)
        var mono = [Float](repeating: 0, count: n)
        if let chData = buf.floatChannelData {
            for c in 0..<chCount {
                let ptr = chData[c]
                for i in 0..<n { mono[i] += ptr[i] / Float(chCount) }
            }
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
}
