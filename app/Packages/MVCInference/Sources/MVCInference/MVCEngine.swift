import Foundation
import MLX

public enum MVCConvertMode: String, CaseIterable, Identifiable, Sendable {
    case offline
    case stream
    public var id: String { rawValue }
    public var label: String {
        switch self {
        case .offline: return "Offline 48k"
        case .stream: return "Online Stream"
        }
    }
}

public struct MVCEngineConfig: Sendable, Equatable {
    public var latencyModeMs: Int = 120
    public var pitchSemitones: Double = 0.0
    public var targetHz: Double = 285.0
    public var noiseGateDb: Double = -60.0
    public var gateHangoverMs: Int = 240
    public var bypass: Bool = false

    public init() {}

    public var frontendLookaheadMs: Int {
        latencyModeMs <= 80 ? 20 : 40
    }

    public var genLookaheadFrames: Int {
        latencyModeMs >= 120 ? 6 : 4
    }
}

public struct MVCEngineSnapshot: Sendable, Equatable {
    public let isLoaded: Bool
    public let sampleRateIn: Int
    public let sampleRateOut: Int
    public let chunkSamplesIn: Int
    public let activeVoice: String?
    public let voices: [String]
    public let config: MVCEngineConfig
    public let lastComputeMs: Double
    public let totalChunks: Int
}

/// Complete Pure Swift (zero Python) Apple Silicon MLX 48 kHz real-time & offline voice conversion engine.
public final class MVCEngine: @unchecked Sendable {
    private let queue = DispatchQueue(label: "io.github.tkgstrator.mvc-mlx.gpu", qos: .userInteractive)

    private var mel: CausalLogMelMLX?
    private var content: ContentStudentMLX?
    private var rmvpe: RMVPEStudentMLX?
    private var v6: MVCV6Vits48MLX?
    private var pitchTracker = OnlinePitchTracker()

    private var pcmState: MLXArray?
    private var contentState: ContentStudentMLX.State?
    private var rmvpeState: RMVPEStudentMLX.State?

    private var pitchFifo: [(Float, Float, Float)] = []
    private var contentFifo: [[Float]] = []
    private var genPh: [[Float]] = []
    private var genHz: [Float] = []
    private var genUV: [Float] = []

    private var gateHangover = 0
    private var gatePrevOpen = true

    private var config = MVCEngineConfig()
    private var lastComputeMs: Double = 0
    private var totalChunks: Int = 0

    public init() {}

    private var baseVoiceURL: URL?

    public func loadModels(
        contentURL: URL,
        rmvpeURL: URL,
        voiceURLs: [String: URL],
        defaultVoice: String? = nil,
        baseVoiceURL: URL? = nil,
        warmup: Bool = true
    ) throws {
        try queue.sync {
            guard let firstEntry = voiceURLs.sorted(by: { $0.key < $1.key }).first else {
                throw NSError(domain: "MVCInference", code: 20, userInfo: [NSLocalizedDescriptionKey: "At least one MVC v6 voice .safetensors is required"])
            }
            let primaryKey = (defaultVoice != nil && voiceURLs[defaultVoice!] != nil) ? defaultVoice! : firstEntry.key
            let primaryURL = voiceURLs[primaryKey]!
            let resolvedBase = baseVoiceURL ?? primaryURL
            self.baseVoiceURL = resolvedBase

            let melMod = CausalLogMelMLX()
            let contentMod = try ContentStudentMLX(safetensorsURL: contentURL)
            let rmvpeMod = try RMVPEStudentMLX(safetensorsURL: rmvpeURL)
            let v6Mod = try MVCV6Vits48MLX(safetensorsURL: primaryURL, voiceName: primaryKey)
            for (name, url) in voiceURLs where name != primaryKey {
                try v6Mod.preloadVoice(name: name, url: url, baseURL: resolvedBase)
            }

            self.mel = melMod
            self.content = contentMod
            self.rmvpe = rmvpeMod
            self.v6 = v6Mod
            self.resetLocked()

            if warmup {
                let dummy = [Float](repeating: 0, count: MVCConstants.inHop * 2)
                for _ in 0..<40 {
                    _ = self.stepLocked(dummy, padInitial: true)
                }
                self.resetLocked()
                self.totalChunks = 0
            }
        }
    }

    public func preloadVoice(name: String, url: URL, activate: Bool = true, baseURL: URL? = nil) throws {
        try queue.sync {
            guard let v6 else {
                throw NSError(domain: "MVCInference", code: 21, userInfo: [NSLocalizedDescriptionKey: "Engine not loaded"])
            }
            try v6.preloadVoice(name: name, url: url, baseURL: baseURL ?? self.baseVoiceURL)
            if activate {
                try v6.switchVoice(name: name)
            }
        }
    }

    public func switchVoice(name: String) throws {
        try queue.sync {
            guard let v6 else {
                throw NSError(domain: "MVCInference", code: 21, userInfo: [NSLocalizedDescriptionKey: "Engine not loaded"])
            }
            try v6.switchVoice(name: name)
        }
    }

    public func updateConfig(_ mutate: (inout MVCEngineConfig) -> Void) -> MVCEngineSnapshot {
        queue.sync {
            let oldLatency = config.latencyModeMs
            mutate(&config)
            pitchTracker.targetHz = config.targetHz
            pitchTracker.pitchOffsetSemitones = config.pitchSemitones
            if config.latencyModeMs != oldLatency {
                resetLocked()
            }
            return snapshotLocked()
        }
    }

    public func reset() {
        queue.sync { resetLocked() }
    }

    public func snapshot() -> MVCEngineSnapshot {
        queue.sync { snapshotLocked() }
    }

    public func step(_ pcm16k: [Float], padInitial: Bool = true) -> ([Float], Double) {
        queue.sync { stepLocked(pcm16k, padInitial: padInitial) }
    }

    public func convertUtterance(_ pcm16k: [Float], mode: MVCConvertMode = .offline) -> ([Float], Double) {
        queue.sync {
            if mode == .offline {
                return convertOfflineLocked(pcm16k)
            }
            return convertStreamLocked(pcm16k)
        }
    }

    // MARK: - Private Serial-Queue Implementation

    private func snapshotLocked() -> MVCEngineSnapshot {
        MVCEngineSnapshot(
            isLoaded: v6 != nil && content != nil && rmvpe != nil,
            sampleRateIn: MVCConstants.inSR,
            sampleRateOut: MVCConstants.outSR,
            chunkSamplesIn: MVCConstants.inHop * 2,
            activeVoice: v6?.activeVoice,
            voices: v6?.voices ?? [],
            config: config,
            lastComputeMs: lastComputeMs,
            totalChunks: totalChunks
        )
    }

    private func resetLocked() {
        pcmState = mel?.initState(batch: 1)
        contentState = content?.initState(batch: 1)
        rmvpeState = rmvpe?.initState(batch: 1)
        pitchTracker.reset()
        v6?.reset()
        pitchFifo.removeAll(keepingCapacity: true)
        contentFifo.removeAll(keepingCapacity: true)
        genPh.removeAll(keepingCapacity: true)
        genHz.removeAll(keepingCapacity: true)
        genUV.removeAll(keepingCapacity: true)
        gateHangover = 0
        gatePrevOpen = true
    }

    private func upsampleBypass(_ x16: [Float]) -> [Float] {
        guard !x16.isEmpty else { return [] }
        let nOut = (x16.count * MVCConstants.outSR) / MVCConstants.inSR
        var out = [Float](repeating: 0, count: nOut)
        let ratio = Double(x16.count - 1) / Double(max(1, nOut - 1))
        for i in 0..<nOut {
            let pos = Double(i) * ratio
            let lo = Int(pos)
            let hi = min(x16.count - 1, lo + 1)
            let frac = Float(pos - Double(lo))
            out[i] = x16[lo] * (1 - frac) + x16[hi] * frac
        }
        return out
    }

    private func drainAlignedLocked(forceFlush: Bool) -> [Float] {
        guard let v6 else { return [] }
        let lg = config.genLookaheadFrames
        let m = min(pitchFifo.count, contentFifo.count)
        if m > 0 {
            var hzArr = [Float](repeating: 0, count: m)
            var uvArr = [Float](repeating: 0, count: m)
            var cfArr = [Float](repeating: 0, count: m)
            var phList: [[Float]] = []
            phList.reserveCapacity(m)
            for i in 0..<m {
                let (h, u, c) = pitchFifo.removeFirst()
                hzArr[i] = h
                uvArr[i] = u > 0.5 ? 1.0 : 0.0
                cfArr[i] = c
                phList.append(contentFifo.removeFirst())
            }
            let shifted = pitchTracker.step(hz: hzArr, uv: uvArr, conf: cfArr)
            for i in 0..<m {
                genPh.append(phList[i])
                genHz.append(shifted[i])
                genUV.append(uvArr[i])
            }
        }

        let avail = genPh.count
        if !forceFlush {
            guard avail > lg else { return [] }
            let fresh = avail - lg
            let winCount = fresh + lg
            var phFlat: [Float] = []
            phFlat.reserveCapacity(winCount * MVCConstants.contentDim)
            for i in 0..<winCount { phFlat.append(contentsOf: genPh[i]) }
            let hzWin = Array(genHz[0..<winCount])
            let uvWin = Array(genUV[0..<winCount])
            genPh.removeFirst(fresh)
            genHz.removeFirst(fresh)
            genUV.removeFirst(fresh)

            let y = v6.step(phChunk: phFlat, f0Chunk: hzWin, uvChunk: uvWin, lookaheadFrames: lg)
            eval(y)
            return y.asType(.float32).asArray(Float.self)
        }

        guard avail > 0 else { return [] }
        var phFlat: [Float] = []
        phFlat.reserveCapacity((avail + lg) * MVCConstants.contentDim)
        for p in genPh { phFlat.append(contentsOf: p) }
        for _ in 0..<lg { phFlat.append(contentsOf: genPh.last!) }
        let hzWin = genHz + Array(repeating: genHz.last!, count: lg)
        let uvWin = genUV + Array(repeating: genUV.last!, count: lg)
        genPh.removeAll(); genHz.removeAll(); genUV.removeAll()
        let y = v6.step(phChunk: phFlat, f0Chunk: hzWin, uvChunk: uvWin, lookaheadFrames: lg)
        eval(y)
        return y.asType(.float32).asArray(Float.self)
    }

    private func stepLocked(_ pcm16k: [Float], padInitial: Bool) -> ([Float], Double) {
        let expectedOut = (pcm16k.count * MVCConstants.outSR) / MVCConstants.inSR
        let t0 = CFAbsoluteTimeGetCurrent()
        guard let mel, let content, let rmvpe, !config.bypass,
              let curPcm = pcmState, var cSt = contentState, var rSt = rmvpeState else {
            let out = upsampleBypass(pcm16k)
            let dt = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            lastComputeMs = dt
            totalChunks += 1
            return (out, dt)
        }

        // Clickless RMS noise gate with hangover
        var sumSq: Float = 1e-12
        for s in pcm16k { sumSq += s * s }
        let rms = sqrt(sumSq / Float(max(1, pcm16k.count)))
        let db = 20.0 * log10(Double(max(rms, 1e-7)))
        let chunkMs = max(10, Int((Double(pcm16k.count) * 1000.0 / Double(MVCConstants.inSR)).rounded()))
        let hangoverChunks = max(1, Int(ceil(Double(config.gateHangoverMs) / Double(chunkMs))))
        if db >= config.noiseGateDb {
            gateHangover = hangoverChunks
        } else if gateHangover > 0 {
            gateHangover -= 1
        }
        let gateOpen = gateHangover > 0

        let (melChunk, nextPcm) = mel.step(MLXArray(pcm16k, [1, pcm16k.count]), pcmState: curPcm)
        pcmState = nextPcm

        if melChunk.dim(1) > 0 {
            let (hzMx, uvMx, cfMx) = rmvpe.stepFromMel(melChunk, state: &rSt, lookaheadMs: 20)
            let phMx = content.stepFromMel(melChunk, state: &cSt, lookaheadMs: config.frontendLookaheadMs)
            rmvpeState = rSt
            contentState = cSt
            var toEval: [MLXArray] = [nextPcm, hzMx, uvMx, cfMx, phMx]
            toEval.append(contentsOf: rSt.conv)
            if let st = cSt.stem { toEval.append(contentsOf: st) }
            toEval.append(contentsOf: cSt.conv)
            toEval.append(contentsOf: cSt.k)
            toEval.append(contentsOf: cSt.v)
            eval(toEval)

            let nPitch = hzMx.dim(1)
            if nPitch > 0 {
                let hArr = hzMx.asType(.float32).asArray(Float.self)
                let uArr = uvMx.asType(.float32).asArray(Float.self)
                let cArr = cfMx.asType(.float32).asArray(Float.self)
                for i in 0..<nPitch { pitchFifo.append((hArr[i], uArr[i], cArr[i])) }
            }
            let nPh = phMx.dim(1)
            if nPh > 0 {
                let pFlat = phMx.asType(.float32).asArray(Float.self)
                let d = MVCConstants.contentDim
                for i in 0..<nPh {
                    contentFifo.append(Array(pFlat[(i * d)..<((i + 1) * d)]))
                }
            }
        }

        var y = drainAlignedLocked(forceFlush: false)
        if !y.isEmpty {
            if !gateOpen {
                if gatePrevOpen {
                    let ramp = min(24, y.count)
                    for i in 0..<ramp { y[i] *= Float(ramp - 1 - i) / Float(max(1, ramp - 1)) }
                    for i in ramp..<y.count { y[i] = 0 }
                } else {
                    for i in 0..<y.count { y[i] = 0 }
                }
            } else if !gatePrevOpen {
                let ramp = min(24, y.count)
                for i in 0..<ramp { y[i] *= Float(i) / Float(max(1, ramp - 1)) }
            }
            gatePrevOpen = gateOpen
        }
        if padInitial && y.count < expectedOut {
            y = [Float](repeating: 0, count: expectedOut - y.count) + y
        }
        let dt = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        lastComputeMs = dt
        totalChunks += 1
        return (y, dt)
    }

    private func flushLocked() -> [Float] {
        guard let content, let rmvpe, var cSt = contentState, var rSt = rmvpeState else { return [] }
        let (hzMx, uvMx, cfMx) = rmvpe.flush(state: &rSt, lookaheadMs: 20)
        let phMx = content.flush(state: &cSt)
        rmvpeState = rSt
        contentState = cSt
        eval(hzMx, uvMx, cfMx, phMx)

        let nPitch = hzMx.dim(1)
        if nPitch > 0 {
            let hArr = hzMx.asType(.float32).asArray(Float.self)
            let uArr = uvMx.asType(.float32).asArray(Float.self)
            let cArr = cfMx.asType(.float32).asArray(Float.self)
            for i in 0..<nPitch { pitchFifo.append((hArr[i], uArr[i], cArr[i])) }
        }
        let nPh = phMx.dim(1)
        if nPh > 0 {
            let pFlat = phMx.asType(.float32).asArray(Float.self)
            let d = MVCConstants.contentDim
            for i in 0..<nPh {
                contentFifo.append(Array(pFlat[(i * d)..<((i + 1) * d)]))
            }
        }
        return drainAlignedLocked(forceFlush: true)
    }

    private func convertOfflineLocked(_ pcm16k: [Float]) -> ([Float], Double) {
        guard !pcm16k.isEmpty else { return ([], 0) }
        if config.bypass {
            return (upsampleBypass(pcm16k), 0)
        }
        guard let mel, let content, let rmvpe, let v6 else {
            return ([], 0)
        }
        let targetLen = (pcm16k.count * MVCConstants.outSR) / MVCConstants.inSR
        resetLocked()
        let t0 = CFAbsoluteTimeGetCurrent()
        let melAll = mel.forward(MLXArray(pcm16k, [1, pcm16k.count]))
        let (hzMx, uvMx, cfMx) = rmvpe.forwardFromMel(melAll, lookaheadMs: 20)
        let phMx = content.forwardFromMel(melAll, lookaheadMs: config.frontendLookaheadMs)
        eval(hzMx, uvMx, cfMx, phMx)

        let hzArr = hzMx.asType(.float32).asArray(Float.self)
        let uvArr = uvMx.asType(.float32).asArray(Float.self).map { $0 > 0.5 ? Float(1.0) : Float(0.0) }
        let cfArr = cfMx.asType(.float32).asArray(Float.self)
        let phFlat = phMx.asType(.float32).asArray(Float.self)
        let n = min(hzArr.count, phFlat.count / MVCConstants.contentDim)
        guard n > 0 else { return ([Float](repeating: 0, count: targetLen), 0) }

        let shifted = pitchTracker.step(hz: Array(hzArr[0..<n]), uv: Array(uvArr[0..<n]), conf: Array(cfArr[0..<n]))
        let yMx = v6.forward(
            ph: Array(phFlat[0..<(n * MVCConstants.contentDim)]),
            f0: shifted,
            uv: Array(uvArr[0..<n])
        )
        eval(yMx)
        var out = yMx.asType(.float32).asArray(Float.self)
        let dt = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        resetLocked()
        if out.count < targetLen {
            out.append(contentsOf: [Float](repeating: 0, count: targetLen - out.count))
        }
        return (Array(out[0..<targetLen]), dt)
    }

    private func convertStreamLocked(_ pcm16k: [Float]) -> ([Float], Double) {
        let targetLen = (pcm16k.count * MVCConstants.outSR) / MVCConstants.inSR
        resetLocked()
        let stepN = MVCConstants.inHop * 2
        let t0 = CFAbsoluteTimeGetCurrent()
        var out: [Float] = []
        out.reserveCapacity(targetLen)
        var pos = 0
        while pos < pcm16k.count {
            var chunk = Array(pcm16k[pos..<min(pcm16k.count, pos + stepN)])
            if chunk.count < stepN {
                chunk.append(contentsOf: [Float](repeating: 0, count: stepN - chunk.count))
            }
            let (y, _) = stepLocked(chunk, padInitial: false)
            if !y.isEmpty { out.append(contentsOf: y) }
            pos += stepN
        }
        let tail = flushLocked()
        if !tail.isEmpty { out.append(contentsOf: tail) }
        let dt = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        resetLocked()
        if out.count < targetLen {
            out.append(contentsOf: [Float](repeating: 0, count: targetLen - out.count))
        }
        return (Array(out[0..<targetLen]), dt)
    }
}
