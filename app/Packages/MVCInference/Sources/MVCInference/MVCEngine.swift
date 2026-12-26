import Foundation
import MLX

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

    private var gate = MVCNoiseGate()

    private var config = MVCEngineConfig()
    private var lastComputeMs: Double = 0
    private var totalChunks: Int = 0

    public init() {}

    private var baseVoiceURL: URL?
    private var skippedVoicesStore: [String: String] = [:]
    private var skippedKindsStore: [String: MVCVoiceSkipKind] = [:]

    /// Voices that could not be loaded by the last `loadModels` / `preloadVoice` (voice key -> reason), e.g. an adapter whose
    /// required base checkpoint is missing or does not match its recorded provenance. Never contains loaded voices.
    public var skippedVoices: [String: String] { queue.sync { skippedVoicesStore } }
    public var skippedVoiceKinds: [String: MVCVoiceSkipKind] { queue.sync { skippedKindsStore } }

    /// Loads the frontends and every voice. Voice loading is fault-isolated: a voice whose weights / required base cannot be
    /// loaded (missing legacy base, provenance mismatch, corrupt file) is recorded in `skippedVoices` and skipped, so it can
    /// never block the remaining voices. Throws only when frontends fail to load or NO voice could be loaded.
    ///
    /// - Parameters:
    ///   - voiceBaseURLs: per-voice base checkpoint for LoRA adapters (takes precedence over `baseVoiceURL`).
    ///   - baseVoiceURL: explicit shared base for every adapter voice without a `voiceBaseURLs` entry. There is NO implicit
    ///     fallback: an adapter with neither binding is skipped (`baseRequired`), never merged onto an arbitrary primary voice.
    @discardableResult
    public func loadModels(
        contentURL: URL,
        rmvpeURL: URL,
        voiceURLs: [String: URL],
        defaultVoice: String? = nil,
        baseVoiceURL: URL? = nil,
        voiceBaseURLs: [String: URL] = [:],
        warmup: Bool = true,
    ) throws -> MVCEngineLoadReport {
        try queue.sync {
            guard let firstEntry = voiceURLs.sorted(by: { $0.key < $1.key }).first else {
                throw NSError(domain: "MVCInference", code: 20, userInfo: [NSLocalizedDescriptionKey: "At least one MVC v6 voice .safetensors is required"])
            }
            let requestedKey = (defaultVoice != nil && voiceURLs[defaultVoice!] != nil) ? defaultVoice! : firstEntry.key
            let sortedKeys = voiceURLs.keys.sorted()
            // Preferred primary first, then every other voice in key order as fall-back primaries.
            let candidates = [requestedKey] + sortedKeys.filter { $0 != requestedKey }

            let melMod = CausalLogMelMLX()
            let contentMod = try ContentStudentMLX(safetensorsURL: contentURL)
            let rmvpeMod = try RMVPEStudentMLX(safetensorsURL: rmvpeURL)

            var skipped: [String: String] = [:]
            var kinds: [String: MVCVoiceSkipKind] = [:]
            var primaryKey: String?
            var v6Opt: MVCV6Vits48MLX?
            for key in candidates {
                let url = voiceURLs[key]!
                do {
                    // zScale must match MVCLoRATrainer so LoRA adapters are trained under the inference noise level.
                    v6Opt = try MVCV6Vits48MLX(
                        safetensorsURL: url, voiceName: key, zScale: MVCV6Vits48MLX.defaultZScale,
                        baseURL: voiceBaseURLs[key] ?? baseVoiceURL,
                    )
                    primaryKey = key
                    break
                } catch {
                    skipped[key] = error.localizedDescription
                    kinds[key] = MVCVoiceSkipKind.classify(error)
                }
            }
            guard let v6Mod = v6Opt, let primaryKey else {
                // Every voice failed: surface ALL reasons (not just the first).
                throw MVCNoLoadableVoiceError(skippedVoices: skipped, skippedKinds: kinds)
            }
            // Only an EXPLICITLY passed shared base is kept (never inferred from the primary voice).
            self.baseVoiceURL = baseVoiceURL
            for name in sortedKeys where name != primaryKey && skipped[name] == nil {
                do {
                    try v6Mod.preloadVoice(name: name, url: voiceURLs[name]!, baseURL: voiceBaseURLs[name] ?? baseVoiceURL)
                } catch {
                    skipped[name] = error.localizedDescription
                    kinds[name] = MVCVoiceSkipKind.classify(error)
                }
            }
            self.skippedVoicesStore = skipped
            self.skippedKindsStore = kinds

            self.mel = melMod
            self.content = contentMod
            self.rmvpe = rmvpeMod
            self.v6 = v6Mod
            self.resetLocked()

            if warmup {
                let dummy = [Float](repeating: 0, count: self.config.chunkSamplesIn)
                for _ in 0 ..< 40 {
                    _ = self.stepLocked(dummy, padInitial: true)
                }
                self.resetLocked()
                self.totalChunks = 0
            }
            return MVCEngineLoadReport(
                loadedVoices: v6Mod.voices,
                activeVoice: primaryKey,
                skippedVoices: skipped,
                skippedKinds: kinds,
            )
        }
    }

    /// Loads one more voice. `baseURL` (or the explicit `baseVoiceURL` given to `loadModels`) is required for adapters;
    /// there is no implicit fallback to another voice. A successful load clears the voice from `skippedVoices`.
    public func preloadVoice(name: String, url: URL, activate: Bool = true, baseURL: URL? = nil) throws {
        try queue.sync {
            guard let v6 else {
                throw NSError(domain: "MVCInference", code: 21, userInfo: [NSLocalizedDescriptionKey: "Engine not loaded"])
            }
            try v6.preloadVoice(name: name, url: url, baseURL: baseURL ?? self.baseVoiceURL)
            skippedVoicesStore.removeValue(forKey: name)
            skippedKindsStore.removeValue(forKey: name)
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

    @discardableResult
    public func updateConfig(_ mutate: (inout MVCEngineConfig) -> Void) -> MVCEngineSnapshot {
        queue.sync {
            let oldPreset = config.preset
            mutate(&config)
            config.latencyModeMs = config.preset.latencyMs
            pitchTracker.targetHz = config.targetHz
            pitchTracker.pitchOffsetSemitones = config.pitchSemitones
            // A geometry change resets the whole pipeline (incl. the gate FIFO). Gate threshold/hangover
            // changes deliberately keep the FIFO: its entries describe audio still inside the pipeline,
            // and clearing it would misalign every later decision.
            if config.preset != oldPreset {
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

    /// Streams one chunk of 16 kHz mono input and returns 48 kHz output plus compute time (ms).
    ///
    /// - Parameter expectedChunkSamples: when non-nil and different from the active
    ///   `config.chunkSamplesIn` (e.g. a stale chunk cut before a preset switch reset the engine),
    ///   the call returns `([], 0)` without touching any engine state.
    public func step(_ pcm16k: [Float], padInitial: Bool = true, expectedChunkSamples: Int? = nil) -> ([Float], Double) {
        queue.sync {
            if let expected = expectedChunkSamples, expected != config.chunkSamplesIn {
                return ([], 0)
            }
            return stepLocked(pcm16k, padInitial: padInitial)
        }
    }

    public func convertUtterance(_ pcm16k: [Float], mode: MVCConvertMode = .offline) -> ([Float], Double) {
        queue.sync {
            if mode == .offline {
                return convertOfflineLocked(pcm16k)
            }
            return convertStreamLocked(pcm16k)
        }
    }

    /// Frontend heads used by `convertUtterance(mode: .offline)` (v6 / LoRA training condition).
    public static let offlineContentLookaheadMs = 40
    public static let offlinePitchLookaheadMs = 20

    // MARK: - Private Serial-Queue Implementation

    private func snapshotLocked() -> MVCEngineSnapshot {
        MVCEngineSnapshot(
            isLoaded: v6 != nil && content != nil && rmvpe != nil,
            sampleRateIn: MVCConstants.inSR,
            sampleRateOut: MVCConstants.outSR,
            chunkSamplesIn: config.chunkSamplesIn,
            activeVoice: v6?.activeVoice,
            voices: v6?.voices ?? [],
            config: config,
            lastComputeMs: lastComputeMs,
            totalChunks: totalChunks,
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
        gate.reset()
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
            for i in 0 ..< m {
                let (h, u, c) = pitchFifo.removeFirst()
                hzArr[i] = h
                uvArr[i] = u > 0.5 ? 1.0 : 0.0
                cfArr[i] = c
                phList.append(contentFifo.removeFirst())
            }
            let shifted = pitchTracker.step(hz: hzArr, uv: uvArr, conf: cfArr)
            for i in 0 ..< m {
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
            for i in 0 ..< winCount { phFlat.append(contentsOf: genPh[i]) }
            let hzWin = Array(genHz[0 ..< winCount])
            let uvWin = Array(genUV[0 ..< winCount])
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
        for _ in 0 ..< lg { phFlat.append(contentsOf: genPh.last!) }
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
              let curPcm = pcmState, var cSt = contentState, var rSt = rmvpeState
        else {
            let out = mvcUpsampleLinear16kTo48k(pcm16k)
            let dt = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            lastComputeMs = dt
            totalChunks += 1
            return (out, dt)
        }

        // Clickless RMS noise gate with hangover, delay-compensated: the decision for this input chunk is
        // queued and applied to the output samples that actually carry this input (see MVCNoiseGate).
        gate.push(pcm16k, thresholdDb: config.noiseGateDb, hangoverMs: config.gateHangoverMs)

        let (melChunk, nextPcm) = mel.step(MLXArray(pcm16k, [1, pcm16k.count]), pcmState: curPcm)
        pcmState = nextPcm

        if melChunk.dim(1) > 0 {
            let (hzMx, uvMx, cfMx) = rmvpe.stepFromMel(melChunk, state: &rSt, lookaheadMs: config.pitchLookaheadMs)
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
                for i in 0 ..< nPitch { pitchFifo.append((hArr[i], uArr[i], cArr[i])) }
            }
            let nPh = phMx.dim(1)
            if nPh > 0 {
                let pFlat = phMx.asType(.float32).asArray(Float.self)
                let d = MVCConstants.contentDim
                for i in 0 ..< nPh {
                    contentFifo.append(Array(pFlat[(i * d) ..< ((i + 1) * d)]))
                }
            }
        }

        var y = drainAlignedLocked(forceFlush: false)
        gate.apply(to: &y)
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
        let (hzMx, uvMx, cfMx) = rmvpe.flush(state: &rSt, lookaheadMs: config.pitchLookaheadMs)
        let phMx = content.flush(state: &cSt)
        rmvpeState = rSt
        contentState = cSt
        eval(hzMx, uvMx, cfMx, phMx)

        let nPitch = hzMx.dim(1)
        if nPitch > 0 {
            let hArr = hzMx.asType(.float32).asArray(Float.self)
            let uArr = uvMx.asType(.float32).asArray(Float.self)
            let cArr = cfMx.asType(.float32).asArray(Float.self)
            for i in 0 ..< nPitch { pitchFifo.append((hArr[i], uArr[i], cArr[i])) }
        }
        let nPh = phMx.dim(1)
        if nPh > 0 {
            let pFlat = phMx.asType(.float32).asArray(Float.self)
            let d = MVCConstants.contentDim
            for i in 0 ..< nPh {
                contentFifo.append(Array(pFlat[(i * d) ..< ((i + 1) * d)]))
            }
        }
        var tail = drainAlignedLocked(forceFlush: true)
        gate.apply(to: &tail)
        return tail
    }

    private func convertOfflineLocked(_ pcm16k: [Float]) -> ([Float], Double) {
        guard !pcm16k.isEmpty else { return ([], 0) }
        if config.bypass {
            return (mvcUpsampleLinear16kTo48k(pcm16k), 0)
        }
        guard let mel, let content, let rmvpe, let v6 else {
            return ([], 0)
        }
        let targetLen = (pcm16k.count * MVCConstants.outSR) / MVCConstants.inSR
        resetLocked()
        let t0 = CFAbsoluteTimeGetCurrent()
        let melAll = mel.forward(MLXArray(pcm16k, [1, pcm16k.count]))
        // Offline uses the TRAINING frontend condition (content 40 ms head, pitch 20 ms head),
        // independent of the live latency preset.
        let (hzMx, uvMx, cfMx) = rmvpe.forwardFromMel(melAll, lookaheadMs: Self.offlinePitchLookaheadMs)
        let phMx = content.forwardFromMel(melAll, lookaheadMs: content.resolvedLookaheadMs(atMost: Self.offlineContentLookaheadMs))
        eval(hzMx, uvMx, cfMx, phMx)

        let hzArr = hzMx.asType(.float32).asArray(Float.self)
        let uvArr = uvMx.asType(.float32).asArray(Float.self).map { $0 > 0.5 ? Float(1.0) : Float(0.0) }
        let cfArr = cfMx.asType(.float32).asArray(Float.self)
        let phFlat = phMx.asType(.float32).asArray(Float.self)
        let n = min(hzArr.count, phFlat.count / MVCConstants.contentDim)
        guard n > 0 else { return ([Float](repeating: 0, count: targetLen), 0) }

        let shifted = pitchTracker.step(hz: Array(hzArr[0 ..< n]), uv: Array(uvArr[0 ..< n]), conf: Array(cfArr[0 ..< n]))
        let yMx = v6.forward(
            ph: Array(phFlat[0 ..< (n * MVCConstants.contentDim)]),
            f0: shifted,
            uv: Array(uvArr[0 ..< n]),
        )
        eval(yMx)
        var out = yMx.asType(.float32).asArray(Float.self)
        let dt = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        resetLocked()
        if out.count < targetLen {
            out.append(contentsOf: [Float](repeating: 0, count: targetLen - out.count))
        }
        return (Array(out[0 ..< targetLen]), dt)
    }

    private func convertStreamLocked(_ pcm16k: [Float]) -> ([Float], Double) {
        let targetLen = (pcm16k.count * MVCConstants.outSR) / MVCConstants.inSR
        resetLocked()
        let stepN = config.chunkSamplesIn
        let t0 = CFAbsoluteTimeGetCurrent()
        var out: [Float] = []
        out.reserveCapacity(targetLen)
        var pos = 0
        while pos < pcm16k.count {
            var chunk = Array(pcm16k[pos ..< min(pcm16k.count, pos + stepN)])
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
        return (Array(out[0 ..< targetLen]), dt)
    }
}
