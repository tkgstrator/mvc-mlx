import Foundation
import MLX
import MVCInference

/// Test-only replica of `MVCEngine`'s streaming / offline pipeline built from the public components.
///
/// It exists so evaluation code can run a latency geometry that is NOT in `MVCLatencyPreset.all`
/// (e.g. a long content head re-allocation) without touching the shipped preset table or the engine API.
/// It mirrors `MVCEngine.stepLocked` / `drainAlignedLocked` / `convertOfflineLocked` with the noise gate
/// disabled (the engine gate is the identity at `noiseGateDb = -200`). `ContentHeadCandidateEvalTests`
/// checks it against the real engine on the shipped 200 / 300 ms presets (with `zScale: defaultZScale`).
final class StreamingPipelineReplica {
    let mel = CausalLogMelMLX()
    let content: ContentStudentMLX
    let rmvpe: RMVPEStudentMLX
    let v6: MVCV6Vits48MLX
    private let tracker = OnlinePitchTracker()

    private(set) var preset: MVCLatencyPreset = .default
    private var pcmState: MLXArray?
    private var contentState: ContentStudentMLX.State?
    private var rmvpeState: RMVPEStudentMLX.State?
    private var pitchFifo: [(Float, Float, Float)] = []
    private var contentFifo: [[Float]] = []
    private var genPh: [[Float]] = []
    private var genHz: [Float] = []
    private var genUV: [Float] = []
    /// Optional external content features `[T][768]` that replace the student's streamed frames one-for-one
    /// (frame i of the stream -> `contentOverride[clamp(i + contentOverrideShift)]`); timing is unchanged.
    var contentOverride: [[Float]]?
    var contentOverrideShift = 0
    private var contentEmitted = 0

    /// `zScale` defaults to the training / pre-change value (`referenceZScale`) so the Stage 0 harnesses keep
    /// their numerical behaviour (they emulate other zScales via `mvc_v6_hybrid_zNNN` bias-shifted weights).
    /// Pass `MVCV6Vits48MLX.defaultZScale` to reproduce `MVCEngine` exactly.
    init(contentURL: URL, rmvpeURL: URL, voiceURL: URL, zScale: Float = MVCV6Vits48MLX.referenceZScale) throws {
        content = try ContentStudentMLX(safetensorsURL: contentURL)
        rmvpe = try RMVPEStudentMLX(safetensorsURL: rmvpeURL)
        v6 = try MVCV6Vits48MLX(safetensorsURL: voiceURL, voiceName: "v", zScale: zScale)
        reset()
    }

    /// True when the content model has an exact head for `preset` (no silent fallback to a shorter head,
    /// which would desynchronise the latency accounting).
    func supports(_ preset: MVCLatencyPreset) -> Bool {
        content.lookaheadsMs.contains(preset.contentLookaheadMs)
            && rmvpe.lookaheadsMs.contains(preset.pitchLookaheadMs)
    }

    func setPreset(_ p: MVCLatencyPreset) {
        preset = p
        reset()
    }

    /// `nil` = engine default pitch policy (online auto-target 285 Hz, cap +-12 st, as `MVCEngine`);
    /// non-nil = fixed shift in semitones for the whole utterance (auto-target disabled via `cap = 0`).
    func setStaticPitchShift(_ semitones: Double?) {
        tracker.cap = semitones == nil ? 12.0 : 0.0
        tracker.pitchOffsetSemitones = semitones ?? 0.0
        reset()
    }

    /// Median F0 (Hz) over voiced frames of the offline RMVPE student (`pitchHeadMs` head), or nil if unvoiced.
    func voicedMedianHz(_ pcm16k: [Float], pitchHeadMs: Int = MVCEngine.offlinePitchLookaheadMs) -> Double? {
        let melAll = mel.forward(MLXArray(pcm16k, [1, pcm16k.count]))
        let (hzMx, uvMx, _) = rmvpe.forwardFromMel(melAll, lookaheadMs: pitchHeadMs)
        eval(hzMx, uvMx)
        let hz = hzMx.asType(.float32).asArray(Float.self)
        let uv = uvMx.asType(.float32).asArray(Float.self)
        let voiced = zip(hz, uv).filter { $0.1 > 0.5 }.map { Double($0.0) }.sorted()
        guard !voiced.isEmpty else { return nil }
        let m = voiced.count / 2
        return voiced.count % 2 == 1 ? voiced[m] : 0.5 * (voiced[m - 1] + voiced[m])
    }

    func reset() {
        pcmState = mel.initState(batch: 1)
        contentState = content.initState(batch: 1)
        rmvpeState = rmvpe.initState(batch: 1)
        tracker.reset()
        v6.reset()
        pitchFifo.removeAll(keepingCapacity: true)
        contentFifo.removeAll(keepingCapacity: true)
        genPh.removeAll(keepingCapacity: true)
        genHz.removeAll(keepingCapacity: true)
        genUV.removeAll(keepingCapacity: true)
        contentEmitted = 0
    }

    /// Offline student content features `[T][768]` (full utterance, `headMs` head), as `offline()` uses them.
    func offlineStudentFeatures(_ pcm16k: [Float], headMs: Int = MVCEngine.offlineContentLookaheadMs) -> [[Float]] {
        let melAll = mel.forward(MLXArray(pcm16k, [1, pcm16k.count]))
        let ph = content.forwardFromMel(melAll, lookaheadMs: content.resolvedLookaheadMs(atMost: headMs))
        eval(ph)
        let flat = ph.asType(.float32).asArray(Float.self)
        let d = MVCConstants.contentDim
        return (0 ..< (flat.count / d)).map { Array(flat[($0 * d) ..< (($0 + 1) * d)]) }
    }

    /// Same contract as `MVCEngine.step(_:padInitial: true)`: one chunk in, `chunkSamplesOut` out.
    func step(_ pcm16k: [Float]) -> [Float] {
        let expectedOut = (pcm16k.count * MVCConstants.outSR) / MVCConstants.inSR
        guard let curPcm = pcmState, var cSt = contentState, var rSt = rmvpeState else { return [] }
        let (melChunk, nextPcm) = mel.step(MLXArray(pcm16k, [1, pcm16k.count]), pcmState: curPcm)
        pcmState = nextPcm
        if melChunk.dim(1) > 0 {
            let (hzMx, uvMx, cfMx) = rmvpe.stepFromMel(melChunk, state: &rSt, lookaheadMs: preset.pitchLookaheadMs)
            let phMx = content.stepFromMel(melChunk, state: &cSt, lookaheadMs: preset.contentLookaheadMs)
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
                let h = hzMx.asType(.float32).asArray(Float.self)
                let u = uvMx.asType(.float32).asArray(Float.self)
                let c = cfMx.asType(.float32).asArray(Float.self)
                for i in 0 ..< nPitch { pitchFifo.append((h[i], u[i], c[i])) }
            }
            let nPh = phMx.dim(1)
            if nPh > 0 {
                let flat = phMx.asType(.float32).asArray(Float.self)
                let d = MVCConstants.contentDim
                for i in 0 ..< nPh {
                    if let ov = contentOverride, !ov.isEmpty {
                        contentFifo.append(ov[min(max(contentEmitted + contentOverrideShift, 0), ov.count - 1)])
                    } else {
                        contentFifo.append(Array(flat[(i * d) ..< ((i + 1) * d)]))
                    }
                    contentEmitted += 1
                }
            }
        }
        var y = drain()
        if y.count < expectedOut {
            y = [Float](repeating: 0, count: expectedOut - y.count) + y
        }
        return y
    }

    private func drain() -> [Float] {
        let lg = preset.genLookaheadFrames
        let m = min(pitchFifo.count, contentFifo.count)
        if m > 0 {
            var hz = [Float](repeating: 0, count: m)
            var uv = [Float](repeating: 0, count: m)
            var cf = [Float](repeating: 0, count: m)
            var ph: [[Float]] = []
            ph.reserveCapacity(m)
            for i in 0 ..< m {
                let (h, u, c) = pitchFifo.removeFirst()
                hz[i] = h
                uv[i] = u > 0.5 ? 1.0 : 0.0
                cf[i] = c
                ph.append(contentFifo.removeFirst())
            }
            let shifted = tracker.step(hz: hz, uv: uv, conf: cf)
            for i in 0 ..< m {
                genPh.append(ph[i])
                genHz.append(shifted[i])
                genUV.append(uv[i])
            }
        }
        let avail = genPh.count
        guard avail > lg else { return [] }
        let fresh = avail - lg
        var phFlat: [Float] = []
        phFlat.reserveCapacity(avail * MVCConstants.contentDim)
        for i in 0 ..< avail { phFlat.append(contentsOf: genPh[i]) }
        let hzWin = Array(genHz[0 ..< avail])
        let uvWin = Array(genUV[0 ..< avail])
        genPh.removeFirst(fresh)
        genHz.removeFirst(fresh)
        genUV.removeFirst(fresh)
        let y = v6.step(phChunk: phFlat, f0Chunk: hzWin, uvChunk: uvWin, lookaheadFrames: lg)
        eval(y)
        return y.asType(.float32).asArray(Float.self)
    }

    /// `MVCEngine.convertUtterance(mode: .offline)` with a selectable content head (engine: fixed 40 ms).
    func offline(_ pcm16k: [Float], contentHeadMs: Int, pitchHeadMs: Int = MVCEngine.offlinePitchLookaheadMs) -> [Float] {
        let targetLen = (pcm16k.count * MVCConstants.outSR) / MVCConstants.inSR
        reset()
        let melAll = mel.forward(MLXArray(pcm16k, [1, pcm16k.count]))
        let (hzMx, uvMx, cfMx) = rmvpe.forwardFromMel(melAll, lookaheadMs: pitchHeadMs)
        let phMx = content.forwardFromMel(melAll, lookaheadMs: content.resolvedLookaheadMs(atMost: contentHeadMs))
        eval(hzMx, uvMx, cfMx, phMx)
        let hz = hzMx.asType(.float32).asArray(Float.self)
        let uv = uvMx.asType(.float32).asArray(Float.self).map { $0 > 0.5 ? Float(1.0) : Float(0.0) }
        let cf = cfMx.asType(.float32).asArray(Float.self)
        let ph = phMx.asType(.float32).asArray(Float.self)
        let n = min(hz.count, ph.count / MVCConstants.contentDim)
        let shifted = tracker.step(hz: Array(hz[0 ..< n]), uv: Array(uv[0 ..< n]), conf: Array(cf[0 ..< n]))
        let y = v6.forward(ph: Array(ph[0 ..< (n * MVCConstants.contentDim)]), f0: shifted, uv: Array(uv[0 ..< n]))
        eval(y)
        var out = y.asType(.float32).asArray(Float.self)
        reset()
        if out.count < targetLen { out += [Float](repeating: 0, count: targetLen - out.count) }
        return Array(out[0 ..< targetLen])
    }
}
