import AVFoundation
import Foundation
import MLX

// MARK: - LoRA Training Config, Progress & Result

public struct MVCLoRATrainingConfig: Sendable, Equatable {
    public var rank: Int = 16
    public var alpha: Float = 32.0
    public var steps: Int = 400
    public var learningRate: Float = 2e-4
    public var weightDecay: Float = 1e-4
    public var cropFrames: Int = 96       // 0.96 s = 46,080 samples @ 48 kHz
    public var gradClipNorm: Float = 2.0
    public var saveMerged: Bool = true
    public var saveAdapterOnly: Bool = true
    public var seed: Int = 42
    /// Also train additive 1-D deltas for the folded speaker-conditioning biases (`flow.f*.in_b.*`, `dec.pre_b`;
    /// 5,120 params). Saved as `lora_bias.<key>` in adapters and folded into merged files. Off by default so
    /// existing training behaviour (and adapters) stay bit-identical.
    public var trainSpeakerBiases: Bool = false

    // Opt-in quality improvements. Every default is neutral: `MVCLoRATrainingConfig()` trains bit-identically without them.

    /// Learning-rate multiplier for the `lora_bias.*` deltas (only with `trainSpeakerBiases`; e.g. 8). These deltas are
    /// never weight-decayed: decaying them would pull the voice back towards the base's mean speaker embedding.
    public var speakerBiasLRMultiplier: Float = 1.0
    /// Micro-batches averaged per optimizer step (`steps` keeps counting optimizer steps).
    public var gradAccumSteps: Int = 1
    /// EMA decay of the trained parameters; the EMA is what gets saved. 0 disables it (e.g. 0.98).
    public var emaDecay: Float = 0.0
    /// Probability in [0, 1] that a crop is picked for voiced density; the rest favour active speech. 0 = uniform crops.
    public var voicedCropPriority: Float = 0.0
    /// Weight of the 128-bin log-mel L1 term added to the MR-STFT loss. 0 disables it (e.g. 2).
    public var melLossWeight: Float = 0.0
    /// Also adapt the 18 Stage 0 MRF matrices (`dec.s0.rb*.d*.{c1_w,c2_w}`, 1.2 kHz).
    public var includeStage0MRF: Bool = false

    public init() {}

    /// Recommended "LoRA v2" recipe (`v2_fast_mel3` in docs/EXPERIMENTS.md); the app's default.
    /// `MVCLoRATrainingConfig()` stays neutral, so the quality options are opted into here only.
    public static var recommendedV2: MVCLoRATrainingConfig {
        var cfg = MVCLoRATrainingConfig()
        cfg.rank = 16
        cfg.alpha = 32.0
        cfg.steps = 200
        cfg.learningRate = 2.5e-4
        cfg.weightDecay = 1e-4
        cfg.cropFrames = 96
        cfg.gradClipNorm = 2.0
        cfg.trainSpeakerBiases = true
        cfg.speakerBiasLRMultiplier = 10.0
        cfg.gradAccumSteps = 4
        cfg.emaDecay = 0.98
        cfg.voicedCropPriority = 0.8
        cfg.melLossWeight = 3.0
        cfg.includeStage0MRF = false
        return cfg
    }

    public var loraScale: Float { alpha / Float(max(1, rank)) }
}

public enum MVCLoRAPhase: String, Sendable {
    case scanning
    case precomputing
    case training
    case saving
    case completed
    case cancelled
}

public struct MVCLoRAProgress: Sendable {
    public let phase: MVCLoRAPhase
    public let step: Int
    public let totalSteps: Int
    public let loss: Float
    public let avgStepMs: Double
    public let etaSeconds: Double
    public let message: String

    public init(
        phase: MVCLoRAPhase,
        step: Int,
        totalSteps: Int,
        loss: Float,
        avgStepMs: Double,
        etaSeconds: Double,
        message: String
    ) {
        self.phase = phase
        self.step = step
        self.totalSteps = totalSteps
        self.loss = loss
        self.avgStepMs = avgStepMs
        self.etaSeconds = etaSeconds
        self.message = message
    }
}

public struct MVCLoRATrainingResult: Sendable {
    public let mergedURL: URL?
    public let adapterURL: URL?
    public let clipCount: Int
    public let totalAudioSeconds: Double
    public let estimatedTargetHz: Double
    public let initialLoss: Float
    public let finalLoss: Float
    public let trainableParamCount: Int
    public let elapsedSeconds: Double
}

// MARK: - Differentiable Multi-Resolution Real-DFT STFT Loss (100% Real Float32 MLX)

private struct RealSTFTResolution {
    let nFFT: Int
    let hop: Int
    let overlapFactor: Int // nFFT / hop == 4
    let cosW: MLXArray     // [nFFT, bins]
    let sinW: MLXArray     // [nFFT, bins]

    init(nFFT: Int, hop: Int) {
        precondition(nFFT % hop == 0)
        self.nFFT = nFFT
        self.hop = hop
        self.overlapFactor = nFFT / hop
        let bins = nFFT / 2 + 1
        var win = [Float](repeating: 0, count: nFFT)
        for n in 0..<nFFT {
            win[n] = 0.5 - 0.5 * cosf(2.0 * Float.pi * Float(n) / Float(nFFT))
        }
        var cBuf = [Float](repeating: 0, count: nFFT * bins)
        var sBuf = [Float](repeating: 0, count: nFFT * bins)
        let twoPiOverN = 2.0 * Double.pi / Double(nFFT)
        for n in 0..<nFFT {
            let wn = Double(win[n])
            for k in 0..<bins {
                let ang = twoPiOverN * Double(k) * Double(n)
                cBuf[n * bins + k] = Float(wn * cos(ang))
                sBuf[n * bins + k] = Float(-wn * sin(ang))
            }
        }
        self.cosW = MLXArray(cBuf, [nFFT, bins])
        self.sinW = MLXArray(sBuf, [nFFT, bins])
        eval(self.cosW, self.sinW)
    }

    func magnitude(_ wav1D: MLXArray) -> MLXArray {
        // Pure differentiable framing via block reshape + concat (zero asStrided, zero huge conv1d im2col)
        let n = wav1D.dim(0)
        let nBlocks = n / hop
        let usable = nBlocks * hop
        let blocks = wav1D[0..<usable].reshaped([nBlocks, hop])
        let nFrames = max(1, nBlocks - overlapFactor + 1)
        var parts: [MLXArray] = []
        parts.reserveCapacity(overlapFactor)
        for j in 0..<overlapFactor {
            parts.append(blocks[j..<(j + nFrames), 0...])
        }
        let frames = concatenated(parts, axis: 1) // [nFrames, nFFT]
        let re = matmul(frames, cosW)
        let im = matmul(frames, sinW)
        return MLX.sqrt(re * re + im * im + Float(1e-7))
    }
}

private struct MultiResSTFTLoss {
    private static let melNFFT = 2048
    private static let melBands = 128

    let resolutions: [RealSTFTResolution]
    let melLossWeight: Float
    let melFB: MLXArray? // [1025, 128]; nil when the log-mel term is disabled

    init(melLossWeight: Float = 0) {
        self.melLossWeight = melLossWeight
        if melLossWeight > 0 {
            let bins = Self.melNFFT / 2 + 1
            let fb = MLXArray(CausalLogMelMLX.slaneyMelFilterbank(
                nFreqs: bins,
                fMin: 0.0,
                fMax: Double(MVCConstants.outSR / 2),
                nMels: Self.melBands,
                sampleRate: MVCConstants.outSR
            ), [bins, Self.melBands])
            eval(fb)
            self.melFB = fb
        } else {
            self.melFB = nil
        }
        self.resolutions = [
            RealSTFTResolution(nFFT: 256, hop: 64),
            RealSTFTResolution(nFFT: 512, hop: 128),
            RealSTFTResolution(nFFT: 1024, hop: 256),
            RealSTFTResolution(nFFT: 2048, hop: 512),
        ]
    }

    func callAsFunction(pred: MLXArray, target: MLXArray) -> MLXArray {
        let p1 = pred.reshaped([-1])
        let t1 = target.reshaped([-1])
        var total = MLX.abs(p1 - t1).mean() * Float(2.0)
        let invN = Float(1.0 / Double(resolutions.count))
        for res in resolutions {
            let pm = res.magnitude(p1)
            let tm = res.magnitude(t1)
            let diff = pm - tm
            let sc = MLX.sqrt((diff * diff).sum() + Float(1e-7)) / MLX.sqrt((tm * tm).sum() + Float(1e-7))
            let logL1 = MLX.abs(MLX.log(pm + Float(1e-5)) - MLX.log(tm + Float(1e-5))).mean()
            total = total + (sc + logL1) * invN
            if let melFB, res.nFFT == Self.melNFFT {
                // Reuses this resolution's magnitudes, so the mel term costs no extra STFT.
                let pMel = matmul(pm, melFB)
                let tMel = matmul(tm, melFB)
                let melL1 = MLX.abs(MLX.log(pMel + Float(1e-5)) - MLX.log(tMel + Float(1e-5))).mean()
                total = total + melL1 * melLossWeight
            }
        }
        return total
    }
}

// MARK: - Precomputed Clip & Batch

private struct PrecomputedClip {
    let ph: [Float]      // [T * 768]
    let f0: [Float]      // [T]
    let uv: [Float]      // [T]
    let wav48: [Float]   // [T * 480]
    let frames: Int
}

/// Voiced-priority crop sampler: O(1) window scores from per-clip prefix sums, best-of-K over uniform candidates.
/// Ties (e.g. all-silent clips) keep the first candidate, i.e. fall back to a uniform draw.
@_spi(Testing) public struct VoicedCropSampler {
    private struct ClipIndex {
        let frames: Int
        let voicedPrefix: [Int] // [frames + 1]
        let activePrefix: [Int] // [frames + 1]
    }

    private static let voicedCandidates = 6
    private static let activeCandidates = 2

    private let clips: [ClipIndex]
    private let cumulativeWeights: [Double]

    /// `uv` holds one value per frame and `wav48` holds `MVCConstants.outHop` samples per frame.
    public init(clips source: [(uv: [Float], wav48: [Float])]) {
        let hop = MVCConstants.outHop
        let rms: [[Float]] = source.map { clip in
            (0..<clip.uv.count).map { t in
                var sum: Float = 0
                for i in (t * hop)..<((t + 1) * hop) { sum += clip.wav48[i] * clip.wav48[i] }
                return (sum / Float(hop)).squareRoot()
            }
        }
        // Active = within -26 dB of the dataset's speech level and above -60 dBFS. Keeps unvoiced consonants, drops silence.
        let sorted = rms.flatMap { $0 }.sorted()
        let p90 = sorted.isEmpty ? 0 : sorted[Int(0.9 * Double(sorted.count - 1))]
        let threshold = max(Float(1e-3), 0.05 * p90)

        func prefix(_ flags: [Bool]) -> [Int] {
            var out = [0]
            out.reserveCapacity(flags.count + 1)
            for flag in flags { out.append(out[out.count - 1] + (flag ? 1 : 0)) }
            return out
        }
        var index: [ClipIndex] = []
        var cumulative: [Double] = []
        var total = 0.0
        for (clip, energy) in zip(source, rms) {
            let active = prefix(energy.map { $0 > threshold })
            index.append(ClipIndex(frames: clip.uv.count, voicedPrefix: prefix(clip.uv.map { $0 > 0.5 }), activePrefix: active))
            total += max(1.0, Double(active[active.count - 1]) + 0.25 * Double(clip.uv.count))
            cumulative.append(total)
        }
        self.clips = index
        self.cumulativeWeights = cumulative
    }

    public func sample(cropFrames: Int, priority: Float, nextUniform: () -> Double) -> (clip: Int, start: Int) {
        let target = nextUniform() * (cumulativeWeights.last ?? 0)
        let clipIdx = cumulativeWeights.firstIndex { target < $0 } ?? (clips.count - 1)
        let clip = clips[clipIdx]
        let cropT = min(cropFrames, clip.frames)
        let maxStart = clip.frames - cropT
        guard maxStart > 0 else { return (clipIdx, 0) }

        func count(_ prefix: [Int], _ start: Int) -> Double { Double(prefix[start + cropT] - prefix[start]) }
        let preferVoiced = nextUniform() < Double(priority)
        var best = 0
        var bestScore = -Double.infinity
        for _ in 0..<(preferVoiced ? Self.voicedCandidates : Self.activeCandidates) {
            let start = Int(nextUniform() * Double(maxStart + 1)) % (maxStart + 1)
            let active = count(clip.activePrefix, start)
            let score = preferVoiced ? 0.7 * count(clip.voicedPrefix, start) + 0.3 * active : active
            if score > bestScore {
                best = start
                bestScore = score
            }
        }
        return (clipIdx, best)
    }
}

private struct LoRABatch {
    let ph: MLXArray
    let pitch: MLXArray
    let zn: MLXArray
    let har: MLXArray
    let gt48: MLXArray
}

// MARK: - Pure Swift Apple Silicon MLX LoRA Trainer

/// Trains custom speaker LoRA adapters for MVC v6 (48 kHz) entirely on Apple Silicon GPU via `mlx-swift` (zero Python).
public final class MVCLoRATrainer: @unchecked Sendable {
    private var cancelled = false
    private let lock = NSLock()

    public init() {}

    public func cancel() {
        lock.lock()
        cancelled = true
        lock.unlock()
    }

    private func isCancelled() -> Bool {
        lock.lock()
        let v = cancelled
        lock.unlock()
        return v
    }

    /// Scans a directory recursively for supported audio clips (`.wav`, `.m4a`, `.mp3`, `.flac`, `.aiff`, `.caf`).
    public static func discoverAudioFiles(in directory: URL) -> [URL] {
        let exts: Set<String> = ["wav", "m4a", "mp3", "flac", "aiff", "aif", "caf"]
        guard let en = FileManager.default.enumerator(
            at: directory,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else { return [] }
        var out: [URL] = []
        for case let url as URL in en {
            if exts.contains(url.pathExtension.lowercased()) {
                out.append(url)
            }
        }
        return out.sorted { $0.path < $1.path }
    }

    /// Loads any audio file natively via AVAudioFile at 48 kHz mono and matching 16 kHz mono.
    public static func loadMono48kAnd16k(url: URL) throws -> (wav48: [Float], wav16: [Float]) {
        let file = try AVAudioFile(forReading: url)
        let format = file.processingFormat
        let frameCount = AVAudioFrameCount(file.length)
        guard frameCount > 0,
              let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount) else {
            return ([], [])
        }
        try file.read(into: buf)
        let n = Int(buf.frameLength)
        let chCount = max(1, Int(format.channelCount))
        var mono = [Float](repeating: 0, count: n)
        if let chData = buf.floatChannelData {
            for c in 0..<chCount {
                let ptr = chData[c]
                for i in 0..<n { mono[i] += ptr[i] / Float(chCount) }
            }
        }
        let wav48 = resampleLinear(mono, from: format.sampleRate, to: Double(MVCConstants.outSR))
        let wav16 = resampleLinear(wav48, from: Double(MVCConstants.outSR), to: Double(MVCConstants.inSR))
        return (wav48, wav16)
    }

    private static func resampleLinear(_ input: [Float], from srcSr: Double, to dstSr: Double) -> [Float] {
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

    /// Returns the 2D `[in, out]` weight tensor keys targeted for LoRA speaker adaptation.
    /// `includeStage0MRF` adds the Stage 0 ResBlock matrices; Stages 1-3 store 3D kernels and always stay frozen.
    public static func selectLoRATargetKeys(from weights: [String: MLXArray], includeStage0MRF: Bool = false) -> [String] {
        var keys: [String] = []
        for (k, arr) in weights where arr.ndim == 2 {
            let isFront = k.hasPrefix("front.") && (
                k == "front.emb_w" || k == "front.proj_w" ||
                k.hasSuffix(".qkv_w") || k.hasSuffix(".o_w") ||
                k.hasSuffix(".f1_w") || k.hasSuffix(".f2_w")
            )
            let isFlow = k.hasPrefix("flow.") && (
                k.hasSuffix(".pre_w") || k.contains(".in_w.") ||
                k.contains(".rs_w.") || k.hasSuffix(".post_w")
            )
            let isDec = k == "dec.pre_w" || (k.hasPrefix("dec.s") && k.hasSuffix(".up_w"))
            let isStage0MRF = includeStage0MRF && k.hasPrefix("dec.s0.rb") && (k.hasSuffix(".c1_w") || k.hasSuffix(".c2_w"))
            if isFront || isFlow || isDec || isStage0MRF {
                keys.append(k)
            }
        }
        return keys.sorted()
    }

    /// Folded speaker-conditioning 1-D bias keys (`flow.f{0..3}.in_b.{0..2}` + `dec.pre_b`) trainable as additive deltas.
    public static func selectSpeakerBiasKeys(from weights: [String: MLXArray]) -> [String] {
        weights.compactMap { k, arr -> String? in
            guard arr.ndim == 1 else { return nil }
            let isFlowBias = k.hasPrefix("flow.f") && k.contains(".in_b.")
            return (isFlowBias || k == "dec.pre_b") ? k : nil
        }.sorted()
    }

    /// Sanitised voice stem (`"My Voice"` -> `my_voice`; empty -> `custom_voice`).
    public static func sanitizedStem(_ voiceName: String) -> String {
        let key = voiceName
            .lowercased()
            .replacingOccurrences(of: " ", with: "_")
            .filter { $0.isLetter || $0.isNumber || $0 == "_" || $0 == "-" }
        return key.isEmpty ? "custom_voice" : key
    }

    /// Output filenames for a stem: `(adapter, merged)`.
    public static func outputFilenames(stem: String, rank: Int) -> (adapter: String, merged: String) {
        ("mvc_v6_\(stem)_lora_r\(rank).safetensors", "mvc_v6_\(stem)_48k.safetensors")
    }

    /// Picks the output stem so that NEITHER artifact can ever overwrite a catalog base / frontend, the training base file
    /// itself (compared by canonical path AND file identity, symlinks resolved, case-insensitively) or a file of the same
    /// identity. A colliding label (`"base"`, `"base_jp"`, …) is disambiguated with a `_voice` / `_voiceN` suffix.
    public static func resolveOutputStem(voiceName: String, rank: Int, outputDirectory: URL, baseModelURL: URL) -> String {
        let fm = FileManager.default
        let baseResolved = baseModelURL.resolvingSymlinksInPath().standardizedFileURL
        let baseIdentity = try? FileIdentity.of(baseModelURL)
        let dirResolved = outputDirectory.resolvingSymlinksInPath().standardizedFileURL
        func collides(_ filename: String) -> Bool {
            let lower = filename.lowercased()
            if MVCBaseCatalog.reservedFilenames.contains(lower) { return true }
            if lower == baseModelURL.lastPathComponent.lowercased() { return true }
            let dest = dirResolved.appendingPathComponent(filename)
            if dest.resolvingSymlinksInPath().standardizedFileURL.path.lowercased() == baseResolved.path.lowercased() { return true }
            if fm.fileExists(atPath: dest.path), let id = baseIdentity, let destId = try? FileIdentity.of(dest), destId.key == id.key { return true }
            return false
        }
        let stem = sanitizedStem(voiceName)
        func clash(_ stem: String) -> Bool {
            let f = outputFilenames(stem: stem, rank: rank)
            return collides(f.adapter) || collides(f.merged)
        }
        guard clash(stem) else { return stem }
        var n = 1
        while true {
            let candidate = n == 1 ? "\(stem)_voice" : "\(stem)_voice\(n)"
            if !clash(candidate) { return candidate }
            n += 1
        }
    }

    /// Runs complete Pure Swift Apple Silicon MLX LoRA training from target speaker audio files.
    public func train(
        audioFiles: [URL],
        baseModelURL: URL,
        contentURL: URL,
        rmvpeURL: URL,
        outputDirectory: URL,
        voiceName: String,
        config: MVCLoRATrainingConfig = MVCLoRATrainingConfig(),
        onProgress: ((MVCLoRAProgress) -> Void)? = nil
    ) throws -> MVCLoRATrainingResult {
        lock.lock()
        cancelled = false
        lock.unlock()

        let tStart = CFAbsoluteTimeGetCurrent()
        // Base provenance (written into every saved artifact so adapters can never be merged onto the wrong base).
        guard !audioFiles.isEmpty else {
            throw NSError(domain: "MVCInference", code: 30, userInfo: [NSLocalizedDescriptionKey: "No audio files provided for LoRA training"])
        }
        // The base file's identity is pinned BEFORE hashing; it must be unchanged after every read of it (TOCTOU guard),
        // otherwise the recorded SHA-256 would not describe the weights that were actually trained on.
        let baseIdentity = try FileIdentity.of(baseModelURL)
        guard baseIdentity.isRegularFile else {
            throw NSError(domain: "MVCInference", code: 32, userInfo: [NSLocalizedDescriptionKey: "Base model '\(baseModelURL.lastPathComponent)' is not a regular file"])
        }
        let baseDigest = try SafetensorsHeader.sha256Digest(url: baseModelURL)
        let baseSHA256 = SafetensorsHeader.hexString(baseDigest)
        let baseFilename = baseModelURL.lastPathComponent
        // Decided up-front so a label such as "base" / "base_jp" can never target a catalog base (or the training base).
        let stem = Self.resolveOutputStem(voiceName: voiceName, rank: max(4, config.rank), outputDirectory: outputDirectory, baseModelURL: baseModelURL)

        onProgress?(MVCLoRAProgress(
            phase: .scanning, step: 0, totalSteps: config.steps, loss: 0,
            avgStepMs: 0, etaSeconds: 0, message: "Loading frontends & base MVC v6 weights..."
        ))

        let mel = CausalLogMelMLX()
        let content = try ContentStudentMLX(safetensorsURL: contentURL)
        let rmvpe = try RMVPEStudentMLX(safetensorsURL: rmvpeURL)
        // Same zScale as MVCEngine inference so `forwardWithParams` trains under the shipped noise level.
        let v6 = try MVCV6Vits48MLX(safetensorsURL: baseModelURL, voiceName: "base", zScale: MVCV6Vits48MLX.defaultZScale)

        let origArrays = try MLX.loadArrays(url: baseModelURL)
        guard try FileIdentity.of(baseModelURL) == baseIdentity else { throw SafetensorsHeaderError.fileChanged(baseFilename) }
        guard let modesArr = origArrays["meta.mrf_modes"] else {
            throw NSError(domain: "MVCInference", code: 31, userInfo: [NSLocalizedDescriptionKey: "Invalid base MVC v6 safetensors"])
        }
        let mrfModes = modesArr.asType(.int32).asArray(Int32.self).map { Int($0) }

        // Keep an FP32 copy of base weights for numerically clean LoRA gradients on Apple Silicon
        var baseFP32: [String: MLXArray] = Dictionary(minimumCapacity: origArrays.count)
        for (k, v) in origArrays {
            if k.hasPrefix("meta.") || k == "dec.src_lin" { continue }
            baseFP32[k] = v.asType(.float32)
        }
        eval(Array(baseFP32.values))

        // 1. Precompute causal student features (ContentStudent-v3 + RMVPEStudent) for all audio clips
        var clips: [PrecomputedClip] = []
        var voicedF0All: [Float] = []
        var totalAudioSec: Double = 0

        for (idx, fileURL) in audioFiles.enumerated() {
            if isCancelled() {
                onProgress?(MVCLoRAProgress(phase: .cancelled, step: 0, totalSteps: config.steps, loss: 0, avgStepMs: 0, etaSeconds: 0, message: "Cancelled"))
                throw CancellationError()
            }
            onProgress?(MVCLoRAProgress(
                phase: .precomputing, step: idx + 1, totalSteps: audioFiles.count, loss: 0,
                avgStepMs: 0, etaSeconds: 0,
                message: "Extracting features (\(idx + 1)/\(audioFiles.count)): \(fileURL.lastPathComponent)"
            ))
            let (wav48, wav16) = try Self.loadMono48kAnd16k(url: fileURL)
            let minFrames = 32
            let tFrames = min(wav16.count / MVCConstants.inHop, wav48.count / MVCConstants.outHop)
            guard tFrames >= minFrames else { continue }

            let w16Trim = Array(wav16[0..<(tFrames * MVCConstants.inHop)])
            let w48Trim = Array(wav48[0..<(tFrames * MVCConstants.outHop)])
            let melArr = mel.forward(MLXArray(w16Trim, [1, w16Trim.count]))
            let (hzMx, uvMx, _) = rmvpe.forwardFromMel(melArr, lookaheadMs: 20)
            let phMx = content.forwardFromMel(melArr, lookaheadMs: 40)
            eval(hzMx, uvMx, phMx)

            let hzArr = hzMx.asType(.float32).asArray(Float.self)
            let uvArr = uvMx.asType(.float32).asArray(Float.self)
            let phArr = phMx.asType(.float32).asArray(Float.self)
            let n = min(tFrames, min(hzArr.count, phArr.count / MVCConstants.contentDim))
            guard n >= minFrames else { continue }

            for i in 0..<n where uvArr[i] > 0.5 && hzArr[i] >= 60 && hzArr[i] <= 900 {
                voicedF0All.append(hzArr[i])
            }
            totalAudioSec += Double(n) * 0.01
            clips.append(PrecomputedClip(
                ph: Array(phArr[0..<(n * MVCConstants.contentDim)]),
                f0: Array(hzArr[0..<n]),
                uv: Array(uvArr[0..<n]),
                wav48: Array(w48Trim[0..<(n * MVCConstants.outHop)]),
                frames: n
            ))
        }

        guard !clips.isEmpty else {
            throw NSError(domain: "MVCInference", code: 32, userInfo: [NSLocalizedDescriptionKey: "No valid audio clips (>= 0.32s) found in training folder"])
        }

        let estimatedTargetHz: Double
        if !voicedF0All.isEmpty {
            let s = voicedF0All.sorted()
            estimatedTargetHz = Double(s[s.count / 2])
        } else {
            estimatedTargetHz = 240.0
        }

        // 2. Initialize LoRA (A, B) matrices (A ~ Kaiming normal, B = 0 -> exact base output at step 0)
        let targetKeys = Self.selectLoRATargetKeys(from: baseFP32, includeStage0MRF: config.includeStage0MRF)
        let rank = max(4, config.rank)
        let scale = config.loraScale

        var rngState: UInt64 = UInt64(bitPattern: Int64(config.seed)) ^ 0x9E37_79B9_7F4A_7C15
        func nextUniform() -> Double {
            rngState &+= 0x9E37_79B9_7F4A_7C15
            var z = rngState
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            z = z ^ (z >> 31)
            return (Double(z >> 11) + 0.5) / 9_007_199_254_740_992.0
        }
        func nextGaussian() -> Float {
            let u1 = max(1e-12, nextUniform())
            let u2 = nextUniform()
            return Float(sqrt(-2.0 * log(u1)) * cos(2.0 * Double.pi * u2))
        }

        var flatParamNames: [String] = []
        var loraParams: [String: MLXArray] = [:]
        var adamM: [String: MLXArray] = [:]
        var adamV: [String: MLXArray] = [:]
        var trainableCount = 0

        func ndKey(_ raw: String, _ suffix: String) -> String {
            raw.replacingOccurrences(of: ".", with: "__") + suffix
        }

        for key in targetKeys {
            let w = baseFP32[key]!
            let inDim = w.dim(0)
            let outDim = w.dim(1)
            let aName = ndKey(key, "_A")
            let bName = ndKey(key, "_B")
            let std = Float(1.0 / sqrt(Double(inDim)))
            var aBuf = [Float](repeating: 0, count: inDim * rank)
            for i in 0..<aBuf.count { aBuf[i] = nextGaussian() * std }
            let aArr = MLXArray(aBuf, [inDim, rank])
            let bArr = MLXArray.zeros([rank, outDim], dtype: .float32)
            loraParams[aName] = aArr
            loraParams[bName] = bArr
            adamM[aName] = MLXArray.zeros([inDim, rank], dtype: .float32)
            adamV[aName] = MLXArray.zeros([inDim, rank], dtype: .float32)
            adamM[bName] = MLXArray.zeros([rank, outDim], dtype: .float32)
            adamV[bName] = MLXArray.zeros([rank, outDim], dtype: .float32)
            flatParamNames.append(aName)
            flatParamNames.append(bName)
            trainableCount += (inDim * rank) + (rank * outDim)
        }

        // Optional folded speaker-bias deltas (zero-initialized, additive, AdamW-trained alongside LoRA A/B).
        let biasKeys = config.trainSpeakerBiases ? Self.selectSpeakerBiasKeys(from: baseFP32) : []
        let biasParamNames = Set(biasKeys.map { ndKey($0, "_D") })
        for key in biasKeys {
            let n = baseFP32[key]!.dim(0)
            let dName = ndKey(key, "_D")
            loraParams[dName] = MLXArray.zeros([n], dtype: .float32)
            adamM[dName] = MLXArray.zeros([n], dtype: .float32)
            adamV[dName] = MLXArray.zeros([n], dtype: .float32)
            flatParamNames.append(dName)
            trainableCount += n
        }
        eval(Array(loraParams.values) + Array(adamM.values) + Array(adamV.values))

        // 3. Build valueAndGrad over LoRA NestedDictionary
        let mrStft = MultiResSTFTLoss(melLossWeight: config.melLossWeight)
        let vg = valueAndGrad { (params: NestedDictionary<String, MLXArray>, batch: LoRABatch) -> [MLXArray] in
            var pEff = baseFP32
            for key in targetKeys {
                let a = params[unwrapping: ndKey(key, "_A")]!
                let b = params[unwrapping: ndKey(key, "_B")]!
                pEff[key] = pEff[key]! + matmul(a, b) * scale
            }
            for key in biasKeys {
                pEff[key] = pEff[key]! + params[unwrapping: ndKey(key, "_D")]!
            }
            let yPred = v6.forwardWithParams(
                phArr: batch.ph,
                pitchArr: batch.pitch,
                znArr: batch.zn,
                harArr: batch.har,
                p: pEff,
                mrfModes: mrfModes
            )
            let loss = mrStft(pred: yPred, target: batch.gt48)
            return [loss]
        }

        // 4. Training loop (AdamW + Cosine LR + Global Grad Clip)
        let beta1: Float = 0.9
        let beta2: Float = 0.999
        let eps: Float = 1e-8
        var initialLoss: Float = 0
        var finalLoss: Float = 0
        var emaStepMs: Double = 0
        let accum = max(1, config.gradAccumSteps)
        let emaDecay = min(config.emaDecay, 0.9999)
        let useEMA = emaDecay > 0
        // Seeded with the initial parameters so every exported key exists even if a parameter never receives a gradient.
        var emaParams = useEMA ? loraParams : [:]
        let cropPriority = min(config.voicedCropPriority, 1.0)
        let cropSampler = cropPriority > 0 ? VoicedCropSampler(clips: clips.map { (uv: $0.uv, wav48: $0.wav48) }) : nil

        /// Random crop -> model inputs + 48 kHz target. `seedOffset` selects the latent / excitation noise.
        func sampleBatch(seedOffset: Int) -> LoRABatch {
            let clipIdx: Int
            let startF: Int
            if let cropSampler {
                (clipIdx, startF) = cropSampler.sample(cropFrames: config.cropFrames, priority: cropPriority, nextUniform: nextUniform)
            } else {
                clipIdx = Int(nextUniform() * Double(clips.count)) % clips.count
                let maxStart = max(0, clips[clipIdx].frames - config.cropFrames)
                startF = maxStart > 0 ? (Int(nextUniform() * Double(maxStart + 1)) % (maxStart + 1)) : 0
            }
            let clip = clips[clipIdx]
            let cropT = min(config.cropFrames, clip.frames)

            let phSlice = Array(clip.ph[(startF * MVCConstants.contentDim)..<((startF + cropT) * MVCConstants.contentDim)])
            let f0Slice = Array(clip.f0[startF..<(startF + cropT)])
            let uvSlice = Array(clip.uv[startF..<(startF + cropT)])
            let gtSlice = Array(clip.wav48[(startF * MVCConstants.outHop)..<((startF + cropT) * MVCConstants.outHop)])

            let f0r = MVCV6Vits48MLX.rvcF0(f0: f0Slice, uv: uvSlice)
            let pitch = MVCV6Vits48MLX.f0ToCoarse(f0r)
            let zn = v6.makeLatentNoise(T: cropT, seedOffset: seedOffset)
            let har = v6.makeHarSourceTorchlike(f0r, seedOffset: seedOffset)

            return LoRABatch(
                ph: MLXArray(phSlice, [1, cropT, MVCConstants.contentDim]),
                pitch: MLXArray(pitch, [1, cropT]),
                zn: MLXArray(zn, [1, cropT, MVCV6Vits48MLX.inter]),
                har: MLXArray(har, [1, cropT * MVCConstants.outHop]),
                gt48: MLXArray(gtSlice, [1, cropT * MVCConstants.outHop])
            )
        }

        for step in 1...config.steps {
            let stepT0 = CFAbsoluteTimeGetCurrent()
            let paramND = NestedDictionary(values: loraParams.mapValues { NestedItem<String, MLXArray>.value($0) })
            var lossArr = MLXArray(Float(0.0))
            var gradsDict: [String: MLXArray] = Dictionary(minimumCapacity: flatParamNames.count)

            for micro in 0..<accum {
                if isCancelled() {
                    onProgress?(MVCLoRAProgress(
                        phase: .cancelled, step: step, totalSteps: config.steps, loss: finalLoss,
                        avgStepMs: emaStepMs, etaSeconds: 0, message: "Cancelled at step \(step)"
                    ))
                    throw CancellationError()
                }
                // Equals `step` without accumulation; distinct noise per micro-batch with it.
                let (losses, gradsND) = vg(paramND, sampleBatch(seedOffset: (step - 1) * accum + micro + 1))
                if accum == 1 {
                    lossArr = losses[0]
                    for name in flatParamNames { gradsDict[name] = gradsND[unwrapping: name] }
                    continue
                }
                let invAccum = Float(1.0 / Double(accum))
                lossArr = lossArr + losses[0] * invAccum
                for name in flatParamNames {
                    guard let g = gradsND[unwrapping: name] else { continue }
                    let scaled = g * invAccum
                    gradsDict[name] = gradsDict[name].map { $0 + scaled } ?? scaled
                }
                // Materialize now so this micro-batch's activations are freed before the next one is built. The last
                // micro-batch is evaluated together with the optimizer update below.
                if micro < accum - 1 { eval([lossArr] + Array(gradsDict.values)) }
            }

            // Global gradient L2 norm for clipping
            var sqNorm = MLXArray(Float(0.0))
            for name in flatParamNames {
                if let g = gradsDict[name] { sqNorm = sqNorm + (g * g).sum() }
            }
            let totalNorm = MLX.sqrt(sqNorm + Float(1e-12))
            let clipCoeff = minimum(MLXArray(Float(1.0)), MLXArray(config.gradClipNorm) / totalNorm)

            // Cosine LR schedule with short warmup
            let warmupSteps = min(20, max(1, config.steps / 10))
            let lr: Float
            if step <= warmupSteps {
                lr = config.learningRate * Float(step) / Float(warmupSteps)
            } else {
                let prog = Double(step - warmupSteps) / Double(max(1, config.steps - warmupSteps))
                let cosScale = 0.1 + 0.9 * 0.5 * (1.0 + cos(Double.pi * prog))
                lr = config.learningRate * Float(cosScale)
            }
            let bc1 = Float(1.0 - pow(Double(beta1), Double(step)))
            let bc2 = Float(1.0 - pow(Double(beta2), Double(step)))

            var toEval: [MLXArray] = [lossArr]
            toEval.reserveCapacity(1 + flatParamNames.count * (useEMA ? 4 : 3))
            // EMA mirrors the live weights during warmup, then ramps from a running mean up to `emaDecay`, so the
            // zero-initialized B / bias deltas leave no start-up bias in the average.
            let sinceWarmup = Float(max(0, step - warmupSteps))
            let emaStepDecay = min(emaDecay, sinceWarmup / (sinceWarmup + 1.0))

            for name in flatParamNames {
                guard let gRaw = gradsDict[name], let w = loraParams[name],
                      let mPrev = adamM[name], let vPrev = adamV[name] else { continue }
                let g = gRaw * clipCoeff
                let mNew = mPrev * beta1 + g * (1.0 - beta1)
                let vNew = vPrev * beta2 + (g * g) * (1.0 - beta2)
                let mHat = mNew / bc1
                let vHat = vNew / bc2
                let isBias = biasParamNames.contains(name)
                let paramLR = isBias ? lr * max(0.0, config.speakerBiasLRMultiplier) : lr
                let paramWD: Float = isBias ? 0.0 : config.weightDecay
                let wNew = w * (1.0 - paramLR * paramWD) - (mHat / (MLX.sqrt(vHat) + eps)) * paramLR
                loraParams[name] = wNew
                adamM[name] = mNew
                adamV[name] = vNew
                toEval.append(wNew)
                toEval.append(mNew)
                toEval.append(vNew)
                if useEMA, let emaPrev = emaParams[name] {
                    let emaNew = emaPrev * emaStepDecay + wNew * (1.0 - emaStepDecay)
                    emaParams[name] = emaNew
                    toEval.append(emaNew)
                }
            }
            eval(toEval)

            let lossVal = lossArr.item(Float.self)
            if step == 1 { initialLoss = lossVal }
            finalLoss = lossVal

            let stepMs = (CFAbsoluteTimeGetCurrent() - stepT0) * 1000.0
            emaStepMs = (step <= 2) ? stepMs : (0.85 * emaStepMs + 0.15 * stepMs)
            let etaSec = Double(config.steps - step) * (emaStepMs / 1000.0)

            onProgress?(MVCLoRAProgress(
                phase: .training,
                step: step,
                totalSteps: config.steps,
                loss: lossVal,
                avgStepMs: emaStepMs,
                etaSeconds: etaSec,
                message: String(format: "Step %d/%d · loss=%.4f · %.0f ms/step", step, config.steps, lossVal, emaStepMs)
            ))
        }

        // 5. Save lightweight LoRA adapter & zero-overhead merged .safetensors
        onProgress?(MVCLoRAProgress(
            phase: .saving, step: config.steps, totalSteps: config.steps, loss: finalLoss,
            avgStepMs: emaStepMs, etaSeconds: 0, message: "Saving .safetensors weights..."
        ))

        // The base must still be the exact file that was hashed / trained on.
        guard try FileIdentity.of(baseModelURL) == baseIdentity else { throw SafetensorsHeaderError.fileChanged(baseFilename) }
        try FileManager.default.createDirectory(at: outputDirectory, withIntermediateDirectories: true)

        // Adapter and merged file must come from the same parameters.
        let exportParams = useEMA ? emaParams : loraParams
        var adapterURL: URL? = nil
        if config.saveAdapterOnly {
            var adapterTensors: [String: MLXArray] = [
                "meta.lora_rank": MLXArray(Int32(rank)),
                "meta.lora_alpha": MLXArray(config.alpha),
                SafetensorsHeader.sha256TensorKey: SafetensorsHeader.sha256Tensor(baseDigest),
                SafetensorsHeader.baseModelTensorKey: SafetensorsHeader.utf8Tensor(baseFilename),
            ]
            for key in targetKeys {
                adapterTensors["lora.\(key).A"] = exportParams[ndKey(key, "_A")]!.asType(.float16)
                adapterTensors["lora.\(key).B"] = exportParams[ndKey(key, "_B")]!.asType(.float16)
            }
            for key in biasKeys {
                adapterTensors["lora_bias.\(key)"] = exportParams[ndKey(key, "_D")]!.asType(.float16)
            }
            let url = outputDirectory.appendingPathComponent(Self.outputFilenames(stem: stem, rank: rank).adapter)
            try MLX.save(arrays: adapterTensors, metadata: [
                "format": "mvc_v6_lora", "voice": stem,
                SafetensorsHeader.metadataBaseModelKey: baseFilename,
                SafetensorsHeader.metadataBaseSHA256Key: baseSHA256,
            ], url: url)
            adapterURL = url
        }

        var mergedURL: URL? = nil
        if config.saveMerged {
            var mergedTensors = origArrays
            for key in targetKeys {
                guard let origW = origArrays[key] else { continue }
                let a = exportParams[ndKey(key, "_A")]!
                let b = exportParams[ndKey(key, "_B")]!
                let wMerged = (origW.asType(.float32) + matmul(a, b) * scale).asType(origW.dtype)
                mergedTensors[key] = wMerged
            }
            for key in biasKeys {
                guard let origB = origArrays[key] else { continue }
                // Fold the f16-rounded delta (exactly what the adapter stores) so merged == adapter + base.
                let d = exportParams[ndKey(key, "_D")]!.asType(.float16).asType(.float32)
                mergedTensors[key] = (origB.asType(.float32) + d).asType(origB.dtype)
            }
            let url = outputDirectory.appendingPathComponent(Self.outputFilenames(stem: stem, rank: rank).merged)
            try MLX.save(arrays: mergedTensors, metadata: [
                "format": "mvc_v6_vits48", "voice": stem, "lora_rank": "\(rank)",
                SafetensorsHeader.metadataBaseModelKey: baseFilename,
                SafetensorsHeader.metadataBaseSHA256Key: baseSHA256,
            ], url: url)
            mergedURL = url
        }

        let elapsed = CFAbsoluteTimeGetCurrent() - tStart
        onProgress?(MVCLoRAProgress(
            phase: .completed, step: config.steps, totalSteps: config.steps, loss: finalLoss,
            avgStepMs: emaStepMs, etaSeconds: 0,
            message: String(format: "Done in %.1fs (loss %.4f -> %.4f)", elapsed, initialLoss, finalLoss)
        ))

        return MVCLoRATrainingResult(
            mergedURL: mergedURL,
            adapterURL: adapterURL,
            clipCount: clips.count,
            totalAudioSeconds: totalAudioSec,
            estimatedTargetHz: estimatedTargetHz,
            initialLoss: initialLoss,
            finalLoss: finalLoss,
            trainableParamCount: trainableCount,
            elapsedSeconds: elapsed
        )
    }
}
