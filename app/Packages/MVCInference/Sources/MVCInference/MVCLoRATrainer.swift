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

    public init() {}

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
    let resolutions: [RealSTFTResolution]

    init() {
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
    public static func selectLoRATargetKeys(from weights: [String: MLXArray]) -> [String] {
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
            if isFront || isFlow || isDec {
                keys.append(k)
            }
        }
        return keys.sorted()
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
        guard !audioFiles.isEmpty else {
            throw NSError(domain: "MVCInference", code: 30, userInfo: [NSLocalizedDescriptionKey: "No audio files provided for LoRA training"])
        }

        onProgress?(MVCLoRAProgress(
            phase: .scanning, step: 0, totalSteps: config.steps, loss: 0,
            avgStepMs: 0, etaSeconds: 0, message: "Loading frontends & base MVC v6 weights..."
        ))

        let mel = CausalLogMelMLX()
        let content = try ContentStudentMLX(safetensorsURL: contentURL)
        let rmvpe = try RMVPEStudentMLX(safetensorsURL: rmvpeURL)
        let v6 = try MVCV6Vits48MLX(safetensorsURL: baseModelURL, voiceName: "base")

        let origArrays = try MLX.loadArrays(url: baseModelURL)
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
        let targetKeys = Self.selectLoRATargetKeys(from: baseFP32)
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
        eval(Array(loraParams.values) + Array(adamM.values) + Array(adamV.values))

        // 3. Build valueAndGrad over LoRA NestedDictionary
        let mrStft = MultiResSTFTLoss()
        let vg = valueAndGrad { (params: NestedDictionary<String, MLXArray>, batch: LoRABatch) -> [MLXArray] in
            var pEff = baseFP32
            for key in targetKeys {
                let a = params[unwrapping: ndKey(key, "_A")]!
                let b = params[unwrapping: ndKey(key, "_B")]!
                pEff[key] = pEff[key]! + matmul(a, b) * scale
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

        for step in 1...config.steps {
            if isCancelled() {
                onProgress?(MVCLoRAProgress(
                    phase: .cancelled, step: step, totalSteps: config.steps, loss: finalLoss,
                    avgStepMs: emaStepMs, etaSeconds: 0, message: "Cancelled at step \(step)"
                ))
                throw CancellationError()
            }

            let stepT0 = CFAbsoluteTimeGetCurrent()
            let clipIdx = Int(nextUniform() * Double(clips.count)) % clips.count
            let clip = clips[clipIdx]
            let cropT = min(config.cropFrames, clip.frames)
            let maxStart = max(0, clip.frames - cropT)
            let startF = maxStart > 0 ? (Int(nextUniform() * Double(maxStart + 1)) % (maxStart + 1)) : 0

            let phSlice = Array(clip.ph[(startF * MVCConstants.contentDim)..<((startF + cropT) * MVCConstants.contentDim)])
            let f0Slice = Array(clip.f0[startF..<(startF + cropT)])
            let uvSlice = Array(clip.uv[startF..<(startF + cropT)])
            let gtSlice = Array(clip.wav48[(startF * MVCConstants.outHop)..<((startF + cropT) * MVCConstants.outHop)])

            let f0r = MVCV6Vits48MLX.rvcF0(f0: f0Slice, uv: uvSlice)
            let pitch = MVCV6Vits48MLX.f0ToCoarse(f0r)
            let zn = v6.makeLatentNoise(T: cropT, seedOffset: step)
            let har = v6.makeHarSourceTorchlike(f0r, seedOffset: step)

            let batch = LoRABatch(
                ph: MLXArray(phSlice, [1, cropT, MVCConstants.contentDim]),
                pitch: MLXArray(pitch, [1, cropT]),
                zn: MLXArray(zn, [1, cropT, MVCV6Vits48MLX.inter]),
                har: MLXArray(har, [1, cropT * MVCConstants.outHop]),
                gt48: MLXArray(gtSlice, [1, cropT * MVCConstants.outHop])
            )

            let paramND = NestedDictionary(values: loraParams.mapValues { NestedItem<String, MLXArray>.value($0) })
            let (losses, gradsND) = vg(paramND, batch)
            let lossArr = losses[0]

            // Global gradient L2 norm for clipping
            var sqNorm = MLXArray(Float(0.0))
            var gradsDict: [String: MLXArray] = Dictionary(minimumCapacity: flatParamNames.count)
            for name in flatParamNames {
                if let g = gradsND[unwrapping: name] {
                    gradsDict[name] = g
                    sqNorm = sqNorm + (g * g).sum()
                }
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
            toEval.reserveCapacity(1 + flatParamNames.count * 3)

            for name in flatParamNames {
                guard let gRaw = gradsDict[name], let w = loraParams[name],
                      let mPrev = adamM[name], let vPrev = adamV[name] else { continue }
                let g = gRaw * clipCoeff
                let mNew = mPrev * beta1 + g * (1.0 - beta1)
                let vNew = vPrev * beta2 + (g * g) * (1.0 - beta2)
                let mHat = mNew / bc1
                let vHat = vNew / bc2
                let wNew = w * (1.0 - lr * config.weightDecay) - (mHat / (MLX.sqrt(vHat) + eps)) * lr
                loraParams[name] = wNew
                adamM[name] = mNew
                adamV[name] = vNew
                toEval.append(wNew)
                toEval.append(mNew)
                toEval.append(vNew)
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

        try FileManager.default.createDirectory(at: outputDirectory, withIntermediateDirectories: true)
        let safeKey = voiceName
            .lowercased()
            .replacingOccurrences(of: " ", with: "_")
            .filter { $0.isLetter || $0.isNumber || $0 == "_" || $0 == "-" }
        let stem = safeKey.isEmpty ? "custom_voice" : safeKey

        var adapterURL: URL? = nil
        if config.saveAdapterOnly {
            var adapterTensors: [String: MLXArray] = [
                "meta.lora_rank": MLXArray(Int32(rank)),
                "meta.lora_alpha": MLXArray(config.alpha),
            ]
            for key in targetKeys {
                adapterTensors["lora.\(key).A"] = loraParams[ndKey(key, "_A")]!.asType(.float16)
                adapterTensors["lora.\(key).B"] = loraParams[ndKey(key, "_B")]!.asType(.float16)
            }
            let url = outputDirectory.appendingPathComponent("mvc_v6_\(stem)_lora_r\(rank).safetensors")
            try MLX.save(arrays: adapterTensors, metadata: ["format": "mvc_v6_lora", "voice": stem], url: url)
            adapterURL = url
        }

        var mergedURL: URL? = nil
        if config.saveMerged {
            var mergedTensors = origArrays
            for key in targetKeys {
                guard let origW = origArrays[key] else { continue }
                let a = loraParams[ndKey(key, "_A")]!
                let b = loraParams[ndKey(key, "_B")]!
                let wMerged = (origW.asType(.float32) + matmul(a, b) * scale).asType(origW.dtype)
                mergedTensors[key] = wMerged
            }
            let url = outputDirectory.appendingPathComponent("mvc_v6_\(stem)_48k.safetensors")
            try MLX.save(arrays: mergedTensors, metadata: ["format": "mvc_v6_vits48", "voice": stem, "lora_rank": "\(rank)"], url: url)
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
