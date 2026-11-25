import CoreML

/// One model version's packages (float16, CPU and Neural Engine): audio to encoder frames, then the decoder's loop.
///
/// An actor, so predictions run off the main thread and the screen stays responsive during a run.
actor Transcriber {
    struct LoadDurations: Sendable {
        let encoder: Duration
        let decoder: Duration
        var total: Duration { encoder + decoder }
    }

    let modelVersion: ModelVersion
    let loadDurations: LoadDurations
    private let encoder: any AudioToEncoderFrames
    private let decoder: GreedyDecoder

    /// Loads the packages, the encoder first. A first load after an install includes Core ML compiling each for this
    /// device's Neural Engine, so it takes far longer than later ones.
    /// - Parameter compiledModelsDirectory: where the .mlmodelc packages are: the app bundle's resources.
    init(modelVersion: ModelVersion, compiledModelsDirectory: URL) throws {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        let encoderURL = try ModelVersion.compiledModelURL(named: modelVersion.encoderPackageName, in: compiledModelsDirectory)
        let decoderURL = try ModelVersion.compiledModelURL(named: modelVersion.decoderPackageName, in: compiledModelsDirectory)
        let encoderLoadStart = ContinuousClock.now
        encoder = switch modelVersion {
        case .baseline: try BaselineEncoder(compiledModelURL: encoderURL, configuration: configuration)
        case .v1Cached: try V1CachedEncoder(compiledModelURL: encoderURL, configuration: configuration)
        }
        let decoderLoadStart = ContinuousClock.now
        decoder = try GreedyDecoder(compiledModelURL: decoderURL, configuration: configuration)
        loadDurations = LoadDurations(
            encoder: decoderLoadStart - encoderLoadStart, decoder: ContinuousClock.now - decoderLoadStart
        )
        self.modelVersion = modelVersion
    }

    /// Audio in memory to final token ids, as after releasing the button. The clock stops as the decoder's loop ends; the
    /// encoder's inputs and outputs are released after that.
    func transcribe(_ audioSamples: [Float]) throws -> TimedTranscription {
        guard !audioSamples.isEmpty else {
            throw BenchmarkFailure("no audio to transcribe")
        }
        let interval = PartTimer.beginTranscription()
        defer { PartTimer.endTranscription(interval) }

        let transcriptionStart = ContinuousClock.now
        let (encoded, realEncoderFrameCount) = try encodeWithFrameMask(audioSamples)
        let audioToEncoderFramesEnd = ContinuousClock.now
        let transcript = try decoder.decode(
            encoderFrames: encoded.encoderFrames,
            encoderFrameMask: encoded.encoderFrameMask,
            maxTokenCount: MoonshineModel.maxTokenCount(sampleCount: audioSamples.count)
        )
        let transcriptionEnd = ContinuousClock.now

        let transcription = TimedTranscription(
            tokenIds: transcript.tokenIds,
            realEncoderFrameCount: realEncoderFrameCount,
            releaseToText: transcriptionEnd - transcriptionStart,
            audioToEncoderFrames: audioToEncoderFramesEnd - transcriptionStart,
            encodingParts: encoded.parts,
            decoderSteps: transcript.steps,
            logitsLayout: transcript.logitsLayout
        )
        guard transcription.encodingLeftOver >= .zero, transcription.decodingLeftOver >= .zero else {
            throw BenchmarkFailure("the parts add up to more than the whole, so one of them is counted twice")
        }
        return transcription
    }

    /// The encoder side alone, for the tests: float32, 1,750 rows of 320, what the decoder gets.
    func encodeForTest(_ audioSamples: [Float]) throws -> [Float] {
        guard let encoderFrames = try encodeWithFrameMask(audioSamples).encoded.encoderFrames.multiArrayValue else {
            throw BenchmarkFailure("the encoder frames aren't an array")
        }
        let strides = encoderFrames.strides.map(\.intValue)
        return encoderFrames.withUnsafeBufferPointer(ofType: Float.self) { buffer in
            (0..<MoonshineModel.encoderFrameCount).flatMap { frame in
                (0..<MoonshineModel.encoderChannelCount).map { channel in
                    buffer[frame * strides[1] + channel * strides[2]]
                }
            }
        }
    }

    private struct EncodedAudio {
        let encoderFrames: MLFeatureValue
        let encoderFrameMask: MLFeatureValue
        let parts: [EncodingPartDuration]
    }

    private func encodeWithFrameMask(_ audioSamples: [Float]) throws -> (encoded: EncodedAudio, realEncoderFrameCount: Int) {
        let realEncoderFrameCount = MoonshineModel.countRealEncoderFrames(sampleCount: audioSamples.count)
        // Checked here too: a longer clip has more real frames than the mask has room for.
        guard realEncoderFrameCount <= MoonshineModel.encoderFrameCount else {
            throw AudioTooLongError(sampleCount: audioSamples.count)
        }
        let (encoderFrameMask, frameMaskDuration) = try PartTimer.measure(EncodingPart.frameMask.name) {
            try Self.frameMask(realEncoderFrameCount: realEncoderFrameCount)
        }
        let (encoderFrames, parts) = try encoder.encode(
            audioSamples, realEncoderFrameCount: realEncoderFrameCount, encoderFrameMask: encoderFrameMask
        )
        let allParts = [EncodingPartDuration(part: .frameMask, duration: frameMaskDuration)] + parts
        return (
            EncodedAudio(encoderFrames: encoderFrames, encoderFrameMask: encoderFrameMask, parts: allParts),
            realEncoderFrameCount
        )
    }

    /// int32 [1, 1750]: 1 for each real encoder frame, 0 after.
    private static func frameMask(realEncoderFrameCount: Int) throws -> MLFeatureValue {
        let frameMask = try MLMultiArray(shape: [1, NSNumber(value: MoonshineModel.encoderFrameCount)], dataType: .int32)
        frameMask.withUnsafeMutableBufferPointer(ofType: Int32.self) { buffer, _ in
            buffer.update(repeating: 0)
            buffer[..<realEncoderFrameCount].update(repeating: 1)
        }
        return MLFeatureValue(multiArray: frameMask)
    }
}
