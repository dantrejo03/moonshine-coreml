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
    private let pipeline: Pipeline

    /// The packages of a version, and the Swift around them.
    private enum Pipeline {
        /// Baseline and V1 cached: the decoder gets every token so far, and the encoder frames.
        case growingTokenList(encoder: any AudioToEncoderFrames, decoder: GreedyDecoder)
        /// V1 stateful. The cross-attention cache is nil when it is off.
        case oneTokenPerStep(
            encoder: V1CachedEncoder, preparation: DecoderPreparation, crossAttentionCache: CrossAttentionCache?,
            decoder: StatefulDecoder
        )
    }

    /// Loads the packages, the encoder first. A first load after an install includes Core ML compiling each for this
    /// device's Neural Engine, so it takes far longer than later ones.
    /// - Parameter compiledModelsDirectory: where the .mlmodelc packages are: the app bundle's resources.
    init(modelVersion: ModelVersion, compiledModelsDirectory: URL) throws {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        let encoderURL = try ModelVersion.compiledModelURL(named: modelVersion.encoderPackageName, in: compiledModelsDirectory)
        let decoderURL = try ModelVersion.compiledModelURL(named: modelVersion.decoderPackageName, in: compiledModelsDirectory)
        let encoderLoadStart = ContinuousClock.now
        let decoderLoadStart: ContinuousClock.Instant
        switch modelVersion {
        case .baseline, .v1Cached:
            let encoder: any AudioToEncoderFrames = modelVersion == .baseline
                ? try BaselineEncoder(compiledModelURL: encoderURL, configuration: configuration)
                : try V1CachedEncoder(compiledModelURL: encoderURL, configuration: configuration)
            decoderLoadStart = ContinuousClock.now
            pipeline = .growingTokenList(
                encoder: encoder, decoder: try GreedyDecoder(compiledModelURL: decoderURL, configuration: configuration)
            )
        case .v1Stateful, .v1StatefulCrossCache:
            let encoder = try V1CachedEncoder(compiledModelURL: encoderURL, configuration: configuration)
            decoderLoadStart = ContinuousClock.now
            let tablesDirectory = compiledModelsDirectory.appending(path: V1DecoderTable.directoryName)
            let usesCrossAttentionCache = modelVersion == .v1StatefulCrossCache
            pipeline = .oneTokenPerStep(
                encoder: encoder,
                preparation: try DecoderPreparation(tablesDirectory: tablesDirectory),
                crossAttentionCache: usesCrossAttentionCache ? try CrossAttentionCache(tablesDirectory: tablesDirectory) : nil,
                decoder: try StatefulDecoder(
                    compiledModelURL: decoderURL, configuration: configuration, tablesDirectory: tablesDirectory,
                    usesCrossAttentionCache: usesCrossAttentionCache
                )
            )
        }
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
        guard audioSamples.count <= modelVersion.maxSampleCount else {
            throw BenchmarkFailure("audio has \(audioSamples.count) samples; \(modelVersion) takes at most "
                + "\(modelVersion.maxSampleCount) (\(modelVersion.maxSampleCount / MoonshineModel.sampleRate) s)")
        }
        let interval = PartTimer.beginTranscription()
        defer { PartTimer.endTranscription(interval) }

        let transcriptionStart = ContinuousClock.now
        let realEncoderFrameCount = MoonshineModel.countRealEncoderFrames(sampleCount: audioSamples.count)
        let maxTokenCount = MoonshineModel.maxTokenCount(sampleCount: audioSamples.count)
        let parts: [EncodingPartDuration]
        let audioToEncoderFramesEnd: ContinuousClock.Instant
        let transcript: GreedyDecoder.Transcript
        switch pipeline {
        case .growingTokenList(let encoder, let decoder):
            let encoded = try Self.encodeWithFrameMask(audioSamples, realEncoderFrameCount, encoder)
            parts = encoded.parts
            audioToEncoderFramesEnd = ContinuousClock.now
            transcript = try decoder.decode(
                encoderFrames: encoded.encoderFrames, encoderFrameMask: encoded.encoderFrameMask, maxTokenCount: maxTokenCount
            )
        case .oneTokenPerStep(let encoder, let preparation, let crossAttentionCache, let decoder):
            let (encoderFrames, encodingParts) = try encoder.encodeToRows(
                audioSamples, realEncoderFrameCount: realEncoderFrameCount
            )
            let (prepared, crossAttentionInput, preparationParts) = try Self.prepareForDecoder(
                encoderFrames, preparation, crossAttentionCache
            )
            parts = encodingParts + preparationParts
            audioToEncoderFramesEnd = ContinuousClock.now
            transcript = try decoder.decode(
                startingFrom: prepared.tokenIds, crossAttentionMask: prepared.crossAttentionMask,
                crossAttentionInput: crossAttentionInput, maxTokenCount: maxTokenCount
            )
        }
        let transcriptionEnd = ContinuousClock.now

        let transcription = TimedTranscription(
            tokenIds: transcript.tokenIds,
            realEncoderFrameCount: realEncoderFrameCount,
            releaseToText: transcriptionEnd - transcriptionStart,
            audioToEncoderFrames: audioToEncoderFramesEnd - transcriptionStart,
            encodingParts: parts,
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
        guard case .growingTokenList(let encoder, _) = pipeline else {
            throw BenchmarkFailure("\(modelVersion) has no padded encoder frames")
        }
        let realEncoderFrameCount = MoonshineModel.countRealEncoderFrames(sampleCount: audioSamples.count)
        let encoded = try Self.encodeWithFrameMask(audioSamples, realEncoderFrameCount, encoder)
        guard let encoderFrames = encoded.encoderFrames.multiArrayValue else {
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

    private static func encodeWithFrameMask(
        _ audioSamples: [Float], _ realEncoderFrameCount: Int, _ encoder: any AudioToEncoderFrames
    ) throws -> EncodedAudio {
        // Checked here too: a longer clip has more real frames than the mask has room for.
        guard realEncoderFrameCount <= MoonshineModel.encoderFrameCount else {
            throw AudioTooLongError(sampleCount: audioSamples.count)
        }
        let (encoderFrameMask, frameMaskDuration) = try PartTimer.measure(EncodingPart.frameMask.name) {
            try frameMask(realEncoderFrameCount: realEncoderFrameCount)
        }
        let (encoderFrames, parts) = try encoder.encode(
            audioSamples, realEncoderFrameCount: realEncoderFrameCount, encoderFrameMask: encoderFrameMask
        )
        let allParts = [EncodingPartDuration(part: .frameMask, duration: frameMaskDuration)] + parts
        return EncodedAudio(encoderFrames: encoderFrames, encoderFrameMask: encoderFrameMask, parts: allParts)
    }

    /// The decoder's once-per-clip inputs. This is where the cross-attention cache is on or off.
    private static func prepareForDecoder(
        _ encoderFrames: [Float], _ preparation: DecoderPreparation, _ crossAttentionCache: CrossAttentionCache?
    ) throws -> (DecoderPreparation.PreparedInputs, StatefulDecoder.CrossAttentionInput, [EncodingPartDuration]) {
        let (prepared, preparationDuration) = try PartTimer.measure(EncodingPart.decoderPreparation.name) {
            try preparation.prepare(encoderFrames: encoderFrames)
        }
        let preparationPart = EncodingPartDuration(part: .decoderPreparation, duration: preparationDuration)
        guard let crossAttentionCache else {
            let (paddedFrames, paddingDuration) = try PartTimer.measure(EncodingPart.decoderPreparation.name) {
                try DecoderPreparation.paddedFrames(prepared.positionedFrames)
            }
            let paddingPart = EncodingPartDuration(part: .decoderPreparation, duration: paddingDuration)
            return (prepared, .frames(paddedFrames), [preparationPart, paddingPart])
        }
        let (_, cacheDuration) = PartTimer.measure(EncodingPart.crossAttentionCache.name) {
            crossAttentionCache.fill(from: prepared.positionedFrames)
        }
        return (
            prepared,
            .keysAndValues(keys: crossAttentionCache.keys, values: crossAttentionCache.values),
            [preparationPart, EncodingPartDuration(part: .crossAttentionCache, duration: cacheDuration)]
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
