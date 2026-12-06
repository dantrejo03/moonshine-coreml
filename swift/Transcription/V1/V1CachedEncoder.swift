import CoreML

/// CachedChunkEncoder's package, with the CPU steps before and after it: encode_with_cache in
/// versions/v1/pytorch.py.
///
/// The audio becomes 5 ms frames (EmbedderAccelerate), in the encoder's layout (AudioFrameReformatter). Then the encoder
/// takes it 256 encoder frames at a time and hands each chunk's state to the next. The frames it keeps are copied, as
/// float32 rows, into the array Decoder takes (encode), or a plain one without padding, for V1's own decoder
/// (encodeToRows).
struct V1CachedEncoder: AudioToEncoderFrames {
    /// One call's chunk: 256 encoder frames from firstFrame, of which the first keptFrameCount are kept.
    struct Chunk: Equatable {
        let firstFrame: Int
        let keptFrameCount: Int
    }

    private static let chunkFrameCount = 256
    /// A chunk's last frames can't see all 4 frames ahead that each of the 4 lookahead layers looks, so they are wrong.
    private static let lookaheadFrameCount = 16
    private static let pastFrameCount = 16
    private static let audioFramesPerEncoderFrame = 4
    /// Added to an attention score that isn't allowed, as in make_key_mask.
    private static let disallowedScore: Float16 = -1e4
    private static let stateInputNames = ["first_convolution_inputs", "second_convolution_inputs", "past_keys", "past_values"]

    private let model: MLModel
    private let audioFramesPerChunk: Int
    private let emptyState: [MLFeatureValue]

    init(compiledModelURL: URL, configuration: MLModelConfiguration) throws {
        let model = try MLModel(contentsOf: compiledModelURL, configuration: configuration)
        self.model = model
        audioFramesPerChunk = Self.chunkFrameCount * Self.audioFramesPerEncoderFrame
        let samplesPerFrame = MoonshineModel.samplesPerFrame
        try model.requireShape([1, samplesPerFrame, 1, audioFramesPerChunk], ofInput: "channels_first_audio_frames")
        try model.requireShape([1, Self.pastFrameCount + Self.chunkFrameCount, 1, 1], ofInput: "key_mask")
        try model.requireShape(
            [1, MoonshineModel.encoderChannelCount, 1, Self.chunkFrameCount], ofOutput: "encoder_frames"
        )
        // The convolutions' zeros are HF's padding. The keys and values are hidden by the key mask, so any would do.
        // make_first_state in pytorch_support.py.
        emptyState = try Self.stateInputNames.map { name in
            guard let constraint = model.modelDescription.inputDescriptionsByName[name]?.multiArrayConstraint,
                  constraint.dataType == .float16 else {
                throw BenchmarkFailure("the encoder has no float16 \(name) input")
            }
            let array = try MLMultiArray(shape: constraint.shape, dataType: .float16)
            array.withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, _ in buffer.update(repeating: 0) }
            return MLFeatureValue(multiArray: array)
        }
    }

    /// The calls that cover a clip of realEncoderFrameCount frames. Each but the last keeps all but its lookahead frames
    /// and the next starts where they end; the last keeps the rest.
    static func plan(realEncoderFrameCount: Int) -> [Chunk] {
        precondition(realEncoderFrameCount >= 1, "a clip has at least 1 encoder frame")
        var chunks: [Chunk] = []
        var firstFrame = 0
        while firstFrame < realEncoderFrameCount {
            let endOfChunk = firstFrame + chunkFrameCount
            let isLast = endOfChunk >= realEncoderFrameCount
            let keptFrameCount = isLast ? realEncoderFrameCount - firstFrame : chunkFrameCount - lookaheadFrameCount
            chunks.append(Chunk(firstFrame: firstFrame, keptFrameCount: keptFrameCount))
            firstFrame += keptFrameCount
        }
        return chunks
    }

    func encode(
        _ audioSamples: [Float], realEncoderFrameCount: Int, encoderFrameMask: MLFeatureValue
    ) throws -> (encoderFrames: MLFeatureValue, parts: [EncodingPartDuration]) {
        // Zero after the clip's last real frame, as TranscriberV1OverlappingChunks gives the decoder.
        let encoderFrames = try MLMultiArray(
            shape: [1, NSNumber(value: MoonshineModel.encoderFrameCount), NSNumber(value: MoonshineModel.encoderChannelCount)],
            dataType: .float32
        )
        let (_, zeroingDuration) = PartTimer.measure(EncodingPart.joiningFrames.name) {
            encoderFrames.withUnsafeMutableBufferPointer(ofType: Float.self) { buffer, _ in
                buffer.update(repeating: 0)
            }
        }
        let chunkParts = try encodeChunks(of: audioSamples, realEncoderFrameCount: realEncoderFrameCount) { chunk, chunkFrames in
            encoderFrames.withUnsafeMutableBufferPointer(ofType: Float.self) { buffer, strides in
                Self.copy(chunk, from: chunkFrames, into: buffer, rowStride: strides[1], channelStride: strides[2])
            }
        }
        let zeroingPart = EncodingPartDuration(part: .joiningFrames, duration: zeroingDuration)
        return (MLFeatureValue(multiArray: encoderFrames), [zeroingPart] + chunkParts)
    }

    /// The clip's real frames and no padding, 320 values each, one frame after another.
    func encodeToRows(
        _ audioSamples: [Float], realEncoderFrameCount: Int
    ) throws -> (encoderFrames: [Float], parts: [EncodingPartDuration]) {
        let channelCount = MoonshineModel.encoderChannelCount
        var (encoderFrames, allocationDuration) = PartTimer.measure(EncodingPart.joiningFrames.name) {
            [Float](repeating: 0, count: realEncoderFrameCount * channelCount)
        }
        let chunkParts = try encodeChunks(of: audioSamples, realEncoderFrameCount: realEncoderFrameCount) { chunk, chunkFrames in
            encoderFrames.withUnsafeMutableBufferPointer { buffer in
                Self.copy(chunk, from: chunkFrames, into: buffer, rowStride: channelCount, channelStride: 1)
            }
        }
        let allocationPart = EncodingPartDuration(part: .joiningFrames, duration: allocationDuration)
        return (encoderFrames, [allocationPart] + chunkParts)
    }

    /// Embeds and reformats the clip, then runs the encoder on each chunk and gives keepFrames its output.
    private func encodeChunks(
        of audioSamples: [Float], realEncoderFrameCount: Int, keepFrames: (Chunk, MLMultiArray) -> Void
    ) throws -> [EncodingPartDuration] {
        let (audioFrames, embedderDuration) = try PartTimer.measure(EncodingPart.embedder.name) {
            try EmbedderAccelerate.normalizedAudioFrames(from: audioSamples)
        }
        let (channelsFirstFrames, reformattingDuration) = PartTimer.measure(EncodingPart.reformatting.name) {
            AudioFrameReformatter.channelsFirstFloat16Frames(from: audioFrames)
        }
        var parts = [
            EncodingPartDuration(part: .embedder, duration: embedderDuration),
            EncodingPartDuration(part: .reformatting, duration: reformattingDuration),
        ]
        var state = emptyState
        for (chunkIndex, chunk) in Self.plan(realEncoderFrameCount: realEncoderFrameCount).enumerated() {
            let (encoderInputs, inputsDuration) = try PartTimer.measure(EncodingPart.encoderInputs.name, index: chunkIndex + 1) {
                var inputs = Dictionary(uniqueKeysWithValues: zip(Self.stateInputNames, state))
                inputs["channels_first_audio_frames"] = try Self.audioChunk(
                    from: channelsFirstFrames, firstFrame: chunk.firstFrame, frameCount: audioFramesPerChunk
                )
                inputs["key_mask"] = try Self.keyMask(
                    remainingFrameCount: realEncoderFrameCount - chunk.firstFrame, isFirst: chunkIndex == 0
                )
                return try MLDictionaryFeatureProvider(dictionary: inputs)
            }
            let (outputs, predictionDuration) = try PartTimer.measure(EncodingPart.encoderPrediction.name, index: chunkIndex + 1) {
                try model.prediction(from: encoderInputs)
            }
            let (_, joiningDuration) = try PartTimer.measure(EncodingPart.joiningFrames.name, index: chunkIndex + 1) {
                guard let chunkFrames = outputs.featureValue(for: "encoder_frames")?.multiArrayValue,
                      chunkFrames.dataType == .float16 else {
                    throw BenchmarkFailure("the encoder returned no float16 encoder_frames")
                }
                keepFrames(chunk, chunkFrames)
                state = try Self.stateInputNames.map { name in
                    guard let value = outputs.featureValue(for: "new_\(name)") else {
                        throw BenchmarkFailure("the encoder returned no new_\(name)")
                    }
                    return value
                }
            }
            parts.append(EncodingPartDuration(part: .encoderInputs, duration: inputsDuration))
            parts.append(EncodingPartDuration(part: .encoderPrediction, duration: predictionDuration))
            parts.append(EncodingPartDuration(part: .joiningFrames, duration: joiningDuration))
        }
        return parts
    }

    /// The chunk's 5 ms frames, zero-padded past the end: float16 [1, 80, 1, 1024]. Rows are one per sample position,
    /// as AudioFrameReformatter makes them. take_audio_frames in pytorch_support.py.
    private static func audioChunk(
        from channelsFirstFrames: [Float16], firstFrame: Int, frameCount: Int
    ) throws -> MLFeatureValue {
        let channelCount = MoonshineModel.samplesPerFrame
        let totalFrameCount = EmbedderAccelerate.frameCount
        let firstAudioFrame = firstFrame * audioFramesPerEncoderFrame
        let copiedFrameCount = max(0, min(frameCount, totalFrameCount - firstAudioFrame))
        let chunk = try MLMultiArray(shape: [1, NSNumber(value: channelCount), 1, NSNumber(value: frameCount)], dataType: .float16)
        chunk.withUnsafeMutableBufferPointer(ofType: Float16.self) { destination, strides in
            destination.update(repeating: 0)
            channelsFirstFrames.withUnsafeBufferPointer { source in
                for channel in 0..<channelCount {
                    let sourceStart = channel * totalFrameCount + firstAudioFrame
                    let destinationStart = channel * strides[1]
                    for frame in 0..<copiedFrameCount {
                        destination[destinationStart + frame * strides[3]] = source[sourceStart + frame]
                    }
                }
            }
        }
        return MLFeatureValue(multiArray: chunk)
    }

    /// float16 [1, 16 + 256, 1, 1]: 0 for each frame a query may look at, disallowedScore for padding. The 16 past frames
    /// are empty in the first chunk. make_key_mask and encode_with_cache in versions/v1/.
    private static func keyMask(remainingFrameCount: Int, isFirst: Bool) throws -> MLFeatureValue {
        let keyMask = try MLMultiArray(
            shape: [1, NSNumber(value: pastFrameCount + chunkFrameCount), 1, 1], dataType: .float16
        )
        keyMask.withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, strides in
            let keyStride = strides[1]
            for past in 0..<pastFrameCount {
                buffer[past * keyStride] = isFirst ? disallowedScore : 0
            }
            for frame in 0..<chunkFrameCount {
                buffer[(pastFrameCount + frame) * keyStride] = frame < remainingFrameCount ? 0 : disallowedScore
            }
        }
        return MLFeatureValue(multiArray: keyMask)
    }

    /// Copies the kept frames from a chunk's output, float16 [1, 320, 1, 256], into float32 rows of 320, one per frame of
    /// the clip. Both are read and written through their strides, since Core ML may pad rows.
    private static func copy(
        _ chunk: Chunk, from chunkFrames: MLMultiArray,
        into destination: UnsafeMutableBufferPointer<Float>, rowStride: Int, channelStride: Int
    ) {
        chunkFrames.withUnsafeBufferPointer(ofType: Float16.self) { source in
            let sourceStrides = chunkFrames.strides.map(\.intValue)
            for frame in 0..<chunk.keptFrameCount {
                let destinationRow = (chunk.firstFrame + frame) * rowStride
                for channel in 0..<MoonshineModel.encoderChannelCount {
                    destination[destinationRow + channel * channelStride] =
                        Float(source[channel * sourceStrides[1] + frame * sourceStrides[3]])
                }
            }
        }
    }
}
