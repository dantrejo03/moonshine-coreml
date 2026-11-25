import CoreML

/// The decoder's package with HF generate()'s greedy loop: each step, the decoder scores the next token given every token
/// so far, and the highest score is appended, until the end token or the length cap (start token included). No cache:
/// BaselineDecoder and Decoder_V1 recompute everything on every step.
struct GreedyDecoder {
    struct Transcript {
        let tokenIds: [Int32]
        let steps: [DecoderStepTiming]
        /// The first step's logits, as describeLayout(of:) describes them.
        let logitsLayout: String
    }

    private let model: MLModel

    init(compiledModelURL: URL, configuration: MLModelConfiguration) throws {
        model = try MLModel(contentsOf: compiledModelURL, configuration: configuration)
        try model.requireShape(
            [1, MoonshineModel.encoderFrameCount, MoonshineModel.encoderChannelCount], ofInput: "encoder_frames"
        )
        try model.requireShape([1, MoonshineModel.encoderFrameCount], ofInput: "encoder_frame_mask")
    }

    func decode(encoderFrames: MLFeatureValue, encoderFrameMask: MLFeatureValue, maxTokenCount: Int) throws -> Transcript {
        let fixedInputs = ["encoder_frames": encoderFrames, "encoder_frame_mask": encoderFrameMask]
        var tokenIds = [MoonshineModel.startOfTranscriptTokenId]
        var steps: [DecoderStepTiming] = []
        var logitsLayout = "never returned: the decoder didn't run"
        while tokenIds.count < maxTokenCount {
            let stepNumber = steps.count + 1
            let (inputs, buildingInputsDuration) = try PartTimer.measure("decoder inputs", index: stepNumber) {
                let tokenIdsInput = try MLMultiArray(shape: [1, NSNumber(value: tokenIds.count)], dataType: .int32)
                tokenIdsInput.withUnsafeMutableBufferPointer(ofType: Int32.self) { buffer, _ in
                    _ = buffer.update(fromContentsOf: tokenIds)
                }
                var inputs = fixedInputs
                inputs["token_ids"] = MLFeatureValue(multiArray: tokenIdsInput)
                return try MLDictionaryFeatureProvider(dictionary: inputs)
            }
            let (outputs, predictionDuration) = try PartTimer.measure("decoder prediction", index: stepNumber) {
                try model.prediction(from: inputs)
            }
            let (nextTokenId, choosingTokenDuration) = try PartTimer.measure("choosing token", index: stepNumber) {
                try Self.indexOfHighestScore(in: Self.logits(from: outputs))
            }
            if steps.isEmpty {
                // Once per transcription and outside every part, so its cost lands in left over.
                logitsLayout = describeLayout(of: try Self.logits(from: outputs))
            }
            steps.append(DecoderStepTiming(
                buildingInputs: buildingInputsDuration, prediction: predictionDuration, choosingToken: choosingTokenDuration
            ))
            tokenIds.append(nextTokenId)
            if nextTokenId == MoonshineModel.endOfTranscriptTokenId {
                break
            }
        }
        return Transcript(tokenIds: tokenIds, steps: steps, logitsLayout: logitsLayout)
    }

    private static func logits(from outputs: MLFeatureProvider) throws -> MLMultiArray {
        guard let logits = outputs.featureValue(for: "logits")?.multiArrayValue, logits.dataType == .float32 else {
            throw BenchmarkFailure("the decoder returned no float32 logits")
        }
        return logits
    }

    /// The first of equal highest scores, as torch.argmax and numpy.argmax pick.
    private static func indexOfHighestScore(in logits: MLMultiArray) throws -> Int32 {
        try logits.withUnsafeBufferPointer(ofType: Float.self) { scores in
            guard scores.count == logits.count, !scores.isEmpty else {
                throw BenchmarkFailure("logits have \(scores.count) stored values for \(logits.count) scores")
            }
            var bestIndex = 0
            var bestScore = scores[0]
            for index in 1..<scores.count where scores[index] > bestScore {
                bestIndex = index
                bestScore = scores[index]
            }
            return Int32(bestIndex)
        }
    }
}
