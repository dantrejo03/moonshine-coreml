import CoreML

/// V1's own decoder, StatefulDecoder in versions/v1/pytorch.py, in HF generate()'s greedy loop: one token per
/// step, with the self-attention cache in Core ML state.
///
/// Every input but one is made here or by DecoderPreparation. CrossAttentionInput is the cross-attention cache's switch:
/// each setting has its own package, and nothing else differs.
struct StatefulDecoder {
    enum CrossAttentionInput {
        /// Cache off: DecoderPreparation.paddedFrames, projected inside the model on every step.
        case frames(MLMultiArray)
        /// Cache on: CrossAttentionCache's arrays.
        case keysAndValues(keys: MLMultiArray, values: MLMultiArray)

        fileprivate var inputs: [String: MLFeatureValue] {
            switch self {
            case .frames(let frames):
                ["positioned_encoder_frames": MLFeatureValue(multiArray: frames)]
            case .keysAndValues(let keys, let values):
                [
                    "cross_attention_keys": MLFeatureValue(multiArray: keys),
                    "cross_attention_values": MLFeatureValue(multiArray: values),
                ]
            }
        }
    }

    private let model: MLModel
    /// [96, 40] each, float16: a row per token position.
    private let rotaryCos: [Float16]
    private let rotarySin: [Float16]

    init(
        compiledModelURL: URL, configuration: MLModelConfiguration, tablesDirectory: URL, usesCrossAttentionCache: Bool
    ) throws {
        model = try MLModel(contentsOf: compiledModelURL, configuration: configuration)
        rotaryCos = try V1DecoderTable.rotaryCos.load(from: tablesDirectory).map { Float16($0) }
        rotarySin = try V1DecoderTable.rotarySin.load(from: tablesDirectory).map { Float16($0) }
        try model.requireShape([1, 1, 1, V1DecoderShape.stepCount], ofInput: "self_attention_mask")
        try model.requireShape([1, 1, 1, V1DecoderShape.frameCount], ofInput: "cross_attention_mask")
        if usesCrossAttentionCache {
            let shape = [
                V1DecoderShape.layerCount, V1DecoderShape.headCount, V1DecoderShape.frameCount,
                V1DecoderShape.paddedRowWidth,
            ]
            try model.requireShape(shape, ofInput: "cross_attention_keys")
            try model.requireShape(shape, ofInput: "cross_attention_values")
        } else {
            try model.requireShape(
                [1, V1DecoderShape.frameCount, MoonshineModel.encoderChannelCount], ofInput: "positioned_encoder_frames"
            )
        }
    }

    /// - Parameter maxTokenCount: the length cap, start token included, at most 97.
    func decode(
        startingFrom startTokenIds: [Int32], crossAttentionMask: MLMultiArray, crossAttentionInput: CrossAttentionInput,
        maxTokenCount: Int
    ) throws -> GreedyDecoder.Transcript {
        guard maxTokenCount <= V1DecoderShape.stepCount + 1 else {
            throw BenchmarkFailure("a transcript of \(maxTokenCount) tokens; the decoder has \(V1DecoderShape.stepCount) steps")
        }
        // A new state per clip, so nothing is left from the last one.
        let state = model.makeState()
        let stepInputs = try StepInputs(rotaryCos: rotaryCos, rotarySin: rotarySin)
        let inputs = try MLDictionaryFeatureProvider(dictionary: stepInputs.inputs
            .merging(crossAttentionInput.inputs) { _, _ in fatalError("two inputs have the same name") }
            .merging(["cross_attention_mask": MLFeatureValue(multiArray: crossAttentionMask)]) { _, _ in
                fatalError("two inputs have the same name")
            })
        var tokenIds = startTokenIds
        var steps: [DecoderStepTiming] = []
        var logitsLayout = "never returned: the decoder didn't run"
        while tokenIds.count < maxTokenCount {
            let position = tokenIds.count - 1
            let (_, buildingInputsDuration) = PartTimer.measure("decoder inputs", index: position + 1) {
                stepInputs.set(tokenId: tokenIds[position], position: position)
            }
            let (outputs, predictionDuration) = try PartTimer.measure("decoder prediction", index: position + 1) {
                try model.prediction(from: inputs, using: state)
            }
            let (nextTokenId, choosingTokenDuration) = try PartTimer.measure("choosing token", index: position + 1) {
                try GreedyDecoderFast.indexOfHighestScore(in: GreedyDecoderFast.logits(from: outputs))
            }
            if steps.isEmpty {
                // Once per transcription and outside every part, so its cost lands in left over.
                logitsLayout = describeLayout(of: try GreedyDecoderFast.logits(from: outputs))
            }
            steps.append(DecoderStepTiming(
                buildingInputs: buildingInputsDuration, prediction: predictionDuration, choosingToken: choosingTokenDuration
            ))
            tokenIds.append(nextTokenId)
            if nextTokenId == MoonshineModel.endOfTranscriptTokenId {
                break
            }
        }
        return GreedyDecoder.Transcript(tokenIds: tokenIds, steps: steps, logitsLayout: logitsLayout)
    }
}

/// What changes with every step: made once per clip, then updated in place. Positions go up from 0.
private struct StepInputs {
    private let tokenId: MLMultiArray
    private let position: MLMultiArray
    private let rotaryCosRow: MLMultiArray
    private let rotarySinRow: MLMultiArray
    private let selfAttentionMask: MLMultiArray
    private let rotaryCos: [Float16]
    private let rotarySin: [Float16]

    init(rotaryCos: [Float16], rotarySin: [Float16]) throws {
        self.rotaryCos = rotaryCos
        self.rotarySin = rotarySin
        tokenId = try MLMultiArray(shape: [1, 1], dataType: .int32)
        position = try MLMultiArray(shape: [1], dataType: .int32)
        let rowShape = [1, NSNumber(value: V1DecoderShape.headDimension)]
        rotaryCosRow = try MLMultiArray(shape: rowShape, dataType: .float16)
        rotarySinRow = try MLMultiArray(shape: rowShape, dataType: .float16)
        selfAttentionMask = try MLMultiArray(
            shape: [1, 1, 1, NSNumber(value: V1DecoderShape.stepCount)], dataType: .float16
        )
        selfAttentionMask.withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, _ in
            buffer.update(repeating: V1DecoderShape.disallowedScore)
        }
    }

    var inputs: [String: MLFeatureValue] {
        [
            "token_id": MLFeatureValue(multiArray: tokenId),
            "position": MLFeatureValue(multiArray: position),
            "rotary_cos": MLFeatureValue(multiArray: rotaryCosRow),
            "rotary_sin": MLFeatureValue(multiArray: rotarySinRow),
            "self_attention_mask": MLFeatureValue(multiArray: selfAttentionMask),
        ]
    }

    /// The rows this token may look at are those before it, which earlier calls opened, and its own.
    func set(tokenId newTokenId: Int32, position newPosition: Int) {
        tokenId.withUnsafeMutableBufferPointer(ofType: Int32.self) { buffer, _ in buffer[0] = newTokenId }
        position.withUnsafeMutableBufferPointer(ofType: Int32.self) { buffer, _ in buffer[0] = Int32(newPosition) }
        selfAttentionMask.withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, strides in
            buffer[newPosition * strides[3]] = 0
        }
        let width = V1DecoderShape.headDimension
        let row = (newPosition * width)..<((newPosition + 1) * width)
        for (array, table) in [(rotaryCosRow, rotaryCos), (rotarySinRow, rotarySin)] {
            array.withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, _ in
                _ = buffer.update(fromContentsOf: table[row])
            }
        }
    }
}
