import CoreML

/// BaselineEncoder's package: the audio padded to 35 s and the frame mask in, encoder frames out, in one call. The decoder
/// gets its output as it is.
struct BaselineEncoder: AudioToEncoderFrames {
    private let model: MLModel

    init(compiledModelURL: URL, configuration: MLModelConfiguration) throws {
        model = try MLModel(contentsOf: compiledModelURL, configuration: configuration)
        try model.requireShape([1, MoonshineModel.fixedAudioSampleCount], ofInput: "audio_samples")
        try model.requireShape([1, MoonshineModel.encoderFrameCount], ofInput: "encoder_frame_mask")
        try model.requireShape(
            [1, MoonshineModel.encoderFrameCount, MoonshineModel.encoderChannelCount], ofOutput: "encoder_frames"
        )
    }

    func encode(
        _ audioSamples: [Float], realEncoderFrameCount: Int, encoderFrameMask: MLFeatureValue
    ) throws -> (encoderFrames: MLFeatureValue, parts: [EncodingPartDuration]) {
        guard audioSamples.count <= MoonshineModel.fixedAudioSampleCount else {
            throw AudioTooLongError(sampleCount: audioSamples.count)
        }
        let (audioInput, paddingDuration) = try PartTimer.measure(EncodingPart.paddingAudio.name) {
            let audioInput = try MLMultiArray(
                shape: [1, NSNumber(value: MoonshineModel.fixedAudioSampleCount)], dataType: .float32
            )
            audioInput.withUnsafeMutableBufferPointer(ofType: Float.self) { buffer, _ in
                buffer.update(repeating: 0)
                _ = buffer.update(fromContentsOf: audioSamples)
            }
            return audioInput
        }
        let (encoderInputs, inputsDuration) = try PartTimer.measure(EncodingPart.encoderInputs.name) {
            try MLDictionaryFeatureProvider(dictionary: [
                "audio_samples": MLFeatureValue(multiArray: audioInput),
                "encoder_frame_mask": encoderFrameMask,
            ])
        }
        let (encoderOutputs, predictionDuration) = try PartTimer.measure(EncodingPart.encoderPrediction.name) {
            try model.prediction(from: encoderInputs)
        }
        guard let encoderFrames = encoderOutputs.featureValue(for: "encoder_frames") else {
            throw BenchmarkFailure("the encoder returned no encoder_frames")
        }
        return (encoderFrames, [
            EncodingPartDuration(part: .paddingAudio, duration: paddingDuration),
            EncodingPartDuration(part: .encoderInputs, duration: inputsDuration),
            EncodingPartDuration(part: .encoderPrediction, duration: predictionDuration),
        ])
    }
}
