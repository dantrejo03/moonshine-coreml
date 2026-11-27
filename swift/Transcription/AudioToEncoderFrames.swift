import CoreML

/// Turns a clip into what the decoder takes: the encoder's frames as float32 [1, 1750, 320], one row per 20 ms, with
/// anything after the clip's real frames ignored through the frame mask.
///
/// Each version has its own (BaselineEncoder, V1CachedEncoder). What they share is the frame mask, made by Transcriber.
protocol AudioToEncoderFrames {
    /// Encodes one clip, of at most 35 s.
    /// - Parameters:
    ///   - realEncoderFrameCount: countRealEncoderFrames(sampleCount:) of the clip.
    ///   - encoderFrameMask: int32 [1, 1750], 1 for each real frame.
    /// - Returns: the encoder frames, and how long each part took, in the order they ran.
    func encode(
        _ audioSamples: [Float], realEncoderFrameCount: Int, encoderFrameMask: MLFeatureValue
    ) throws -> (encoderFrames: MLFeatureValue, parts: [EncodingPartDuration])
}

/// The numbers of the model, from src/moonshine_coreml/hugging_face_model.py and versions/baseline/pytorch.py.
enum MoonshineModel {
    static let sampleRate = 16_000
    static let samplesPerFrame = 80
    static let encoderFrameCount = 1_750
    static let encoderChannelCount = 320
    /// The frame mask, the audio and the decoder's own frames are in this many samples: 35 s.
    static let fixedAudioSampleCount = encoderFrameCount * 4 * samplesPerFrame
    static let startOfTranscriptTokenId: Int32 = 1
    static let endOfTranscriptTokenId: Int32 = 2
    static let maxTokensPerSecondOfAudio = 6.5

    /// How many encoder frames HF makes from a clip of this many samples: rounded up to whole 5 ms frames, then halved
    /// twice (rounding up) by the embedder's two stride-2 convolutions. count_real_encoder_frames in
    /// versions/baseline/pytorch.py.
    static func countRealEncoderFrames(sampleCount: Int) -> Int {
        let audioFrameCount = (sampleCount + samplesPerFrame - 1) / samplesPerFrame
        let halvedOnce = (audioFrameCount - 1) / 2 + 1
        return (halvedOnce - 1) / 2 + 1
    }

    static func maxTokenCount(sampleCount: Int) -> Int {
        Int(Double(sampleCount) / Double(sampleRate) * maxTokensPerSecondOfAudio)
    }
}

extension MLModel {
    /// The fixed shape of an input or an output, checked against what the code expects, so a package converted with other
    /// sizes fails when it is loaded and not in the middle of a run.
    func requireShape(_ expectedShape: [Int], ofInput name: String) throws {
        try requireShape(expectedShape, name: name, description: modelDescription.inputDescriptionsByName[name])
    }

    func requireShape(_ expectedShape: [Int], ofOutput name: String) throws {
        try requireShape(expectedShape, name: name, description: modelDescription.outputDescriptionsByName[name])
    }

    private func requireShape(_ expectedShape: [Int], name: String, description: MLFeatureDescription?) throws {
        let shape = description?.multiArrayConstraint?.shape.map(\.intValue)
        guard shape == expectedShape else {
            throw BenchmarkFailure("\(name) is \(shape.map(String.init(describing:)) ?? "missing") in the package, "
                + "the app expects \(expectedShape)")
        }
    }
}

/// How Core ML handed back an array: data type, shape, and strides, which show whether its rows are padded.
func describeLayout(of array: MLMultiArray) -> String {
    let dataTypeName = switch array.dataType {
    case .float32: "float32"
    case .float16: "float16"
    default: "data type \(array.dataType.rawValue)"
    }
    return "\(dataTypeName), shape \(array.shape.map(\.intValue)), strides \(array.strides.map(\.intValue))"
}
