import Foundation

/// The numbers of V1's own decoder, from src/moonshine_coreml/pytorch/models/v1_decoder.py.
enum V1DecoderShape {
    /// 15 s: the longest recording.
    static let maxSampleCount = 15 * MoonshineModel.sampleRate
    /// The encoder frames of the longest recording. Every clip is padded to this many.
    static let frameCount = 750
    /// The longest transcript is 97 tokens, and its last one is never fed back.
    static let stepCount = 96
    static let layerCount = 6
    static let headCount = 8
    static let headDimension = 40
    /// A row's 40 numbers, then zeros: the Neural Engine needs the state's rows this wide.
    static let paddedRowWidth = 64
    /// Added to an attention score that isn't allowed.
    static let disallowedScore: Float16 = -1e4
}

/// The files scripts/models/export_decoder_tables.py writes: raw float32.
enum V1DecoderTable: String {
    case audioPositions = "audio_positions"
    case rotaryCos = "rotary_cos"
    case rotarySin = "rotary_sin"
    case crossAttentionProjections = "cross_attention_projections"

    static let directoryName = "v1_decoder_tables"

    private var valueCount: Int {
        let channelCount = MoonshineModel.encoderChannelCount
        return switch self {
        case .audioPositions: V1DecoderShape.frameCount * channelCount
        case .rotaryCos, .rotarySin: V1DecoderShape.stepCount * V1DecoderShape.headDimension
        case .crossAttentionProjections: V1DecoderShape.layerCount * 2 * channelCount * channelCount
        }
    }

    /// - Throws: if the file is missing or has another size, as after an export for other shapes.
    func load(from tablesDirectory: URL) throws -> [Float] {
        let url = tablesDirectory.appending(path: "\(rawValue).f32")
        guard let data = try? Data(contentsOf: url) else {
            throw BenchmarkFailure("\(url.lastPathComponent) is missing; run scripts/models/export_decoder_tables.py")
        }
        guard data.count == valueCount * MemoryLayout<Float>.stride else {
            throw BenchmarkFailure("\(url.lastPathComponent) has \(data.count) bytes, "
                + "the app expects \(valueCount) float32 values")
        }
        return [Float](unsafeUninitializedCapacity: valueCount) { buffer, initializedCount in
            initializedCount = data.copyBytes(to: buffer) / MemoryLayout<Float>.stride
        }
    }
}
