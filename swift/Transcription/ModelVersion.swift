import Foundation

/// The model versions the app can run, each a pair of float16 packages from models/. A new version gets a case here and,
/// if its encoder differs, its own AudioToEncoderFrames.
enum ModelVersion: String, CaseIterable, Sendable, CustomStringConvertible {
    /// BaselineEncoder and BaselineDecoder: the encoder takes 35 s in one call.
    case baseline
    /// Encoder4Cached_V1, with its embedder and reformatting on the CPU, then Decoder_V1, which is still BaselineDecoder.
    case v1Cached

    var description: String {
        switch self {
        case .baseline: "baseline"
        case .v1Cached: "V1 cached"
        }
    }

    var encoderPackageName: String {
        switch self {
        case .baseline: "encoder_float16"
        case .v1Cached: "v1_encoder4_cached_float16"
        }
    }

    var decoderPackageName: String {
        switch self {
        case .baseline: "decoder_float16"
        case .v1Cached: "v1_decoder_float16"
        }
    }

    var packageNames: [String] { [encoderPackageName, decoderPackageName] }

    /// Where Xcode puts the compiled packages: the app bundle's resources.
    static func compiledModelURL(named name: String, in directory: URL) throws -> URL {
        let url = directory.appending(path: "\(name).mlmodelc")
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw BenchmarkFailure("\(name).mlmodelc is missing; run scripts/convert_baseline.py or "
                + "scripts/models/convert_model.py --model v1, then rebuild")
        }
        return url
    }
}
