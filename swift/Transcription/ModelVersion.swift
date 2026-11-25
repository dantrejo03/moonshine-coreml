import Foundation

/// The model versions, each a pair of float16 packages from models/. A new version gets a case here, a target and scheme
/// that bundle its packages and, if its encoder differs, its own AudioToEncoderFrames.
enum ModelVersion: String, CaseIterable, Sendable, CustomStringConvertible {
    /// BaselineEncoder and BaselineDecoder: the encoder takes 35 s in one call.
    case baseline
    /// Encoder4Cached_V1, with its embedder and reformatting on the CPU, then Decoder_V1, which is still BaselineDecoder.
    case v1Cached
    /// The same encoder, then StatefulDecoder_V1: one token per step, with the cross-attention cache off.
    case v1Stateful
    /// The same with the cross-attention cache on.
    case v1StatefulCrossCache

    var description: String {
        switch self {
        case .baseline: "baseline"
        case .v1Cached: "V1 cached"
        case .v1Stateful: "V1 stateful"
        case .v1StatefulCrossCache: "V1 stateful, cross cache"
        }
    }

    var encoderPackageName: String {
        switch self {
        case .baseline: "encoder_float16"
        case .v1Cached, .v1Stateful, .v1StatefulCrossCache: "v1_encoder4_cached_float16"
        }
    }

    var decoderPackageName: String {
        switch self {
        case .baseline: "decoder_float16"
        case .v1Cached: "v1_decoder_float16"
        case .v1Stateful: "v1_stateful_decoder_float16"
        case .v1StatefulCrossCache: "v1_stateful_decoder_cross_cache_float16"
        }
    }

    /// The longest audio it takes.
    var maxSampleCount: Int {
        switch self {
        case .baseline, .v1Cached: MoonshineModel.fixedAudioSampleCount
        case .v1Stateful, .v1StatefulCrossCache: V1DecoderShape.maxSampleCount
        }
    }

    var packageNames: [String] { [encoderPackageName, decoderPackageName] }

    /// The version whose packages are in the directory. A scheme's app has exactly one version's.
    static func onlyVersion(in directory: URL) throws -> ModelVersion {
        let versions = allCases.filter { version in
            version.packageNames.allSatisfy { name in (try? compiledModelURL(named: name, in: directory)) != nil }
        }
        guard let onlyVersion = versions.first, versions.count == 1 else {
            throw BenchmarkFailure("the app should have one model version's packages, it has: \(versions)")
        }
        return onlyVersion
    }

    /// Where Xcode puts the compiled packages: the app bundle's resources.
    static func compiledModelURL(named name: String, in directory: URL) throws -> URL {
        let url = directory.appending(path: "\(name).mlmodelc")
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw BenchmarkFailure("\(name).mlmodelc is missing; run scripts/convert_baseline.py or "
                + "scripts/models/convert_model.py --model v1 and --model v1_stateful, then rebuild")
        }
        return url
    }
}
