import CoreML
import Foundation

/// Runs the app's Swift on files, for the tests in this folder.
///
///     swift_test embed    <audio samples, float32> <normalized audio frames, float32>
///     swift_test reformat <normalized audio frames, float32> <channels-first frames, float16>
///     swift_test plan     <largest frame count>
///     swift_test prepare  <tables directory> <encoder frames, float32> <positioned frames, float32>
///                         <padded frames, float16> <mask, float16>
///     swift_test cross_attention_cache <tables directory> [<positioned frames, float32> <keys, float16> <values, float16>]...
///     swift_test encode     <model version> <compiled models directory> [<audio, float32> <encoder frames, float32>]...
///     swift_test transcribe <model version> <compiled models directory> [<audio, float32> <token ids, int32>]...
///
/// Files are raw little-endian numbers. embed prints asinhInputScale, so the test can compare it with the model's. If the
/// audio is too long, it prints the error to standard error and exits with status 1. plan prints one line per frame count:
/// each chunk's first frame and how many frames it keeps. prepare prints the token ids the decoder starts from, and fails as
/// embed does. cross_attention_cache fills one cache again and again, as the app does. encode and transcribe load the version
/// once for all their clips, and fail as embed does.
@main
struct SwiftTestCommand {
    static func main() async throws {
        let arguments = Array(CommandLine.arguments.dropFirst())
        guard let component = arguments.first else {
            fatalError("expected a component")
        }
        let componentArguments = Array(arguments.dropFirst())
        switch component {
        case "embed":
            do {
                let frames = try EmbedderAccelerate.normalizedAudioFrames(from: readValues(path: componentArguments[0]))
                try write(frames, path: componentArguments[1])
            } catch let error as AudioTooLongError {
                FileHandle.standardError.write(Data("AudioTooLongError: \(error)\n".utf8))
                exit(1)
            }
            print(EmbedderAccelerate.asinhInputScale)
        case "reformat":
            let frames = AudioFrameReformatter.channelsFirstFloat16Frames(from: try readValues(path: componentArguments[0]))
            try write(frames, path: componentArguments[1])
        case "plan":
            guard let largestFrameCount = Int(componentArguments[0]) else {
                fatalError("\(componentArguments[0]) isn't a frame count")
            }
            for frameCount in 1...largestFrameCount {
                let chunks = V1CachedEncoder.plan(realEncoderFrameCount: frameCount)
                print(chunks.map { "\($0.firstFrame) \($0.keptFrameCount)" }.joined(separator: " "))
            }
        case "prepare":
            do {
                let preparation = try DecoderPreparation(tablesDirectory: URL(fileURLWithPath: componentArguments[0]))
                let inputs = try preparation.prepare(encoderFrames: readValues(path: componentArguments[1]))
                try write(inputs.positionedFrames, path: componentArguments[2])
                try write(float16Values(of: DecoderPreparation.paddedFrames(inputs.positionedFrames)), path: componentArguments[3])
                try write(float16Values(of: inputs.crossAttentionMask), path: componentArguments[4])
                print(inputs.tokenIds.map(String.init).joined(separator: " "))
            } catch let error as BenchmarkFailure {
                FileHandle.standardError.write(Data("BenchmarkFailure: \(error)\n".utf8))
                exit(1)
            }
        case "cross_attention_cache":
            let cache = try CrossAttentionCache(tablesDirectory: URL(fileURLWithPath: componentArguments[0]))
            let paths = Array(componentArguments.dropFirst())
            for start in stride(from: 0, to: paths.count, by: 3) {
                cache.fill(from: try readValues(path: paths[start]))
                try write(float16Values(of: cache.keys), path: paths[start + 1])
                try write(float16Values(of: cache.values), path: paths[start + 2])
            }
        case "encode", "transcribe":
            guard let modelVersion = ModelVersion(rawValue: componentArguments[0]) else {
                fatalError("\(componentArguments[0]) isn't a model version")
            }
            let transcriber = try Transcriber(
                modelVersion: modelVersion, compiledModelsDirectory: URL(fileURLWithPath: componentArguments[1])
            )
            let paths = Array(componentArguments.dropFirst(2))
            for pairStart in stride(from: 0, to: paths.count, by: 2) {
                let audioSamples = try readValues(path: paths[pairStart])
                do {
                    if component == "encode" {
                        try write(try await transcriber.encodeForTest(audioSamples), path: paths[pairStart + 1])
                    } else {
                        try write(try await transcriber.transcribe(audioSamples).tokenIds, path: paths[pairStart + 1])
                    }
                } catch let error as BenchmarkFailure {
                    FileHandle.standardError.write(Data("BenchmarkFailure: \(error)\n".utf8))
                    exit(1)
                }
            }
        default:
            fatalError("unknown component \(component)")
        }
    }

    /// Every value in order, without any padding the array's rows have in memory.
    private static func float16Values(of array: MLMultiArray) -> [Float16] {
        let (shape, strides) = (array.shape.map(\.intValue), array.strides.map(\.intValue))
        return array.withUnsafeBufferPointer(ofType: Float16.self) { buffer in
            var offsets = [0]
            for (size, stride) in zip(shape, strides) {
                offsets = offsets.flatMap { offset in (0..<size).map { offset + $0 * stride } }
            }
            return offsets.map { buffer[$0] }
        }
    }

    private static func readValues(path: String) throws -> [Float] {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        guard data.count % MemoryLayout<Float>.stride == 0 else {
            fatalError("\(data.count) bytes isn't a whole number of float32 values")
        }
        var values = [Float](repeating: 0, count: data.count / MemoryLayout<Float>.stride)
        _ = values.withUnsafeMutableBytes { data.copyBytes(to: $0) }
        return values
    }

    private static func write<Value>(_ values: [Value], path: String) throws {
        try values.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: path)) }
    }
}
