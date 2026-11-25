import Foundation

/// Runs one of the Swift components on one file, for the tests in this folder.
///
///     accelerate_test embed    <audio samples, float32> <normalized audio frames, float32>
///     accelerate_test reformat <normalized audio frames, float32> <channels-first frames, float16>
///
/// Files are raw little-endian numbers. embed prints asinhInputScale, so the test can compare it with the model's. If the
/// audio is too long, it prints the error to standard error and exits with status 1.
@main
struct AccelerateTestCommand {
    static func main() throws {
        guard CommandLine.arguments.count == 4 else {
            fatalError("expected a component, an input path and an output path")
        }
        let input = try readFloat32Values(path: CommandLine.arguments[2])
        let outputURL = URL(fileURLWithPath: CommandLine.arguments[3])
        switch CommandLine.arguments[1] {
        case "embed":
            do {
                let frames = try EmbedderAccelerate.normalizedAudioFrames(from: input)
                try frames.withUnsafeBytes { try Data($0).write(to: outputURL) }
            } catch let error as AudioTooLongError {
                FileHandle.standardError.write(Data("AudioTooLongError: \(error)\n".utf8))
                exit(1)
            }
            print(EmbedderAccelerate.asinhInputScale)
        case "reformat":
            let frames = AudioFrameReformatter.channelsFirstFloat16Frames(from: input)
            try frames.withUnsafeBytes { try Data($0).write(to: outputURL) }
        default:
            fatalError("unknown component \(CommandLine.arguments[1])")
        }
    }

    private static func readFloat32Values(path: String) throws -> [Float] {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        guard data.count % MemoryLayout<Float>.stride == 0 else {
            fatalError("\(data.count) bytes isn't a whole number of float32 values")
        }
        var values = [Float](repeating: 0, count: data.count / MemoryLayout<Float>.stride)
        _ = values.withUnsafeMutableBytes { data.copyBytes(to: $0) }
        return values
    }
}
