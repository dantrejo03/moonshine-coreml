import Accelerate

struct AudioTooLongError: Error, CustomStringConvertible {
    let sampleCount: Int

    var description: String {
        "audio has \(sampleCount) samples; the embedder takes at most \(EmbedderAccelerate.sampleCount) (35 s)"
    }
}

/// V1's embedder on the CPU: audio in, normalized 5 ms frames out. The same arithmetic as Embedder_V1 in
/// src/moonshine_coreml/pytorch/models/v1.py, and checked against its float32 Core ML package by tests/swift.
enum EmbedderAccelerate {
    static let samplesPerFrame = 80  // 5 ms at 16 kHz
    static let frameCount = 7_000  // 35 s
    static let sampleCount = frameCount * samplesPerFrame

    /// The model's learned k: exp(encoder.embedder.comp.log_k).
    static let asinhInputScale: Float = 0.6448327898979187
    /// Added to each frame's mean square, inside the square root, so a silent frame isn't divided by zero.
    static let meanSquareEpsilon: Float = 1e-6

    /// - Parameter audioSamples: 16 kHz mono, at most 35 s. Shorter audio is zero-padded at the end.
    /// - Returns: 7,000 frames of 80 values, one frame after another. Frames past the clip are all zeros.
    /// - Throws: AudioTooLongError past 35 s, as prepare_encoder_inputs raises, so no speech is dropped silently.
    static func normalizedAudioFrames(from audioSamples: [Float]) throws -> [Float] {
        guard audioSamples.count <= sampleCount else {
            throw AudioTooLongError(sampleCount: audioSamples.count)
        }
        var frames = [Float](repeating: 0, count: sampleCount)
        frames.replaceSubrange(0..<audioSamples.count, with: audioSamples)

        // Rounded up: a clip can end in the middle of a frame. The frames after it are zeros, which stay zeros.
        let clipFrameCount = (audioSamples.count + samplesPerFrame - 1) / samplesPerFrame
        frames.withUnsafeMutableBufferPointer { buffer in
            let firstSample = buffer.baseAddress!
            for frameIndex in 0..<clipFrameCount {
                normalizeAndScaleFrame(firstSample + frameIndex * samplesPerFrame)
            }
            var valueCount = Int32(clipFrameCount * samplesPerFrame)
            vvasinhf(firstSample, firstSample, &valueCount)
        }
        return frames
    }

    /// Replaces a frame x by k * (x - mean) / sqrt(mean((x - mean)^2) + epsilon).
    private static func normalizeAndScaleFrame(_ frame: UnsafeMutablePointer<Float>) {
        let length = vDSP_Length(samplesPerFrame)

        var mean: Float = 0
        vDSP_meanv(frame, 1, &mean, length)
        var negativeMean = -mean
        vDSP_vsadd(frame, 1, &negativeMean, frame, 1, length)

        var meanSquare: Float = 0
        vDSP_measqv(frame, 1, &meanSquare, length)
        var scale = asinhInputScale / (meanSquare + meanSquareEpsilon).squareRoot()
        vDSP_vsmul(frame, 1, &scale, frame, 1, length)
    }
}
