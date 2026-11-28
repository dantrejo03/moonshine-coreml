import Accelerate
import CoreML

/// What V1's own decoder needs once per clip, before its loop: nothing here depends on the tokens picked later.
/// prepare_decoder_inputs in versions/v1/pytorch_support.py.
///
/// Padding the frames to 750 happens in whichever array goes to Core ML: the frames (paddedFrames), or, when the
/// cross-attention cache is on, the keys and values (CrossAttentionCache).
struct DecoderPreparation {
    struct PreparedInputs {
        /// The clip's frames with their positions added, 320 values each, one after another. Not padded.
        let positionedFrames: [Float]
        /// float16 [1, 1, 1, 750]: 0 for each of the clip's frames, disallowedScore for the padding.
        let crossAttentionMask: MLMultiArray
        /// The text so far, which the loop adds to: only the start token.
        let tokenIds: [Int32]
    }

    /// One row of 320 per frame, 750 rows, one after another.
    private let audioPositions: [Float]

    init(tablesDirectory: URL) throws {
        audioPositions = try V1DecoderTable.audioPositions.load(from: tablesDirectory)
    }

    /// - Parameter encoderFrames: the clip's real frames and no padding, 320 values each, one frame after another.
    /// - Throws: past 750 frames, so no speech is dropped silently.
    func prepare(encoderFrames: [Float]) throws -> PreparedInputs {
        let channelCount = MoonshineModel.encoderChannelCount
        let (realFrameCount, extraValueCount) = encoderFrames.count.quotientAndRemainder(dividingBy: channelCount)
        guard extraValueCount == 0, realFrameCount >= 1 else {
            throw BenchmarkFailure("\(encoderFrames.count) values isn't one or more frames of \(channelCount)")
        }
        guard realFrameCount <= V1DecoderShape.frameCount else {
            throw BenchmarkFailure("the clip has \(realFrameCount) encoder frames; "
                + "the decoder takes at most \(V1DecoderShape.frameCount) (15 s)")
        }
        return PreparedInputs(
            positionedFrames: addPositions(to: encoderFrames),
            crossAttentionMask: try Self.crossAttentionMask(realFrameCount: realFrameCount),
            tokenIds: [MoonshineModel.startOfTranscriptTokenId]
        )
    }

    /// The decoder's input when the cross-attention cache is off: float16 [1, 750, 320], zeros after the clip.
    static func paddedFrames(_ positionedFrames: [Float]) throws -> MLMultiArray {
        let channelCount = MoonshineModel.encoderChannelCount
        let paddedFrames = try SurfaceBackedArray.makeZeroedFloat16(shape: [1, V1DecoderShape.frameCount, channelCount])
        paddedFrames.withUnsafeMutableBufferPointer(ofType: Float16.self) { destination, strides in
            positionedFrames.withUnsafeBufferPointer { frames in
                convertRowsToFloat16(
                    from: frames.baseAddress!, sourceRowStride: channelCount,
                    to: destination.baseAddress!, destinationRowStride: strides[1],
                    rowCount: positionedFrames.count / channelCount, rowWidth: channelCount
                )
            }
        }
        return paddedFrames
    }

    private func addPositions(to encoderFrames: [Float]) -> [Float] {
        [Float](unsafeUninitializedCapacity: encoderFrames.count) { buffer, initializedCount in
            vDSP_vadd(encoderFrames, 1, audioPositions, 1, buffer.baseAddress!, 1, vDSP_Length(encoderFrames.count))
            initializedCount = encoderFrames.count
        }
    }

    private static func crossAttentionMask(realFrameCount: Int) throws -> MLMultiArray {
        let mask = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: V1DecoderShape.frameCount)], dataType: .float16)
        mask.withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, _ in
            buffer.update(repeating: V1DecoderShape.disallowedScore)
            buffer[..<realFrameCount].update(repeating: 0)
        }
        return mask
    }
}
