import Accelerate

/// Puts EmbedderAccelerate's frames into the order and type a 4D Neural Engine encoder takes, [1, 80, 1, 7000] float16:
/// value 0 of every frame, then value 1 of every frame, and so on. Changes no value beyond rounding it to float16.
///
/// V1's whole-recording encoder (package v1_whole_recording_encoder) takes [1, 7000, 80] float32, so it can't take
/// this.
enum AudioFrameReformatter {
    /// - Parameter frames: 7,000 frames of 80 values, one frame after another.
    /// - Returns: 80 rows of 7,000 values, one row after another.
    static func channelsFirstFloat16Frames(from frames: [Float]) -> [Float16] {
        let channelCount = EmbedderAccelerate.samplesPerFrame
        let frameCount = EmbedderAccelerate.frameCount
        precondition(frames.count == channelCount * frameCount, "expected 7,000 frames of 80 values")

        // A transpose, not a reshape: a reshape would keep the order and mix frames together.
        let channelsFirstFrames = [Float](unsafeUninitializedCapacity: frames.count) { buffer, initializedCount in
            vDSP_mtrans(frames, 1, buffer.baseAddress!, 1, vDSP_Length(channelCount), vDSP_Length(frameCount))
            initializedCount = frames.count
        }
        return [Float16](unsafeUninitializedCapacity: frames.count) { buffer, initializedCount in
            channelsFirstFrames.withUnsafeBufferPointer { channelsFirstBuffer in
                convertRowsToFloat16(
                    from: channelsFirstBuffer.baseAddress!, sourceRowStride: frameCount,
                    to: buffer.baseAddress!, destinationRowStride: frameCount,
                    rowCount: channelCount, rowWidth: frameCount
                )
            }
            initializedCount = frames.count
        }
    }
}
