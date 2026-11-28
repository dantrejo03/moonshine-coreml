import Accelerate
import CoreML

/// Each decoder layer's cross-attention keys and values for a clip's frames, made once per clip instead of on every
/// decoder step. make_cross_attention_cache in versions/v1/pytorch_support.py.
///
/// 12 projections (6 layers, keys and values), each a 320 x 320 matrix without bias, computed in float32 on the CPU for
/// the clip's own frames only. The two arrays are reused from clip to clip.
struct CrossAttentionCache {
    /// float16 [6, 8, 750, 64]: layer, head, frame, then the head's 40 numbers and 24 zeros. Zeros after the clip.
    let keys: MLMultiArray
    let values: MLMultiArray
    /// [6, 2, 320, 320]: each layer's key then value projection, transposed for vDSP_mmul.
    private let projections: [Float]

    init(tablesDirectory: URL) throws {
        projections = try V1DecoderTable.crossAttentionProjections.load(from: tablesDirectory)
        let shape = [
            V1DecoderShape.layerCount, V1DecoderShape.headCount, V1DecoderShape.frameCount, V1DecoderShape.paddedRowWidth,
        ]
        keys = try SurfaceBackedArray.makeZeroedFloat16(shape: shape)
        values = try SurfaceBackedArray.makeZeroedFloat16(shape: shape)
    }

    /// Fills keys and values. Whatever an earlier clip left is overwritten or zeroed.
    /// - Parameter positionedFrames: DecoderPreparation's, at most 750 frames of 320.
    func fill(from positionedFrames: [Float]) {
        fill(keys, from: positionedFrames, projectionIndex: 0)
        fill(values, from: positionedFrames, projectionIndex: 1)
    }

    private func fill(_ array: MLMultiArray, from positionedFrames: [Float], projectionIndex: Int) {
        let channelCount = MoonshineModel.encoderChannelCount
        let realFrameCount = positionedFrames.count / channelCount
        precondition(realFrameCount <= V1DecoderShape.frameCount, "DecoderPreparation checks this")
        var projectedFrames = [Float](repeating: 0, count: positionedFrames.count)
        array.withUnsafeMutableBufferPointer(ofType: Float16.self) { destination, strides in
            for layer in 0..<V1DecoderShape.layerCount {
                projections.withUnsafeBufferPointer { projections in
                    vDSP_mmul(
                        positionedFrames, 1,
                        projections.baseAddress! + (layer * 2 + projectionIndex) * channelCount * channelCount, 1,
                        &projectedFrames, 1,
                        vDSP_Length(realFrameCount), vDSP_Length(channelCount), vDSP_Length(channelCount)
                    )
                }
                projectedFrames.withUnsafeBufferPointer { projectedFrames in
                    for head in 0..<V1DecoderShape.headCount {
                        let rows = destination.baseAddress! + layer * strides[0] + head * strides[1]
                        convertRowsToFloat16(
                            from: projectedFrames.baseAddress! + head * V1DecoderShape.headDimension,
                            sourceRowStride: channelCount,
                            to: rows, destinationRowStride: strides[2],
                            rowCount: realFrameCount, rowWidth: V1DecoderShape.headDimension
                        )
                        let paddingRowCount = V1DecoderShape.frameCount - realFrameCount
                        (rows + realFrameCount * strides[2]).update(repeating: 0, count: paddingRowCount * strides[2])
                    }
                }
            }
        }
    }
}
