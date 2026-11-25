import Accelerate
import CoreML
import CoreVideo

/// Float16 arrays in IOSurfaces: memory the CPU and the Neural Engine share, so Core ML can pass one to a model without
/// copying it on every prediction.
enum SurfaceBackedArray {
    /// Zeros. Underneath is a pixel buffer as wide as the last axis and as tall as the others together. Its rows may be
    /// padded in memory, so write it through its strides.
    static func makeZeroedFloat16(shape: [Int]) throws -> MLMultiArray {
        guard let width = shape.last else {
            throw BenchmarkFailure("a surface-backed array needs at least one axis")
        }
        let height = shape.dropLast().reduce(1, *)
        let attributes = [kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()] as CFDictionary
        var pixelBuffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault, width, height, kCVPixelFormatType_OneComponent16Half, attributes, &pixelBuffer
        )
        guard status == kCVReturnSuccess, let pixelBuffer else {
            throw BenchmarkFailure("no pixel buffer of \(width) x \(height) float16: CVReturn \(status)")
        }
        let array = MLMultiArray(pixelBuffer: pixelBuffer, shape: shape.map { NSNumber(value: $0) })
        array.withUnsafeMutableBytes { bytes, _ in
            _ = bytes.initializeMemory(as: UInt8.self, repeating: 0)
        }
        return array
    }
}

/// Rows of float32 rounded to float16, as numpy rounds them. Each stride is how many values apart two rows start.
func convertRowsToFloat16(
    from source: UnsafePointer<Float>, sourceRowStride: Int,
    to destination: UnsafeMutablePointer<Float16>, destinationRowStride: Int,
    rowCount: Int, rowWidth: Int
) {
    var float32Image = vImage_Buffer(
        data: UnsafeMutableRawPointer(mutating: source),
        height: vImagePixelCount(rowCount), width: vImagePixelCount(rowWidth),
        rowBytes: sourceRowStride * MemoryLayout<Float>.stride
    )
    var float16Image = vImage_Buffer(
        data: destination,
        height: vImagePixelCount(rowCount), width: vImagePixelCount(rowWidth),
        rowBytes: destinationRowStride * MemoryLayout<Float16>.stride
    )
    let status = vImageConvert_PlanarFtoPlanar16F(&float32Image, &float16Image, vImage_Flags(kvImageNoFlags))
    precondition(status == kvImageNoError, "float16 conversion failed with vImage error \(status)")
}
