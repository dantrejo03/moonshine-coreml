import Accelerate
import CoreML

/// The stateful decoder's choice of the next token: the highest of a step's scores, found with Accelerate. The shared
/// GreedyDecoder (baseline, V1 cached) keeps its plain loop, so its logs stay comparable with earlier runs.
enum NextTokenChoice {
    static func logits(from outputs: MLFeatureProvider) throws -> MLMultiArray {
        guard let logits = outputs.featureValue(for: "logits")?.multiArrayValue, logits.dataType == .float32 else {
            throw BenchmarkFailure("the decoder returned no float32 logits")
        }
        return logits
    }

    /// The first of equal highest scores, as torch.argmax and numpy.argmax pick.
    static func indexOfHighestScore(in logits: MLMultiArray) throws -> Int32 {
        try logits.withUnsafeBufferPointer(ofType: Float.self) { scores in
            guard scores.count == logits.count, !scores.isEmpty else {
                throw BenchmarkFailure("logits have \(scores.count) stored values for \(logits.count) scores")
            }
            var bestScore: Float = 0
            var bestIndex: vDSP_Length = 0
            vDSP_maxvi(scores.baseAddress!, 1, &bestScore, &bestIndex, vDSP_Length(scores.count))
            return Int32(bestIndex)
        }
    }
}
