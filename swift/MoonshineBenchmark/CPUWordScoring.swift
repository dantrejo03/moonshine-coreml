import Accelerate
import Foundation

/// The decoder's last operation, scoring all 32,768 words, done on the CPU: a lab timing of whether moving it out of the
/// Core ML model can beat the ~3.5 ms it takes on the Neural Engine. Each method multiplies a 32,768 x 320 float16 table
/// (row-major, one word per row, the shape of the real table) by one step's 320 values, sums in float32, and returns the
/// first word with the highest score, as the decoder's token choice does. The values are random; the time doesn't
/// depend on them, and the table is far larger than the CPU's caches, so every pass reads it from memory as a real step
/// would.
final class CPUWordScoring: @unchecked Sendable {
    static let wordCount = 32_768
    static let channelCount = 320
    private static let vectorsPerRow = channelCount / 8

    /// Row-major float16: word w's 320 values start at w * 320.
    let table: UnsafeMutableBufferPointer<Float16>
    let hiddenStates: UnsafeMutableBufferPointer<Float16>
    private let hiddenStateVectors: [SIMD8<Float>]
    private let bnnsLayer: BNNS.FullyConnectedLayer
    private let bnnsInput: BNNSNDArrayDescriptor
    private let bnnsOutput: BNNSNDArrayDescriptor
    private let bnnsScores: UnsafeMutableBufferPointer<Float>

    init() throws {
        let newTable = UnsafeMutableBufferPointer<Float16>.allocate(capacity: Self.wordCount * Self.channelCount)
        let newHiddenStates = UnsafeMutableBufferPointer<Float16>.allocate(capacity: Self.channelCount)
        var state: UInt32 = 12_345
        func nextValue() -> Float16 {
            // A small linear congruential generator: fast, and the same values on every launch.
            state = state &* 1_664_525 &+ 1_013_904_223
            return Float16(Float(state >> 8) / Float(1 << 24) - 0.5)
        }
        for index in newTable.indices {
            newTable[index] = nextValue()
        }
        for index in newHiddenStates.indices {
            newHiddenStates[index] = nextValue()
        }
        let newScores = UnsafeMutableBufferPointer<Float>.allocate(capacity: Self.wordCount)
        table = newTable
        hiddenStates = newHiddenStates
        bnnsScores = newScores
        hiddenStateVectors = (0..<Self.vectorsPerRow).map { vector in
            SIMD8<Float>((0..<8).map { Float(newHiddenStates[vector * 8 + $0]) })
        }
        guard
            let input = BNNSNDArrayDescriptor(data: newHiddenStates, shape: .vector(Self.channelCount)),
            let output = BNNSNDArrayDescriptor(data: newScores, shape: .vector(Self.wordCount)),
            let weights = BNNSNDArrayDescriptor(
                data: newTable, shape: .matrixRowMajor(Self.channelCount, Self.wordCount)
            ),
            let layer = BNNS.FullyConnectedLayer(
                input: input, output: output, weights: weights, bias: nil, activation: .identity
            )
        else {
            throw BenchmarkFailure("BNNS couldn't make a 320 -> 32,768 float16 fully connected layer")
        }
        bnnsInput = input
        bnnsOutput = output
        bnnsLayer = layer
    }

    deinit {
        table.deallocate()
        hiddenStates.deallocate()
        bnnsScores.deallocate()
    }

    /// One core, eight channels at a time, four running sums per word.
    func bestWordWithLoop() -> Int {
        bestWord(in: 0..<Self.wordCount).word
    }

    /// The same loop, each of the watch's two cores taking half the words.
    func bestWordWithLoopOnTwoCores() -> Int {
        let half = Self.wordCount / 2
        // Each core writes only its own slot.
        nonisolated(unsafe) let results = UnsafeMutableBufferPointer<(word: Int, score: Float)>.allocate(capacity: 2)
        defer { results.deallocate() }
        DispatchQueue.concurrentPerform(iterations: 2) { part in
            results[part] = bestWord(in: (part * half)..<((part + 1) * half))
        }
        // The first half wins a tie: its words come first.
        return results[1].score > results[0].score ? results[1].word : results[0].word
    }

    /// Accelerate's fully connected layer into float32 scores, then vDSP_maxvi, which returns the first highest.
    func bestWordWithBNNS() throws -> Int {
        try bnnsLayer.apply(batchSize: 1, input: bnnsInput, output: bnnsOutput)
        var bestScore: Float = 0
        var bestIndex: vDSP_Length = 0
        vDSP_maxvi(bnnsScores.baseAddress!, 1, &bestScore, &bestIndex, vDSP_Length(Self.wordCount))
        return Int(bestIndex)
    }

    /// Every word's score in float32, the reference the methods are checked against.
    func scoresForChecking() -> [Float] {
        var scores = [Float](repeating: 0, count: Self.wordCount)
        for word in 0..<Self.wordCount {
            var sum: Float = 0
            for channel in 0..<Self.channelCount {
                sum += Float(table[word * Self.channelCount + channel]) * Float(hiddenStates[channel])
            }
            scores[word] = sum
        }
        return scores
    }

    private func bestWord(in words: Range<Int>) -> (word: Int, score: Float) {
        let rows = UnsafeRawPointer(table.baseAddress!).assumingMemoryBound(to: SIMD8<Float16>.self)
        var bestWord = words.lowerBound
        var bestScore = -Float.infinity
        hiddenStateVectors.withUnsafeBufferPointer { hidden in
            for word in words {
                let row = rows + word * Self.vectorsPerRow
                var sums = (SIMD8<Float>(), SIMD8<Float>(), SIMD8<Float>(), SIMD8<Float>())
                for vector in stride(from: 0, to: Self.vectorsPerRow, by: 4) {
                    sums.0 += SIMD8<Float>(row[vector]) * hidden[vector]
                    sums.1 += SIMD8<Float>(row[vector + 1]) * hidden[vector + 1]
                    sums.2 += SIMD8<Float>(row[vector + 2]) * hidden[vector + 2]
                    sums.3 += SIMD8<Float>(row[vector + 3]) * hidden[vector + 3]
                }
                let score = ((sums.0 + sums.1) + (sums.2 + sums.3)).sum()
                if score > bestScore {
                    bestScore = score
                    bestWord = word
                }
            }
        }
        return (bestWord, bestScore)
    }
}
