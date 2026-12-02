import CoreML
import Foundation
import Observation
import os
import SwiftUI

/// Times every function of the decoder lab package (research/decoder_lab.py), each a variant of V1's stateful decoder,
/// and logs its prediction time. Every function runs the same way: a fresh state, the same fixed inputs, a few warm-up
/// steps and then timed steps from position 0. Nothing is transcribed and the outputs are ignored, so a variant runs its
/// steps even where its tokens would end the transcript.
///
/// Functions take turns in rounds, so a change in the watch's speed during the run reaches every function rather than
/// whichever ran last. Within a round the order is "real" first, then the rest alphabetically, the order
/// research/decoder_lab_trace.py expects; a pause between functions lets it split the trace. After the functions, each
/// round also times scoring all 32,768 words on the CPU (CPUWordScoring), which leaves the Neural Engine track empty.
///
/// Separately, measureMemory loads the bucket sizes one after another and keeps them loaded, to see whether functions
/// of one package share their weights in memory.
@MainActor
@Observable
final class DecoderLabRunner {
    // Constants, read off the main actor while measuring.
    nonisolated static let packageName = "v1_decoder_lab_float16"
    nonisolated static let roundCount = 3
    nonisolated static let warmUpStepCount = 5
    nonisolated static let timedStepCount = 40
    nonisolated static let pauseBetweenFunctions = Duration.milliseconds(300)
    nonisolated static let referenceFunctionName = "real"
    /// Loaded in this order and kept loaded, then the first again as a second copy of the same function: if even that
    /// costs its weights again, different functions can't share theirs.
    nonisolated static let memoryTestFunctionNames = ["real", "bucket_500_frames", "bucket_250_frames", "real"]
    nonisolated static let memoryTestRepeatCount = 3
    nonisolated static let memorySettlingPause = Duration.milliseconds(500)
    nonisolated private static let logger = Logger(
        subsystem: "com.dantrejo03.moonshinebenchmark", category: "decoder lab"
    )

    /// Only the V1DecoderLab scheme's app bundles the lab package.
    static var isInAppBundle: Bool { compiledPackageURL != nil }

    nonisolated private static var compiledPackageURL: URL? {
        Bundle.main.url(forResource: packageName, withExtension: "mlmodelc")
    }

    private(set) var status = "Times every decoder variant in the lab package. Keep the screen awake while it runs."
    private(set) var isRunning = false

    func recordLaunch() {
        Self.log("device \(DeviceConditions.deviceDescription()), decoder lab, "
            + "low power mode \(DeviceConditions.lowPowerModeDescription()), "
            + "thermal \(DeviceConditions.thermalStateDescription())")
    }

    func run() async {
        guard !isRunning, let packageURL = Self.compiledPackageURL else {
            return
        }
        isRunning = true
        defer { isRunning = false }
        status = "Running. The first round compiles each function for the Neural Engine, which takes a while."
        do {
            try await Task.detached(priority: .userInitiated) {
                try await Self.measureEveryFunction(packageURL: packageURL)
            }.value
            status = "Done. Every number is in the log."
        } catch {
            status = "Failed: \(error)"
            Self.log("FAILED decoder lab: \(error)")
        }
    }

    /// Run this from Xcode with Run, not Profile, so a profiler's own memory isn't in the numbers.
    func measureMemory() async {
        guard !isRunning, let packageURL = Self.compiledPackageURL else {
            return
        }
        isRunning = true
        defer { isRunning = false }
        status = "Measuring memory. Loading a function the first time compiles it, which takes a while."
        do {
            try await Task.detached(priority: .userInitiated) {
                try await Self.measureMemoryOfLoadedFunctions(packageURL: packageURL)
            }.value
            status = "Done. Every number is in the log."
        } catch {
            status = "Failed: \(error)"
            Self.log("FAILED memory test: \(error)")
        }
    }

    nonisolated private static func measureMemoryOfLoadedFunctions(packageURL: URL) async throws {
        log("memory test start: loads \(memoryTestFunctionNames.joined(separator: ", ")) one after another, keeping "
            + "each loaded with one prediction run, then releases them all; \(memoryTestRepeatCount) times")
        for repeatNumber in 1...memoryTestRepeatCount {
            try await Task.sleep(for: memorySettlingPause)
            try logMemory("memory test \(repeatNumber)/\(memoryTestRepeatCount), nothing loaded")
            // Kept until the end of the repeat: releasing them is what the last line measures.
            var loadedFunctions: [(model: MLModel, state: MLState)] = []
            for functionName in memoryTestFunctionNames {
                let loadStart = ContinuousClock.now
                let model = try loadFunction(functionName, packageURL: packageURL)
                let loadDuration = ContinuousClock.now - loadStart
                let state = model.makeState()
                let inputs = try LabFunctionInputs(forInputsOf: model)
                inputs.set(position: 0)
                // Core ML may set a model up on the Neural Engine only at its first prediction.
                let predictionStart = ContinuousClock.now
                _ = try await model.prediction(from: inputs.provider, using: state)
                let predictionDuration = ContinuousClock.now - predictionStart
                loadedFunctions.append((model, state))
                try await Task.sleep(for: memorySettlingPause)
                try logMemory("memory test \(repeatNumber)/\(memoryTestRepeatCount), \(functionName) loaded "
                    + "(\(loadedFunctions.count) loaded): load \(formatToTwoDecimals(loadDuration.milliseconds)) ms, "
                    + "first prediction \(formatToTwoDecimals(predictionDuration.milliseconds)) ms")
            }
            loadedFunctions.removeAll()
            try await Task.sleep(for: memorySettlingPause * 2)
            try logMemory("memory test \(repeatNumber)/\(memoryTestRepeatCount), all released")
        }
        log("memory test end")
    }

    nonisolated private static func logMemory(_ label: String) throws {
        log("\(label) | \(try DeviceConditions.systemMemorySnapshot().logDescription) | "
            + "app: \(try DeviceConditions.memorySnapshot().logDescription)")
    }

    nonisolated private static func loadFunction(_ functionName: String, packageURL: URL) throws -> MLModel {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        configuration.functionName = functionName
        return try MLModel(contentsOf: packageURL, configuration: configuration)
    }

    nonisolated private static func measureEveryFunction(packageURL: URL) async throws {
        let functionNames = orderedFunctionNames(try await MLModelAsset(url: packageURL).functionNames)
        guard functionNames.first == referenceFunctionName else {
            throw BenchmarkFailure("the lab package has no \(referenceFunctionName) function: \(functionNames)")
        }
        log("lab start: \(functionNames.count) functions in this order: \(functionNames.joined(separator: ", ")) | "
            + "\(roundCount) rounds of \(warmUpStepCount) warm-up and \(timedStepCount) timed steps each, "
            + "thermal \(DeviceConditions.thermalStateDescription())")
        let wordScoring = try CPUWordScoring()
        let wordScoringMethods = try checkedWordScoringMethods(wordScoring)
        var timedDurationsByFunction: [String: [Duration]] = [:]
        var timedDurationsByScoringMethod: [String: [Duration]] = [:]
        for round in 1...roundCount {
            for functionName in functionNames {
                let measurement = try measure(functionName, packageURL: packageURL)
                timedDurationsByFunction[functionName, default: []] += measurement.timedPredictionDurations
                log("lab round \(round)/\(roundCount), \(functionName): load "
                    + "\(formatToTwoDecimals(measurement.loadDuration.milliseconds)) ms, prediction "
                    + describe(measurement.timedPredictionDurations))
                try await Task.sleep(for: pauseBetweenFunctions)
            }
            // On the CPU only, so it leaves the Neural Engine track empty: no effect on splitting the trace.
            for (methodName, bestWord) in wordScoringMethods {
                let durations = try timedRepeats(of: bestWord)
                timedDurationsByScoringMethod[methodName, default: []] += durations
                log("lab round \(round)/\(roundCount), CPU word scoring with \(methodName): " + describe(durations))
            }
            try await Task.sleep(for: pauseBetweenFunctions)
        }
        let referenceMedian = medianMilliseconds(timedDurationsByFunction[referenceFunctionName, default: []])
        for functionName in functionNames {
            let durations = timedDurationsByFunction[functionName, default: []]
            let difference = medianMilliseconds(durations) - referenceMedian
            log("lab summary \(functionName): prediction \(describe(durations)), "
                + "\(difference >= 0 ? "+" : "")\(formatToTwoDecimals(difference)) ms against \(referenceFunctionName)")
        }
        for (methodName, _) in wordScoringMethods {
            log("lab summary CPU word scoring with \(methodName): "
                + describe(timedDurationsByScoringMethod[methodName, default: []]))
        }
        log("lab end: thermal \(DeviceConditions.thermalStateDescription())")
    }

    /// The CPU word-scoring methods by name, after checking they all pick the same word.
    nonisolated private static func checkedWordScoringMethods(
        _ wordScoring: CPUWordScoring
    ) throws -> [(String, () throws -> Int)] {
        let methods: [(String, () throws -> Int)] = [
            ("a loop", wordScoring.bestWordWithLoop),
            ("a loop on two cores", wordScoring.bestWordWithLoopOnTwoCores),
            ("BNNS", wordScoring.bestWordWithBNNS),
        ]
        let bestWords = try methods.map { _, bestWord in try bestWord() }
        guard Set(bestWords).count == 1 else {
            throw BenchmarkFailure("the CPU word-scoring methods disagree on the best word: \(bestWords)")
        }
        return methods
    }

    /// warmUpStepCount untimed calls, then timedStepCount timed ones.
    nonisolated private static func timedRepeats(of work: () throws -> Int) throws -> [Duration] {
        var durations: [Duration] = []
        for repeatIndex in 0..<(warmUpStepCount + timedStepCount) {
            let start = ContinuousClock.now
            _ = try work()
            if repeatIndex >= warmUpStepCount {
                durations.append(ContinuousClock.now - start)
            }
        }
        return durations
    }

    /// "real" first, then the rest alphabetically.
    nonisolated static func orderedFunctionNames(_ functionNames: [String]) -> [String] {
        functionNames.sorted { first, second in
            if first == referenceFunctionName || second == referenceFunctionName {
                return first == referenceFunctionName
            }
            return first < second
        }
    }

    private struct FunctionMeasurement {
        let loadDuration: Duration
        let timedPredictionDurations: [Duration]
    }

    nonisolated private static func measure(_ functionName: String, packageURL: URL) throws -> FunctionMeasurement {
        let loadStart = ContinuousClock.now
        let model = try loadFunction(functionName, packageURL: packageURL)
        let loadDuration = ContinuousClock.now - loadStart
        let state = model.makeState()
        let inputs = try LabFunctionInputs(forInputsOf: model)
        var timedPredictionDurations: [Duration] = []
        for position in 0..<(warmUpStepCount + timedStepCount) {
            inputs.set(position: position)
            let predictionStart = ContinuousClock.now
            _ = try model.prediction(from: inputs.provider, using: state)
            if position >= warmUpStepCount {
                timedPredictionDurations.append(ContinuousClock.now - predictionStart)
            }
        }
        return FunctionMeasurement(loadDuration: loadDuration, timedPredictionDurations: timedPredictionDurations)
    }

    nonisolated private static func describe(_ durations: [Duration]) -> String {
        let milliseconds = durations.map(\.milliseconds).sorted()
        guard let fastest = milliseconds.first, let slowest = milliseconds.last else {
            return "no steps"
        }
        return "median \(formatToTwoDecimals(medianMilliseconds(durations))) ms "
            + "(\(formatToTwoDecimals(fastest)) to \(formatToTwoDecimals(slowest))) over \(durations.count) steps"
    }

    nonisolated private static func medianMilliseconds(_ durations: [Duration]) -> Double {
        let milliseconds = durations.map(\.milliseconds).sorted()
        guard !milliseconds.isEmpty else {
            return .nan
        }
        let middle = milliseconds.count / 2
        return milliseconds.count.isMultiple(of: 2) ? (milliseconds[middle - 1] + milliseconds[middle]) / 2 : milliseconds[middle]
    }

    nonisolated private static func formatToTwoDecimals(_ value: Double) -> String {
        String(format: "%.2f", value)
    }

    nonisolated private static func log(_ line: String) {
        logger.notice("benchmark | \(line, privacy: .public)")
    }
}

/// One lab function's inputs, made from its own input descriptions: each input's name says what to fill and its
/// description gives the shape and type, so a bucket gets its smaller frames. The values are as the real decoder gets
/// them for a clip that fills the function's frames (every frame allowed, rows up to the position allowed in
/// self-attention), fixed but not trivial (rotation off, frames varying over time); a step's Neural Engine time doesn't
/// depend on them. The position and the self-attention mask change in place each step.
private final class LabFunctionInputs {
    let provider: MLDictionaryFeatureProvider
    private let position: MLMultiArray
    private let selfAttentionMask: MLMultiArray

    /// - Throws: if the model takes an input the lab has no values for.
    init(forInputsOf model: MLModel) throws {
        var valuesByInputName: [String: MLFeatureValue] = [:]
        var positionArray: MLMultiArray?
        var selfAttentionMaskArray: MLMultiArray?
        for (inputName, description) in model.modelDescription.inputDescriptionsByName {
            guard let constraint = description.multiArrayConstraint else {
                throw BenchmarkFailure("the lab function's input \(inputName) isn't an array")
            }
            let array = try MLMultiArray(shape: constraint.shape, dataType: constraint.dataType)
            let shape = constraint.shape.map(\.intValue)
            switch inputName {
            case "token_id":
                Self.fill(array, Int32.self) { _ in MoonshineModel.startOfTranscriptTokenId }
            case "token_embedding":
                // The token's row of the table, for the functions that take it instead of the id.
                Self.fill(array, Float16.self) { index in Float16(sin(Double(index)) * 0.1) }
            case "position":
                Self.fill(array, Int32.self) { _ in 0 }
                positionArray = array
            case "rotary_cos":
                Self.fill(array, Float16.self) { _ in 1 }
            case "rotary_sin", "cross_attention_mask":
                Self.fill(array, Float16.self) { _ in 0 }
            case "self_attention_mask":
                selfAttentionMaskArray = array
            case "positioned_encoder_frames":
                let frameCount = shape[1]
                let channelCount = shape[2]
                Self.fill(array, Float16.self) { index in
                    Float16(Double(index / channelCount) / Double(frameCount) * sin(Double(index % channelCount)))
                }
            default:
                throw BenchmarkFailure("the lab has no values for the input \(inputName)")
            }
            valuesByInputName[inputName] = MLFeatureValue(multiArray: array)
        }
        guard let positionArray, let selfAttentionMaskArray else {
            throw BenchmarkFailure("a lab function without a position or self-attention mask input")
        }
        position = positionArray
        selfAttentionMask = selfAttentionMaskArray
        provider = try MLDictionaryFeatureProvider(dictionary: valuesByInputName)
        set(position: 0)
    }

    func set(position newPosition: Int) {
        position[0] = NSNumber(value: newPosition)
        selfAttentionMask.withUnsafeMutableBufferPointer(ofType: Float16.self) { rows, _ in
            for row in rows.indices {
                rows[row] = row <= newPosition ? 0 : V1DecoderShape.disallowedScore
            }
        }
    }

    /// Writes every element through a typed pointer: an MLMultiArray made with a shape alone is laid out densely.
    private static func fill<Scalar: MLShapedArrayScalar>(
        _ array: MLMultiArray, _ scalarType: Scalar.Type, value: (Int) -> Scalar
    ) {
        array.withUnsafeMutableBufferPointer(ofType: scalarType) { elements, _ in
            for index in elements.indices {
                elements[index] = value(index)
            }
        }
    }
}

struct DecoderLabView: View {
    @State private var runner = DecoderLabRunner()

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 8) {
                Text(runner.status)
                    .font(.footnote)
                Button(runner.isRunning ? "Running…" : "Run decoder lab") {
                    Task { await runner.run() }
                }
                .disabled(runner.isRunning)
                // Separate from the timing run, and best run from Xcode with Run rather than under Instruments.
                Button("Measure memory") {
                    Task { await runner.measureMemory() }
                }
                .disabled(runner.isRunning)
            }
        }
        .task {
            runner.recordLaunch()
        }
    }
}
