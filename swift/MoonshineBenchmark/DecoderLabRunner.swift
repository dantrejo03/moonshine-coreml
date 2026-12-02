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

    nonisolated private static func measureEveryFunction(packageURL: URL) async throws {
        let functionNames = orderedFunctionNames(try await MLModelAsset(url: packageURL).functionNames)
        guard functionNames.first == referenceFunctionName else {
            throw BenchmarkFailure("the lab package has no \(referenceFunctionName) function: \(functionNames)")
        }
        log("lab start: \(functionNames.count) functions in this order: \(functionNames.joined(separator: ", ")) | "
            + "\(roundCount) rounds of \(warmUpStepCount) warm-up and \(timedStepCount) timed steps each, "
            + "thermal \(DeviceConditions.thermalStateDescription())")
        let stepInputs = try LabStepInputs()
        let wordScoring = try CPUWordScoring()
        let wordScoringMethods = try checkedWordScoringMethods(wordScoring)
        var timedDurationsByFunction: [String: [Duration]] = [:]
        var timedDurationsByScoringMethod: [String: [Duration]] = [:]
        for round in 1...roundCount {
            for functionName in functionNames {
                let measurement = try measure(functionName, packageURL: packageURL, stepInputs: stepInputs)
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

    nonisolated private static func measure(
        _ functionName: String, packageURL: URL, stepInputs: LabStepInputs
    ) throws -> FunctionMeasurement {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        configuration.functionName = functionName
        let loadStart = ContinuousClock.now
        let model = try MLModel(contentsOf: packageURL, configuration: configuration)
        let loadDuration = ContinuousClock.now - loadStart
        let state = model.makeState()
        let provider = try stepInputs.provider(forInputsOf: model)
        var timedPredictionDurations: [Duration] = []
        for position in 0..<(warmUpStepCount + timedStepCount) {
            stepInputs.set(position: position)
            let predictionStart = ContinuousClock.now
            _ = try model.prediction(from: provider, using: state)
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

/// Every input a lab function may take, as the real decoder gets them for a 15 s clip: every frame allowed, rows up to
/// the position allowed in self-attention. The values are fixed but not trivial (rotation off, frames varying over
/// time); a step's Neural Engine time doesn't depend on them. Each function gets a provider with just its own inputs,
/// sharing these arrays, which change in place each step.
private final class LabStepInputs {
    private let position: MLMultiArray
    private let selfAttentionMask: MLMultiArray
    private let valuesByInputName: [String: MLFeatureValue]

    init() throws {
        let channelCount = MoonshineModel.encoderChannelCount
        position = try Self.makeArray([1], .int32) { _ in 0 }
        selfAttentionMask = try Self.makeArray([1, 1, 1, V1DecoderShape.stepCount], .float16) { _ in 0 }
        let tokenId = try Self.makeArray([1, 1], .int32) { _ in Double(MoonshineModel.startOfTranscriptTokenId) }
        // For the functions that take the token's row of the table instead of its id.
        let tokenEmbedding = try Self.makeArray([1, 1, channelCount], .float16) { index in sin(Double(index)) * 0.1 }
        let rotaryCos = try Self.makeArray([1, V1DecoderShape.headDimension], .float16) { _ in 1 }
        let rotarySin = try Self.makeArray([1, V1DecoderShape.headDimension], .float16) { _ in 0 }
        let crossAttentionMask = try Self.makeArray([1, 1, 1, V1DecoderShape.frameCount], .float16) { _ in 0 }
        let frames = try Self.makeArray([1, V1DecoderShape.frameCount, channelCount], .float16) { index in
            let frame = index / channelCount
            return Double(frame) / Double(V1DecoderShape.frameCount) * sin(Double(index % channelCount))
        }
        valuesByInputName = [
            "token_id": MLFeatureValue(multiArray: tokenId),
            "token_embedding": MLFeatureValue(multiArray: tokenEmbedding),
            "position": MLFeatureValue(multiArray: position),
            "rotary_cos": MLFeatureValue(multiArray: rotaryCos),
            "rotary_sin": MLFeatureValue(multiArray: rotarySin),
            "self_attention_mask": MLFeatureValue(multiArray: selfAttentionMask),
            "cross_attention_mask": MLFeatureValue(multiArray: crossAttentionMask),
            "positioned_encoder_frames": MLFeatureValue(multiArray: frames),
        ]
    }

    /// - Throws: if the model takes an input this doesn't have.
    func provider(forInputsOf model: MLModel) throws -> MLDictionaryFeatureProvider {
        var inputs: [String: MLFeatureValue] = [:]
        for inputName in model.modelDescription.inputDescriptionsByName.keys {
            guard let value = valuesByInputName[inputName] else {
                throw BenchmarkFailure("the lab has no value for the input \(inputName)")
            }
            inputs[inputName] = value
        }
        return try MLDictionaryFeatureProvider(dictionary: inputs)
    }

    func set(position newPosition: Int) {
        position[0] = NSNumber(value: newPosition)
        selfAttentionMask.withUnsafeMutableBufferPointer(ofType: Float16.self) { rows, _ in
            for row in rows.indices {
                rows[row] = row <= newPosition ? 0 : V1DecoderShape.disallowedScore
            }
        }
    }

    private static func makeArray(
        _ shape: [Int], _ dataType: MLMultiArrayDataType, value: (Int) -> Double
    ) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: dataType)
        for index in 0..<array.count {
            array[index] = NSNumber(value: value(index))
        }
        return array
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
            }
        }
        .task {
            runner.recordLaunch()
        }
    }
}
