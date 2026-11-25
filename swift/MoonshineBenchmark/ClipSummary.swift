import Foundation

/// Milliseconds and seconds in the log, to one decimal.
func formatToOneDecimal(_ value: Double) -> String {
    String(format: "%.1f", value)
}

/// For parts expected well under 1 ms.
func formatToTwoDecimals(_ value: Double) -> String {
    String(format: "%.2f", value)
}

struct ClipRun {
    let transcription: TimedTranscription
    /// nil when the token ids are exactly HF generate()'s.
    let differenceFromHuggingFace: String?
    let thermalStateAtStart: String
    let thermalStateAtEnd: String
    let stayedInForeground: Bool

    var logDescription: String {
        "release to text \(formatToOneDecimal(transcription.releaseToText.milliseconds)) ms "
            + "= audio to encoder frames \(formatToOneDecimal(transcription.audioToEncoderFrames.milliseconds)) "
            + "+ decoding \(formatToOneDecimal(transcription.decoding.milliseconds)) | "
            + "encoder \(formatToOneDecimal(transcription.encoderPredictionTotal.milliseconds)) "
            + "(\(transcription.durations(of: .encoderPrediction).count) calls), "
            + "decoder \(formatToOneDecimal(transcription.decoderPredictionTotal.milliseconds)) "
            + "(\(transcription.decoderSteps.count) steps), "
            + "everything else \(formatToOneDecimal(transcription.everythingElse.milliseconds)) | "
            + "\(transcription.tokenIds.count) tokens, HF \(differenceFromHuggingFace ?? "identical") | "
            + "thermal \(thermalStateAtStart) to \(thermalStateAtEnd) | "
            + (stayedInForeground ? "valid" : "INVALID: the app left the foreground")
    }

    /// Release to text, cut into every part. Parts that run once per chunk or step are summed.
    var partsLogDescription: String {
        let encodingParts = transcription.partsInOrder.map { part in
            "\(part.name) \(formatToOneDecimal(transcription.total(of: part).milliseconds))"
        }
        let decoderParts = DecoderStepPart.allCases.map { part in
            "\(part.name) \(formatToOneDecimal(transcription.decoderSteps.map(part.duration).reduce(.zero, +).milliseconds))"
        }
        return "audio to encoder frames = " + encodingParts.joined(separator: " + ")
            + " + left over \(formatToOneDecimal(transcription.encodingLeftOver.milliseconds)) | "
            + "decoding = " + decoderParts.joined(separator: " + ")
            + " + left over \(formatToOneDecimal(transcription.decodingLeftOver.milliseconds))"
    }
}

/// The parts of a decoder step, for the log.
enum DecoderStepPart: CaseIterable {
    case buildingInputs, prediction, choosingToken

    var name: String {
        switch self {
        case .buildingInputs: "building inputs"
        case .prediction: "prediction"
        case .choosingToken: "choosing token"
        }
    }

    func duration(_ step: DecoderStepTiming) -> Duration {
        switch self {
        case .buildingInputs: step.buildingInputs
        case .prediction: step.prediction
        case .choosingToken: step.choosingToken
        }
    }
}

/// One clip's timed runs, summarized over the valid ones.
struct ClipSummary: Identifiable {
    /// Lines of decoder steps or encoder chunks: the system log cuts off very long lines.
    static let valuesPerLogLine = 40

    let id: String
    private let durationSeconds: Double
    private let tokenCount: Int
    private let timedRunCount: Int
    private let validTranscriptions: [TimedTranscription]
    /// Each distinct way a run's token ids differed from HF's, from every timed run, valid or not.
    private let differencesFromHuggingFace: [String]

    init(clip: BenchmarkClip, timedRuns: [ClipRun]) {
        id = clip.utteranceId
        durationSeconds = clip.durationSeconds
        tokenCount = timedRuns.last?.transcription.tokenIds.count ?? 0
        timedRunCount = timedRuns.count
        validTranscriptions = timedRuns.filter(\.stayedInForeground).map(\.transcription)
        var differences: [String] = []
        for difference in timedRuns.compactMap(\.differenceFromHuggingFace) where !differences.contains(difference) {
            differences.append(difference)
        }
        differencesFromHuggingFace = differences
    }

    private func statistics(_ value: (TimedTranscription) -> Duration) -> MillisecondStatistics? {
        MillisecondStatistics(validTranscriptions.map { value($0).milliseconds })
    }

    var logDescriptions: [String] {
        let header = "\(id), \(formatToOneDecimal(durationSeconds)) s, \(tokenCount) tokens, "
            + "\(validTranscriptions.count) of \(timedRunCount) timed runs valid: "
        guard let releaseToText = statistics(\.releaseToText), let lastTranscription = validTranscriptions.last,
              let audioToEncoderFrames = statistics(\.audioToEncoderFrames), let decoding = statistics(\.decoding),
              let encoderPrediction = statistics(\.encoderPredictionTotal),
              let decoderPrediction = statistics(\.decoderPredictionTotal),
              let everythingElse = statistics(\.everythingElse),
              let encodingLeftOver = statistics(\.encodingLeftOver), let decodingLeftOver = statistics(\.decodingLeftOver)
        else {
            return ["summary " + header + "no valid runs to summarize"]
        }
        let accuracy = differencesFromHuggingFace.isEmpty
            ? "identical on every timed run" : differencesFromHuggingFace.joined(separator: "; ")
        let encodingParts = lastTranscription.partsInOrder.compactMap { part in
            statistics { $0.total(of: part) }.map { "\(part.name) \(formatToOneDecimal($0.median))" }
        }
        let decoderPartsPerStep = DecoderStepPart.allCases.compactMap { part in
            MillisecondStatistics(validTranscriptions.map { transcription in
                transcription.decoderSteps.map { part.duration($0).milliseconds }.reduce(0, +)
                    / Double(transcription.decoderSteps.count)
            }).map { "\(part.name) \(formatToTwoDecimals($0.median))" }
        }
        return [
            "summary " + header
                + "release to text \(releaseToText.logDescription), "
                + "audio to encoder frames \(audioToEncoderFrames.logDescription), decoding \(decoding.logDescription) | "
                + "encoder \(encoderPrediction.logDescription), decoder \(decoderPrediction.logDescription), "
                + "everything else \(everythingElse.logDescription) | HF \(accuracy)",
            "parts summary " + header + "median ms: audio to encoder frames = " + encodingParts.joined(separator: " + ")
                + " + left over \(formatToOneDecimal(encodingLeftOver.median)) | decoding, per step: "
                + decoderPartsPerStep.joined(separator: " + ")
                + "; left over in all \(formatToOneDecimal(decodingLeftOver.median)) | "
                + "logits \(lastTranscription.logitsLayout)",
        ] + perChunkLogDescriptions + perStepLogDescriptions
    }

    /// For each encoder call, the median of its inputs, prediction and joining over the valid runs.
    private var perChunkLogDescriptions: [String] {
        let chunkCount = validTranscriptions.first?.durations(of: .encoderPrediction).count ?? 0
        guard chunkCount > 1 else {
            return []
        }
        return [EncodingPart.encoderInputs, .encoderPrediction, .joiningFrames].flatMap { part in
            // joiningFrames has one more entry: zeroing the frames, before the first chunk.
            let firstChunkEntry = part == .joiningFrames ? 1 : 0
            let medians = (0..<chunkCount).compactMap { chunkIndex in
                MillisecondStatistics(validTranscriptions.map {
                    $0.durations(of: part)[firstChunkEntry + chunkIndex].milliseconds
                })?.median
            }
            return Self.logLines(title: "encoder chunks, \(part.name) \(id), median ms, chunks", values: medians)
        }
    }

    private var perStepLogDescriptions: [String] {
        DecoderStepPart.allCases.filter { $0 != .buildingInputs }.flatMap { part in
            Self.logLines(
                title: "decoder steps, \(part.name) \(id), median ms, steps",
                values: medianPerStep { part.duration($0) }
            )
        }
    }

    /// For each decoder step, the median over the runs that reached it.
    private func medianPerStep(_ duration: (DecoderStepTiming) -> Duration) -> [Double] {
        let longestStepCount = validTranscriptions.map(\.decoderSteps.count).max() ?? 0
        return (0..<longestStepCount).compactMap { stepIndex in
            MillisecondStatistics(
                validTranscriptions.filter { $0.decoderSteps.count > stepIndex }
                    .map { duration($0.decoderSteps[stepIndex]).milliseconds }
            )?.median
        }
    }

    private static func logLines(title: String, values: [Double]) -> [String] {
        stride(from: 0, to: values.count, by: valuesPerLogLine).map { firstIndex in
            let lastIndex = min(firstIndex + valuesPerLogLine, values.count) - 1
            let formattedValues = values[firstIndex...lastIndex].map { formatToOneDecimal($0) }
            return "\(title) \(firstIndex + 1)-\(lastIndex + 1): " + formattedValues.joined(separator: " ")
        }
    }

    var screenDescription: String {
        let releaseToTextDescription = statistics(\.releaseToText).map { "\(String(format: "%.0f", $0.median)) ms" } ?? "no valid runs"
        let accuracy = differencesFromHuggingFace.isEmpty ? "same as HF" : "differs from HF"
        return "\(formatToOneDecimal(durationSeconds)) s, \(tokenCount) tokens: \(releaseToTextDescription), \(accuracy)"
    }
}

struct MillisecondStatistics {
    let median: Double
    let minimum: Double
    let maximum: Double

    init?(_ values: [Double]) {
        guard !values.isEmpty else {
            return nil
        }
        let sortedValues = values.sorted()
        let middleIndex = sortedValues.count / 2
        median = sortedValues.count.isMultiple(of: 2)
            ? (sortedValues[middleIndex - 1] + sortedValues[middleIndex]) / 2
            : sortedValues[middleIndex]
        minimum = sortedValues[0]
        maximum = sortedValues[sortedValues.count - 1]
    }

    var logDescription: String {
        "median \(formatToOneDecimal(median)) ms (\(formatToOneDecimal(minimum)) to \(formatToOneDecimal(maximum)))"
    }
}
