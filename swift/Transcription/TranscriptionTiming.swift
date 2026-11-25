import Foundation
import os

/// Times a part of a transcription and marks it as an interval in Instruments (Points of Interest), under the same name.
///
/// The signpost is outside the two clock reads, so it isn't counted in any part; its cost lands in "left over". When
/// Instruments isn't recording, a signpost does almost nothing.
enum PartTimer {
    private static let signposter = OSSignposter(subsystem: "com.dantrejo03.moonshinebenchmark", category: .pointsOfInterest)

    /// - Parameter index: which chunk or step this is, from 1; shown on the interval.
    static func measure<Result>(
        _ name: StaticString, index: Int = 1, _ work: () throws -> Result
    ) rethrows -> (result: Result, duration: Duration) {
        let interval = signposter.beginInterval(name, "\(index)")
        defer { signposter.endInterval(name, interval) }
        let start = ContinuousClock.now
        let result = try work()
        return (result, ContinuousClock.now - start)
    }

    /// The whole transcription as one interval, around all the others, to find each one in a recording.
    static func beginTranscription() -> OSSignpostIntervalState {
        signposter.beginInterval("transcription")
    }

    static func endTranscription(_ interval: OSSignpostIntervalState) {
        signposter.endInterval("transcription", interval)
    }
}

/// What a model version does between having the audio and starting the decoder's loop, in the order the parts run. Each
/// version uses the ones it has.
enum EncodingPart: CaseIterable, Sendable {
    /// Building the mask of real encoder frames, which the decoder takes too (baseline and V1 cached).
    case frameMask
    /// Padding the audio to 35 s as the encoder's input (baseline only).
    case paddingAudio
    /// EmbedderAccelerate: 5 ms frames, normalized (V1's versions only).
    case embedder
    /// AudioFrameReformatter: channels first, float16 (V1's versions only).
    case reformatting
    /// The inputs of one encoder call, after the parts above.
    case encoderInputs
    /// The encoder's Core ML prediction: one call, or one per chunk.
    case encoderPrediction
    /// Copying the chunk's kept frames into the decoder's input (V1's versions only).
    case joiningFrames
    /// DecoderPreparation: positions and mask, and the padded frames if the cross-attention cache is off (V1 stateful).
    case decoderPreparation
    /// CrossAttentionCache (V1 stateful with the cache on).
    case crossAttentionCache

    var name: StaticString {
        switch self {
        case .frameMask: "frame mask"
        case .paddingAudio: "padding audio"
        case .embedder: "embedder"
        case .reformatting: "reformatting"
        case .encoderInputs: "encoder inputs"
        case .encoderPrediction: "encoder prediction"
        case .joiningFrames: "joining frames"
        case .decoderPreparation: "decoder preparation"
        case .crossAttentionCache: "cross-attention cache"
        }
    }
}

/// How long one run of an EncodingPart took. A part that runs once per chunk has one entry per chunk.
struct EncodingPartDuration: Sendable {
    let part: EncodingPart
    let duration: Duration
}

/// One decoder step, cut into its parts.
struct DecoderStepTiming: Sendable {
    /// The token ids as an MLMultiArray, and the dictionary of the decoder's inputs.
    let buildingInputs: Duration
    /// decoder.prediction(from:).
    let prediction: Duration
    /// Fetching the logits and finding the highest score.
    let choosingToken: Duration

    var total: Duration { buildingInputs + prediction + choosingToken }
}

/// One transcription's results and its time, from audio in memory to the final token ids.
struct TimedTranscription: Sendable {
    let tokenIds: [Int32]
    let realEncoderFrameCount: Int
    /// Everything, start to end.
    let releaseToText: Duration
    /// Until the decoder's loop can start: the encoder frames, and for V1 stateful what is made from them once per clip.
    let audioToEncoderFrames: Duration
    let encodingParts: [EncodingPartDuration]
    let decoderSteps: [DecoderStepTiming]
    /// The first step's logits, as describeLayout(of:) describes them.
    let logitsLayout: String

    /// The decoder loop: every step and the loop around them.
    var decoding: Duration { releaseToText - audioToEncoderFrames }
    var encoderPredictionTotal: Duration { total(of: .encoderPrediction) }
    var decoderPredictionTotal: Duration { decoderSteps.map(\.prediction).reduce(.zero, +) }
    /// Everything outside the prediction calls of both models.
    var everythingElse: Duration { releaseToText - encoderPredictionTotal - decoderPredictionTotal }
    /// What no part covers, before the first decoder step and in the decoder loop.
    var encodingLeftOver: Duration { audioToEncoderFrames - encodingParts.map(\.duration).reduce(.zero, +) }
    var decodingLeftOver: Duration { decoding - decoderSteps.map(\.total).reduce(.zero, +) }

    func total(of part: EncodingPart) -> Duration {
        encodingParts.filter { $0.part == part }.map(\.duration).reduce(.zero, +)
    }

    func durations(of part: EncodingPart) -> [Duration] {
        encodingParts.filter { $0.part == part }.map(\.duration)
    }

    /// The parts this version ran, in the order they first ran.
    var partsInOrder: [EncodingPart] {
        EncodingPart.allCases.filter { part in encodingParts.contains { $0.part == part } }
    }
}

extension Duration {
    var milliseconds: Double {
        Double(components.seconds) * 1000 + Double(components.attoseconds) / 1e15
    }
}
