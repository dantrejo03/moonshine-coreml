import Foundation

/// One clip the benchmark transcribes, with HF generate()'s token ids for it.
///
/// The clips come from the watch_benchmark folder that scripts/export_watch_benchmark_clips.py
/// writes: the tests' 5 clips spread by length, from 1.3 s to 35 s, and one of 15.0 s.
struct BenchmarkClip: Sendable {
    let utteranceId: String
    let audioSamples: [Float]
    let realEncoderFrameCount: Int
    let huggingFaceTokenIds: [Int32]

    var durationSeconds: Double { Double(audioSamples.count) / Double(MoonshineModel.sampleRate) }

    static func loadAllFromAppBundle() throws -> [BenchmarkClip] {
        let clipListURL = try bundledFileURL(named: "clips.json")
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let clipList = try decoder.decode(ExportedClipList.self, from: Data(contentsOf: clipListURL))
        return try clipList.clips.map { exportedClip in
            let audioData = try Data(contentsOf: try bundledFileURL(named: exportedClip.audioFileName))
            var audioSamples = [Float](repeating: 0, count: audioData.count / MemoryLayout<Float>.size)
            _ = audioSamples.withUnsafeMutableBytes { audioData.copyBytes(to: $0) }
            guard audioSamples.count == exportedClip.sampleCount else {
                throw BenchmarkFailure("\(exportedClip.audioFileName) has \(audioSamples.count) samples, clips.json says \(exportedClip.sampleCount)")
            }
            return BenchmarkClip(
                utteranceId: exportedClip.utteranceId,
                audioSamples: audioSamples,
                realEncoderFrameCount: exportedClip.realEncoderFrameCount,
                huggingFaceTokenIds: exportedClip.huggingFaceTokenIds
            )
        }
    }

    /// nil if the token ids are exactly HF's. Otherwise where they part, counting the start token as position 0.
    func differenceFromHuggingFace(_ tokenIds: [Int32]) -> String? {
        if tokenIds == huggingFaceTokenIds {
            return nil
        }
        let firstDifference = zip(tokenIds, huggingFaceTokenIds).enumerated()
            .first(where: { _, tokenIdPair in tokenIdPair.0 != tokenIdPair.1 })?.offset
        guard let firstDifference else {
            return "one is a prefix of the other: watch \(tokenIds.count) tokens, HF \(huggingFaceTokenIds.count)"
        }
        return "parts at position \(firstDifference) of \(huggingFaceTokenIds.count): "
            + "watch \(tokenIds[firstDifference]), HF \(huggingFaceTokenIds[firstDifference])"
    }

    private static func bundledFileURL(named fileName: String) throws -> URL {
        guard let url = Bundle.main.url(forResource: fileName, withExtension: nil, subdirectory: "watch_benchmark") else {
            throw BenchmarkFailure("watch_benchmark/\(fileName) is missing from the app; run scripts/export_watch_benchmark_clips.py")
        }
        return url
    }
}

private struct ExportedClipList: Decodable {
    let clips: [ExportedClip]
}

private struct ExportedClip: Decodable {
    let utteranceId: String
    let audioFileName: String
    let sampleCount: Int
    let realEncoderFrameCount: Int
    let huggingFaceTokenIds: [Int32]
}
