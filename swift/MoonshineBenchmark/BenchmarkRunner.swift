import Foundation
import Observation
import os
import SwiftUI

/// Loads the chosen model version on request, one per launch, so model load time and memory are that version's alone.
/// Then on request transcribes every clip: one warm-up run, then timed runs. Or logs a version's compute plan instead.
///
/// Every measurement goes to the log as one line starting with "benchmark |", so the Xcode console can be filtered
/// to just these lines and pasted. A run during which the app left the foreground is marked invalid and left out of
/// the medians, since watchOS slows down or suspends apps that aren't frontmost.
@MainActor
@Observable
final class BenchmarkRunner {
    static let warmUpRunsPerClip = 1
    static let timedRunsPerClip = 5
    private static let logger = Logger(subsystem: "com.dantrejo03.moonshinebenchmark", category: "benchmark")
    private static let launchCountKey = "launchCountSinceInstall"
    /// Release is compiled optimized (-O) and Debug is not, which makes our own Swift far slower.
    #if DEBUG
    private static let buildConfiguration = "Debug"
    #else
    private static let buildConfiguration = "Release"
    #endif

    private(set) var status = "Choose a model to load, or its compute plan."
    private(set) var isRunning = false
    private(set) var clipSummaries: [ClipSummary] = []
    /// Nothing has been chosen in this launch yet.
    private(set) var canChoose = true
    var canRun: Bool { transcriber != nil && !isRunning }

    private var transcriber: Transcriber?
    private var clips: [BenchmarkClip] = []
    private var launchCount = 0
    private var hasTranscribedSinceLoad = false
    private var appIsInForeground = true
    private var appLeftForegroundDuringRun = false

    func recordLaunch() {
        // Deleting the app clears this count, so launch 1 is the first after an install.
        launchCount = UserDefaults.standard.integer(forKey: Self.launchCountKey) + 1
        UserDefaults.standard.set(launchCount, forKey: Self.launchCountKey)
        log("device \(DeviceConditions.deviceDescription()), \(Self.buildConfiguration) build, launch \(launchCount) since install, "
            + "low power mode \(DeviceConditions.lowPowerModeDescription()), "
            + "thermal \(DeviceConditions.thermalStateDescription())")
    }

    /// Launch arguments reach UserDefaults: "-runAtLaunch v1Cached" is the key runAtLaunch.
    func followLaunchArguments() async {
        if let modelVersion = modelVersionFromLaunchArgument("runAtLaunch") {
            await load(modelVersion)
            await runAllClips()
        } else if let modelVersion = modelVersionFromLaunchArgument("logComputePlanAtLaunch") {
            await logComputePlan(of: modelVersion)
        }
    }

    private func modelVersionFromLaunchArgument(_ argumentName: String) -> ModelVersion? {
        guard let value = UserDefaults.standard.string(forKey: argumentName) else {
            return nil
        }
        guard let modelVersion = ModelVersion(rawValue: value) else {
            fail("-\(argumentName) \(value) isn't a model version: "
                + ModelVersion.allCases.map(\.rawValue).joined(separator: ", "))
            return nil
        }
        return modelVersion
    }

    func load(_ modelVersion: ModelVersion) async {
        guard canChoose else {
            return
        }
        canChoose = false
        status = "Loading \(modelVersion)…"
        do {
            let (loadedTranscriber, loadedClips) = try await Task.detached(priority: .userInitiated) {
                (
                    try Transcriber(modelVersion: modelVersion, compiledModelsDirectory: try Self.compiledModelsDirectory()),
                    try BenchmarkClip.loadAllFromAppBundle()
                )
            }.value
            let loadDurations = loadedTranscriber.loadDurations
            log("model load, \(modelVersion), launch \(launchCount): "
                + "encoder \(formatToOneDecimal(loadDurations.encoder.milliseconds)) ms, "
                + "decoder \(formatToOneDecimal(loadDurations.decoder.milliseconds)) ms")
            log("memory after load: \(try DeviceConditions.memorySnapshot().logDescription)")
            transcriber = loadedTranscriber
            clips = loadedClips
            status = "\(modelVersion) loaded in \(formatToOneDecimal(loadDurations.total.milliseconds / 1000)) s. "
                + "Keep the screen awake while it runs."
        } catch {
            fail("loading \(modelVersion): \(error)")
        }
    }

    func runAllClips() async {
        guard let transcriber, !isRunning else {
            return
        }
        isRunning = true
        defer { isRunning = false }
        clipSummaries = []
        log("run start: \(transcriber.modelVersion), \(clips.count) clips, "
            + "\(Self.warmUpRunsPerClip) warm-up and \(Self.timedRunsPerClip) timed runs each, "
            + "low power mode \(DeviceConditions.lowPowerModeDescription()), "
            + "thermal \(DeviceConditions.thermalStateDescription())")
        do {
            for clip in clips {
                guard clip.audioSamples.count <= transcriber.modelVersion.maxSampleCount else {
                    log("skipped \(clip.utteranceId), \(formatToOneDecimal(clip.durationSeconds)) s: "
                        + "too long for \(transcriber.modelVersion)")
                    continue
                }
                var timedRuns: [ClipRun] = []
                for runIndex in 0..<(Self.warmUpRunsPerClip + Self.timedRunsPerClip) {
                    let isWarmUp = runIndex < Self.warmUpRunsPerClip
                    let runLabel = if !isWarmUp {
                        "timed \(runIndex - Self.warmUpRunsPerClip + 1)/\(Self.timedRunsPerClip)"
                    } else if !hasTranscribedSinceLoad {
                        "first after load"
                    } else {
                        "warm-up"
                    }
                    status = "\(clip.utteranceId): \(runLabel)"
                    let clipRun = try await runOnce(clip, on: transcriber)
                    hasTranscribedSinceLoad = true
                    log("run \(clip.utteranceId), \(formatToOneDecimal(clip.durationSeconds)) s, \(runLabel): "
                        + clipRun.logDescription)
                    log("parts \(clip.utteranceId), \(runLabel): " + clipRun.partsLogDescription)
                    if !isWarmUp {
                        timedRuns.append(clipRun)
                    }
                }
                let clipSummary = ClipSummary(clip: clip, timedRuns: timedRuns)
                for line in clipSummary.logDescriptions {
                    log(line)
                }
                log("memory after \(clipSummary.id): \(try DeviceConditions.memorySnapshot().logDescription)")
                clipSummaries.append(clipSummary)
            }
            log("run end: thermal \(DeviceConditions.thermalStateDescription())")
            status = "Done. Every number is in the log."
        } catch {
            fail("running \(transcriber.modelVersion): \(error)")
        }
    }

    func logComputePlan(of modelVersion: ModelVersion) async {
        guard canChoose else {
            return
        }
        canChoose = false
        status = "Asking Core ML for the compute plan of \(modelVersion)…"
        do {
            for packageName in modelVersion.packageNames {
                let report = try await ComputePlanReport.load(
                    packageName: packageName, compiledModelsDirectory: try Self.compiledModelsDirectory()
                )
                for line in report.logDescriptions {
                    log(line)
                }
            }
            status = "The compute plan is in the log. Relaunch to run a model."
        } catch {
            fail("compute plan of \(modelVersion): \(error)")
        }
    }

    func scenePhaseChanged(to scenePhase: ScenePhase) {
        appIsInForeground = scenePhase == .active
        if !appIsInForeground {
            appLeftForegroundDuringRun = true
        }
        if isRunning {
            log("app is now \(appIsInForeground ? "in the foreground" : "out of the foreground")")
        }
    }

    private func runOnce(_ clip: BenchmarkClip, on transcriber: Transcriber) async throws -> ClipRun {
        appLeftForegroundDuringRun = !appIsInForeground
        let thermalStateAtStart = DeviceConditions.thermalStateDescription()
        let transcription = try await transcriber.transcribe(clip.audioSamples)
        guard transcription.realEncoderFrameCount == clip.realEncoderFrameCount else {
            throw BenchmarkFailure("\(clip.utteranceId): \(transcription.realEncoderFrameCount) real encoder frames, "
                + "Python counts \(clip.realEncoderFrameCount)")
        }
        return ClipRun(
            transcription: transcription,
            differenceFromHuggingFace: clip.differenceFromHuggingFace(transcription.tokenIds),
            thermalStateAtStart: thermalStateAtStart,
            thermalStateAtEnd: DeviceConditions.thermalStateDescription(),
            stayedInForeground: !appLeftForegroundDuringRun
        )
    }

    nonisolated private static func compiledModelsDirectory() throws -> URL {
        guard let directory = Bundle.main.resourceURL else {
            throw BenchmarkFailure("the app has no resources folder")
        }
        return directory
    }

    private func fail(_ message: String) {
        status = "Failed: \(message)"
        log("FAILED \(message)")
    }

    private func log(_ line: String) {
        Self.logger.notice("benchmark | \(line, privacy: .public)")
    }
}
