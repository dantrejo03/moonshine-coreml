import SwiftUI

/// Measures one model version on the watch: model load, then release-to-text time, its parts, memory and accuracy against
/// HF on fixed clips. Or logs which processor Core ML plans each operation for. One of the two per launch.
/// Each scheme builds this as its own app, with one version's packages. The V1DecoderLab scheme's app bundles the decoder
/// lab package instead and only times its decoder variants (DecoderLabRunner).
///
/// Launch arguments, for running it without taps:
///     -runAtLaunch             loads the model and runs every clip
///     -logComputePlanAtLaunch
@main
struct MoonshineBenchmarkApp: App {
    var body: some Scene {
        WindowGroup {
            if DecoderLabRunner.isInAppBundle {
                DecoderLabView()
            } else {
                BenchmarkView()
            }
        }
    }
}

struct BenchmarkView: View {
    @State private var runner = BenchmarkRunner()
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 8) {
                Text(runner.status)
                    .font(.footnote)
                if runner.canRun || runner.isRunning {
                    Button(runner.isRunning ? "Running…" : "Run all clips") {
                        Task { await runner.runAllClips() }
                    }
                    .disabled(!runner.canRun)
                } else if let modelVersion = runner.modelVersion {
                    // One choice per launch: relaunch the app for the other.
                    Button("Load \(modelVersion.description)") {
                        Task { await runner.load(modelVersion) }
                    }
                    .disabled(!runner.canChoose)
                    Button("Compute plan: \(modelVersion.description)") {
                        Task { await runner.logComputePlan(of: modelVersion) }
                    }
                    .disabled(!runner.canChoose)
                }
                ForEach(runner.clipSummaries) { clipSummary in
                    Text(clipSummary.screenDescription)
                        .font(.caption2)
                }
            }
        }
        .task {
            runner.recordLaunch()
            runner.findModelVersion()
            await runner.followLaunchArguments()
        }
        .onChange(of: scenePhase) { _, newScenePhase in
            runner.scenePhaseChanged(to: newScenePhase)
        }
    }
}
