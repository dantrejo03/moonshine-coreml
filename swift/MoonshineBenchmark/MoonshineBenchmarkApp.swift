import SwiftUI

/// Measures one model version on the watch: model load, then release-to-text time, its parts, memory and accuracy against
/// HF on fixed clips. Or logs which processor Core ML plans each operation for. One of the two per launch.
///
/// Launch arguments, for running it without taps:
///     -runAtLaunch baseline|v1Cached             loads the version and runs every clip
///     -logComputePlanAtLaunch baseline|v1Cached
@main
struct MoonshineBenchmarkApp: App {
    var body: some Scene {
        WindowGroup {
            BenchmarkView()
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
                } else {
                    // One choice per launch: relaunch the app for another.
                    ForEach(ModelVersion.allCases, id: \.self) { modelVersion in
                        Button("Load \(modelVersion.description)") {
                            Task { await runner.load(modelVersion) }
                        }
                        .disabled(!runner.canChoose)
                    }
                    ForEach(ModelVersion.allCases, id: \.self) { modelVersion in
                        Button("Compute plan: \(modelVersion.description)") {
                            Task { await runner.logComputePlan(of: modelVersion) }
                        }
                        .disabled(!runner.canChoose)
                    }
                }
                ForEach(runner.clipSummaries) { clipSummary in
                    Text(clipSummary.screenDescription)
                        .font(.caption2)
                }
            }
        }
        .task {
            runner.recordLaunch()
            await runner.followLaunchArguments()
        }
        .onChange(of: scenePhase) { _, newScenePhase in
            runner.scenePhaseChanged(to: newScenePhase)
        }
    }
}
