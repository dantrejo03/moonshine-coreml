import CoreML

/// Which processor Core ML plans each operation of one package for, on this device, with the benchmark's compute units.
///
/// A plan, not a measurement. It describes the package's default shape, and for the decoders that is one token: in stage
/// 8's trace only step 1, which has that shape, ran on the Neural Engine, and every later step ran on the CPU.
struct ComputePlanReport: Sendable {
    private static let operationsPerLogLine = 8

    let packageName: String
    let operationCountByProcessor: [String: Int]
    /// Operations planned for the CPU, as "operator (output name)".
    let cpuOperations: [String]

    nonisolated static func load(packageName: String, compiledModelsDirectory: URL) async throws -> ComputePlanReport {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        let url = try ModelVersion.compiledModelURL(named: packageName, in: compiledModelsDirectory)
        let computePlan = try await MLComputePlan.load(contentsOf: url, configuration: configuration)
        guard case .program(let program) = computePlan.modelStructure, let mainFunction = program.functions["main"] else {
            throw BenchmarkFailure("\(packageName) isn't an ML program with a main function")
        }
        var operationCountByProcessor: [String: Int] = [:]
        var cpuOperations: [String] = []
        for operation in allOperations(in: mainFunction.block) {
            // Constants, and whatever else Core ML doesn't plan, have no usage.
            guard let usage = computePlan.deviceUsage(for: operation) else {
                continue
            }
            let processorName = switch usage.preferred {
            case .cpu: "CPU"
            case .gpu: "GPU"
            case .neuralEngine: "Neural Engine"
            @unknown default: "unknown"
            }
            operationCountByProcessor[processorName, default: 0] += 1
            if processorName == "CPU" {
                cpuOperations.append("\(operation.operatorName) (\(operation.outputs.map(\.name).joined(separator: " ")))")
            }
        }
        return ComputePlanReport(
            packageName: packageName, operationCountByProcessor: operationCountByProcessor, cpuOperations: cpuOperations
        )
    }

    private static func allOperations(
        in block: MLModelStructure.Program.Block
    ) -> [MLModelStructure.Program.Operation] {
        block.operations.flatMap { operation in [operation] + operation.blocks.flatMap { allOperations(in: $0) } }
    }

    var logDescriptions: [String] {
        let counts = operationCountByProcessor.sorted { $0.key < $1.key }.map { "\($0.key) \($0.value)" }
        let header = "compute plan \(packageName), operations at the default shape (a decoder: 1 token only): "
            + counts.joined(separator: ", ")
        let cpuLines = stride(from: 0, to: cpuOperations.count, by: Self.operationsPerLogLine).map { firstIndex in
            let lastIndex = min(firstIndex + Self.operationsPerLogLine, cpuOperations.count)
            return "compute plan \(packageName), on the CPU \(firstIndex + 1)-\(lastIndex): "
                + cpuOperations[firstIndex..<lastIndex].joined(separator: ", ")
        }
        return [header] + cpuLines
    }
}
