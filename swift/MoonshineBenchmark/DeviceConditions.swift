import Foundation
import os

/// What the watch was like during a measurement, so later runs can be compared fairly.
enum DeviceConditions {
    /// For example "Watch7,4, Version 26.3 (Build 23S5)".
    static func deviceDescription() -> String {
        var systemInformation = utsname()
        uname(&systemInformation)
        let hardwareModelIdentifier = withUnsafeBytes(of: &systemInformation.machine) { bytes in
            String(decoding: bytes.prefix(while: { $0 != 0 }), as: UTF8.self)
        }
        return "\(hardwareModelIdentifier), \(ProcessInfo.processInfo.operatingSystemVersionString)"
    }

    static func thermalStateDescription() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }

    static func lowPowerModeDescription() -> String {
        ProcessInfo.processInfo.isLowPowerModeEnabled ? "on" : "off"
    }

    static func memorySnapshot() throws -> MemorySnapshot {
        var virtualMemoryInformation = task_vm_info_data_t()
        var informationCount = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size
        )
        let result = withUnsafeMutablePointer(to: &virtualMemoryInformation) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(informationCount)) { integerPointer in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), integerPointer, &informationCount)
            }
        }
        guard result == KERN_SUCCESS else {
            throw BenchmarkFailure("task_info failed with \(result)")
        }
        return MemorySnapshot(
            footprintBytes: virtualMemoryInformation.phys_footprint,
            peakFootprintBytes: UInt64(virtualMemoryInformation.ledger_phys_footprint_peak),
            availableBytes: UInt64(os_proc_available_memory())
        )
    }
}

/// The memory watchOS counts against the app's limit. Footprint plus available is the limit itself.
struct MemorySnapshot: Sendable {
    let footprintBytes: UInt64
    /// The highest footprint since the app launched.
    let peakFootprintBytes: UInt64
    /// How much more the app can use before watchOS stops it.
    let availableBytes: UInt64

    var logDescription: String {
        "footprint \(Self.megabytes(footprintBytes)) MB, peak since launch \(Self.megabytes(peakFootprintBytes)) MB, "
            + "available before the limit \(Self.megabytes(availableBytes)) MB"
    }

    private static func megabytes(_ byteCount: UInt64) -> String {
        String(format: "%.0f", Double(byteCount) / 1_000_000)
    }
}
