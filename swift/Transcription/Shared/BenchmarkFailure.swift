/// Something the benchmark can't go on with, said in one sentence for the log.
struct BenchmarkFailure: Error, CustomStringConvertible {
    let description: String

    init(_ description: String) {
        self.description = description
    }
}
