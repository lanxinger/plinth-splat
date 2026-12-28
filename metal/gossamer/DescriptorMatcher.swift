import Metal

/// Compares every descriptor pair once. The existing matcher still applies
/// the angular ratio and mutual checks to the resulting records.
struct PlinthDescriptorMatcher {
    let tiles, winners, crossCheck: MTLComputePipelineState
    private enum PipelineError: Error { case unsupportedSIMDWidth }

    init(pipeline: (String) throws -> MTLComputePipelineState) throws {
        tiles = try pipeline("descriptorTiles")
        // The entire tile, including the shared-memory barrier, must fit in one SIMD group.
        guard tiles.threadExecutionWidth == 32 else { throw PipelineError.unsupportedSIMDWidth }
        winners = try pipeline("descriptorWinners")
        crossCheck = try pipeline("descriptorCrossCheck")
    }

    static func padded(_ count: Int) -> Int { (count + 31) & ~31 }

    // Pack four neighboring 8 x 8 matrices together for every eight channels.
    // The last group of 32 features is zero-padded, independently per photo.
    static func pack(_ bytes: [UInt8], into dst: UnsafeMutablePointer<UInt16>, lookup: [UInt16]) {
        let count = bytes.count / 128
        for row in 0..<padded(count) {
            let start = (row / 32) * 4096 + (row % 32) * 8
            for k in 0..<16 {
                let target = dst + start + k * 256
                if row < count {
                    for j in 0..<8 { target[j] = lookup[Int(bytes[row * 128 + k * 8 + j])] }
                } else {
                    target.initialize(repeating: 0, count: 8)
                }
            }
        }
    }

    // For each 32 x 32 tile, 32 row and 32 column summaries of two UInt32s.
    // The remaining scratch holds the final column records for this pair.
    static func columnOffset(_ n: Int, _ m: Int) -> Int { padded(n) * padded(m) / 2 }

    func scratchBytes(_ n: Int, _ m: Int, stride: Int) -> Int {
        Self.columnOffset(n, m) + m * stride
    }

    func encode(_ encoder: MTLComputeCommandEncoder, descriptors: MTLBuffer, first: Int, second: Int,
                n: Int, m: Int, scratch: MTLBuffer, output: MTLBuffer, rows: Int, stride: Int) {
        let height = Self.padded(n), width = Self.padded(m)
        var size = SIMD2(UInt32(n), UInt32(m))
        encoder.setComputePipelineState(tiles)
        encoder.setBuffer(descriptors, offset: first, index: 0)
        encoder.setBuffer(descriptors, offset: second, index: 1)
        encoder.setBuffer(scratch, offset: 0, index: 2)
        encoder.setBytes(&size, length: MemoryLayout.stride(ofValue: size), index: 3)
        encoder.dispatchThreadgroups(MTLSize(width: width / 32, height: height / 32, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        let group = MTLSize(width: 64, height: 1, depth: 1)
        encoder.setComputePipelineState(winners)
        encoder.setBuffer(output, offset: rows, index: 4)
        encoder.setBuffer(scratch, offset: Self.columnOffset(n, m), index: 5)
        encoder.dispatchThreads(MTLSize(width: height + width, height: 1, depth: 1), threadsPerThreadgroup: group)

        // Preserve the record layout used by the original CPU ratio tests.
        encoder.setComputePipelineState(crossCheck)
        encoder.setBuffer(output, offset: rows + n * stride, index: 6)
        encoder.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: group)
    }
}
