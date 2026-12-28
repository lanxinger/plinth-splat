import Metal

/// Compares every descriptor pair once. The existing matcher still applies
/// the angular ratio and mutual checks to the resulting records.
struct PlinthDescriptorMatcher {
    private let preparePair: MTLComputePipelineState?
    private let tiles, winners, crossCheck: MTLComputePipelineState
    private enum PipelineError: Error { case unsupportedSIMDWidth }

    var usesTranspose: Bool { preparePair != nil }
    var bytesPerRow: Int { usesTranspose ? 128 : 256 }

    init(pipeline: (String) throws -> MTLComputePipelineState) throws {
        // Select a compatible pair of kernels before allocating the descriptor bank.
        // Older shader libraries can still use the original CPU-packed layout.
        if let prepare = try? pipeline("descriptorPreparePair"), prepare.threadExecutionWidth == 32,
           let prepared = try? pipeline("descriptorTilesTransposed"), prepared.threadExecutionWidth == 32 {
            preparePair = prepare
            tiles = prepared
        } else {
            preparePair = nil
            tiles = try pipeline("descriptorTiles")
            guard tiles.threadExecutionWidth == 32 else { throw PipelineError.unsupportedSIMDWidth }
        }
        winners = try pipeline("descriptorWinners")
        crossCheck = try pipeline("descriptorCrossCheck")
    }

    static func padded(_ count: Int) -> Int { (count + 31) & ~31 }

    // Pad each photo independently, so the final tile cannot read the next photo.
    func pack(_ bytes: [UInt8], into destination: UnsafeMutableRawPointer, lookup: [UInt16]) {
        precondition(bytes.count.isMultiple(of: 128))
        let count = bytes.count / 128
        let height = Self.padded(count)
        if usesTranspose {
            bytes.withUnsafeBytes { source in
                if let base = source.baseAddress { destination.copyMemory(from: base, byteCount: bytes.count) }
            }
            let padding = (height - count) * bytesPerRow
            if padding > 0 { (destination + bytes.count).initializeMemory(as: UInt8.self, repeating: 0, count: padding) }
            return
        }

        // Legacy layout groups four adjacent 8 x 8 matrices per eight channels.
        let dst = destination.assumingMemoryBound(to: UInt16.self)
        for row in 0..<height {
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
    // The two expanded operands and final column records use the same space
    // at different times. Dispatches on this encoder run in order.
    static func columnOffset(_ n: Int, _ m: Int) -> Int { padded(n) * padded(m) / 2 }

    func scratchBytes(_ n: Int, _ m: Int, stride: Int) -> Int {
        let operands = usesTranspose ? (Self.padded(n) + Self.padded(m)) * 256 : 0
        return Self.columnOffset(n, m) + max(operands, m * stride)
    }

    func encode(_ encoder: MTLComputeCommandEncoder, descriptors: MTLBuffer, first: Int, second: Int,
                n: Int, m: Int, scratch: MTLBuffer, output: MTLBuffer, rows: Int, stride: Int) {
        let height = Self.padded(n), width = Self.padded(m)
        let workspace = Self.columnOffset(n, m)
        let simd = MTLSize(width: 32, height: 1, depth: 1)
        var size = SIMD2(UInt32(n), UInt32(m))
        encoder.setBuffer(descriptors, offset: first, index: 0)
        encoder.setBuffer(descriptors, offset: second, index: 1)
        encoder.setBytes(&size, length: MemoryLayout.stride(ofValue: size), index: 3)
        if let preparePair {
            encoder.setComputePipelineState(preparePair)
            encoder.setBuffer(scratch, offset: workspace, index: 2)
            // Each SIMD group expands 32 rows of eight channels on both sides.
            let blocks = max(height, width) / 32 * 16
            encoder.dispatchThreadgroups(MTLSize(width: blocks, height: 1, depth: 1), threadsPerThreadgroup: simd)
            encoder.setBuffer(scratch, offset: workspace, index: 0)
            encoder.setBuffer(scratch, offset: workspace + height * 256, index: 1)
        }
        encoder.setComputePipelineState(tiles)
        encoder.setBuffer(scratch, offset: 0, index: 2)
        encoder.dispatchThreadgroups(MTLSize(width: width / 32, height: height / 32, depth: 1),
                                     threadsPerThreadgroup: simd)

        let group = MTLSize(width: 64, height: 1, depth: 1)
        encoder.setComputePipelineState(winners)
        encoder.setBuffer(output, offset: rows, index: 4)
        encoder.setBuffer(scratch, offset: workspace, index: 5)
        encoder.dispatchThreads(MTLSize(width: height + width, height: 1, depth: 1), threadsPerThreadgroup: group)

        // Preserve the record layout used by the original CPU ratio tests.
        encoder.setComputePipelineState(crossCheck)
        encoder.setBuffer(output, offset: rows + n * stride, index: 6)
        encoder.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: group)
    }
}
