// Same separable Gaussian as Features.metal. Share the weight and address
// calculation for two neighbouring pixels without changing tap order.
kernel void plinthBlurPairs(device const float *input [[buffer(0)]],
                            constant uint2 &size [[buffer(1)]],
                            constant int &radius [[buffer(2)]],
                            constant float *weights [[buffer(3)]],
                            constant int2 &direction [[buffer(4)]],
                            device float *output [[buffer(5)]],
                            uint2 id [[thread_position_in_grid]]) {
    uint x = 2 * id.x;
    int center = direction.x ? x : id.y;
    int end = direction.x ? size.x - 1 : size.y;
    uint offset = id.y * size.x + x;
    if (x + 1 < size.x && center >= radius && center + radius < end) {
        // Odd row widths and pyramid offsets can start a pair on a 4-byte boundary.
        int stride = direction.x ? 1 : int(size.x);
        float2 sum = 0;
        #pragma clang loop unroll_count(4)
        for (int k = -radius; k <= radius; ++k) {
            device const float *tap = input + offset + k * stride;
            sum += weights[k + radius] * float2(*reinterpret_cast<device const packed_float2 *>(tap));
        }
        *reinterpret_cast<device packed_float2 *>(output + offset) = packed_float2(sum);
        return;
    }

    // Clamp each sample independently at edges, including an unpaired last pixel.
    for (uint i = 0; i < 2 && x + i < size.x; ++i) {
        float sum = 0;
        for (int k = -radius; k <= radius; ++k) {
            int2 at = clamp(int2(x + i, id.y) + k * direction, int2(0), int2(size) - 1);
            sum += weights[k + radius] * input[at.y * size.x + at.x];
        }
        output[offset + i] = sum;
    }
}
