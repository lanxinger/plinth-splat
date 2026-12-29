// Adapted for Plinth from Fabric-Project/Gossamer c299c893 (Apache-2.0).
// The layout matches the pinned FeatureFinder's keypoints and octaves.
constant int kHistogramSize = 128;

struct Keypoint {
    float x, y;
    float blur;  // In pixels of the octave
    float angle;
    uint octave;
    uint level;  // Of the blurred image to read
};

/// Matches `FeatureFinder.Octave` in Swift.
struct Octave {
    uint width, height;
    uint offset; // Of the first level, in floats
    uint index;
};

// Intersect each scan line with the rotated descriptor window. Leave a small
// margin for rounding and apply the original exact bounds in the inner loop.
template <typename Body> static void turnedGradients(device const float *image, int2 size, float2 center, int radius, float2 turn, Body body) {
    int2 middle = int2(round(center)), first = max(middle - radius, 1), end = min(middle + radius + 1, size - 1);
    float2 slopes = float2(-turn.y, turn.x) / select(turn, float2(1e-9f), abs(turn) < 1e-9f), reach = 2.51f / max(abs(turn), 1e-9f);
    int x = 0, last = 0, y = first.y - 1;
    while (true) {
        if (x >= last) {
            if (++y >= end.y) { return; }
            float2 centers = slopes * (y - center.y);
            float2 from = centers - reach, to = centers + reach;
            // Clamp before integer conversion even for nearly axis-aligned descriptors.
            x = max(first.x, int(clamp(max(from.x, from.y) + center.x, -1.0f, float(size.x))));
            last = min(end.x, int(clamp(min(to.x, to.y) + center.x, -1.0f, float(size.x))) + 1);
            continue;
        }
        int i = y * size.x + x;
        float2 gradient = float2(image[i + 1] - image[i - 1], image[i + size.x] - image[i - size.x]);
        if (any(gradient != 0)) { body(float2(x, y) - center, gradient); } // atan2(0, 0) is not a number here
        x++;
    }
}

/// 4 x 4 cells of 8 gradient directions, relative to the keypoint's own direction and size, with the square root taken
/// (Arandjelovic and Zisserman, 2012).
kernel void plinthDescriptors(device const float *pyramid [[buffer(0)]], constant Octave *octaves [[buffer(1)]],
                              device const Keypoint *keypoints [[buffer(2)]], device uchar *output [[buffer(3)]],
                              uint id [[thread_position_in_grid]]) {
    Keypoint k = keypoints[id];
    Octave octave = octaves[k.octave];
    int2 size = int2(octave.width, octave.height);
    // Send all out-of-window corners to one extra cell. This keeps the original
    // interpolation arithmetic branch-free without storing a full 6 x 6 grid.
    float bins[kHistogramSize + 8] = {};
    float cell = 3 * k.blur, c = cos(k.angle) / cell, s = sin(k.angle) / cell;
    int radius = min(int(ceil(cell * 2.5f * M_SQRT2_F)), max(size.x, size.y));
    turnedGradients(pyramid + octave.offset + k.level * size.x * size.y, size, float2(k.x, k.y), radius, float2(c, s), [&](float2 d, float2 g) {
        float2 at = float2(c * d.x + s * d.y, -s * d.x + c * d.y), place = at + 2.5f;
        if (any(place < 0) || any(place >= 5)) { return; } // After adding, which may round up to 5
        float weight = length(g) * exp(-dot(at, at) / 8), turn = (atan2(g.y, g.x) - k.angle) / (2 * M_PI_F);
        float3 where = float3(place, (turn - floor(turn)) * 8);
        int3 low = int3(where);
        float3 f = where - float3(low);
        for (int corner = 0; corner < 4; corner++) {
            int2 step = int2(corner & 1, corner >> 1);
            int2 to = low.xy + step - 1;
            float amount = weight * (step.x ? f.x : 1 - f.x) * (step.y ? f.y : 1 - f.y);
            int first = (any(to < 0) || any(to > 3)) ? kHistogramSize : (to.y * 4 + to.x) * 8;
            bins[first + low.z % 8] += amount * (1 - f.z);
            bins[first + (low.z + 1) % 8] += amount * f.z;
        }
    });
    // Limiting single directions makes lighting changes matter less.
    float squares = 0, sum = 0;
    for (int i = 0; i < kHistogramSize; i++) { squares += bins[i] * bins[i]; }
    float limit = 0.2f * sqrt(squares);
    for (int i = 0; i < kHistogramSize; i++) { sum += min(bins[i], limit); }
    sum = max(sum, 1e-12f);
    device uchar *own = output + id * 128;
    for (int i = 0; i < kHistogramSize; i++) { own[i] = uchar(min(512 * sqrt(min(bins[i], limit) / sum), 255.0f)); }
}
