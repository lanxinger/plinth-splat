#include "metal/common/exporters.h"
#include "metal/shaders/shader_types.h"

#include <zlib.h>
#include <zstd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace igs_metal {
namespace {

constexpr float kShC0 = 0.28209479177387814f;
constexpr float kSpzColorScale = 0.15f;
constexpr uint32_t kSpzMagic = 0x5053474Eu;  // "NGSP" little-endian
constexpr uint8_t kSpzAntialiased = 1;
constexpr uint8_t kMaxFractionalBits = 24;

// https://github.com/nianticlabs/spz#file-format
// The legacy gzip header ends just before toc_offset, with num_streams reserved.
struct SpzHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_points;
    uint8_t sh_degree;
    uint8_t fractional_bits;
    uint8_t flags;
    uint8_t num_streams;
    uint32_t toc_offset;
    uint8_t reserved[12];
};
struct SpzTocEntry {
    uint64_t compressed;
    uint64_t uncompressed;
};
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(SpzHeader) == 32 && offsetof(SpzHeader, toc_offset) == 16);
static_assert(sizeof(SpzTocEntry) == 16);

using SpzStreams = std::array<std::vector<uint8_t>, 6>;
using SpzToc = std::array<SpzTocEntry, 6>;

// Plinth / PLY is right-down-forward. SPZ is right-up-back. A half-turn
// about X flips Y and Z in positions and quaternions, and these real SH terms.
constexpr float kSpzShSign[IGS_SH4_REST_COEFFS] = {
    -1, -1, 1,  -1, 1, 1, -1, 1,  -1, 1, -1, -1, 1, -1, 1,
    // Match nianticlabs/spz coordinateConverter.flipSh[23] (= y) on the wire.
    -1, 1, -1, 1, 1, -1, 1, -1, -1
};

inline float sigmoidf_safe(float x) {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline float inv_sigmoidf_safe(float p) {
    const float c = std::clamp(p, 1.0f / 510.0f, 1.0f - 1.0f / 510.0f);
    return std::log(c / (1.0f - c));
}

inline uint8_t to_u8(float v) {
    return static_cast<uint8_t>(std::clamp(std::lround(v), 0L, 255L));
}

inline uint8_t quantize_sh_spz(float x, int bucket_size) {
    const int q = static_cast<int>(std::lround(std::clamp(x, -1.0f, 1.0f) * 128.0f)) + 128;
    const int rounded = ((q + bucket_size / 2) / bucket_size) * bucket_size;
    return static_cast<uint8_t>(std::clamp(rounded, 0, 255));
}

std::array<size_t, 6> spz_stream_sizes(const SpzHeader& hdr) {
    const size_t n = hdr.num_points;
    return {9 * n, n, 3 * n, 3 * n, (hdr.version == 2 ? 3 : 4) * n,
            3 * igs_sh_dim(hdr.sh_degree) * n};
}

// SPZ v3+ packs XYZW as a 2-bit omitted index and three sign/magnitude
// 10-bit components. The omitted (largest) component is always positive.
void pack_spz_rotation(const float* wxyz, uint8_t* dst) {
    const float q[] = {wxyz[1], -wxyz[2], -wxyz[3], wxyz[0]};
    int largest = 0;
    float norm2 = 0.0f;
    for (int j = 0; j < 4; ++j) {
        norm2 += q[j] * q[j];
        if (std::abs(q[j]) > std::abs(q[largest])) largest = j;
    }
    uint32_t bits = 3u << 30;  // identity for a degenerate input
    if (norm2 > 0.0f && std::isfinite(norm2)) {
        const float inv = 1.0f / std::sqrt(norm2);
        bits = largest;
        for (int j = 0; j < 4; ++j) {
            if (j == largest) continue;
            const uint32_t sign = ((q[j] < 0) != (q[largest] < 0)) ? 512u : 0u;
            const uint32_t magnitude = std::lround(std::abs(q[j]) * inv * (511.0f * std::sqrt(2.0f)));
            bits = (bits << 10) | sign | magnitude;
        }
    }
    std::memcpy(dst, &bits, sizeof(bits));
}

void unpack_spz_rotation(const uint8_t* src, float* wxyz) {
    uint32_t bits;
    std::memcpy(&bits, src, sizeof(bits));
    const int largest = bits >> 30;
    float q[4];
    float remaining = 1.0f;
    for (int j = 3; j >= 0; --j) {
        if (j == largest) continue;
        q[j] = float(bits & 511u) / (511.0f * std::sqrt(2.0f));
        if (bits & 512u) q[j] = -q[j];
        remaining -= q[j] * q[j];
        bits >>= 10;
    }
    q[largest] = std::sqrt(std::max(0.0f, remaining));
    wxyz[0] = q[3];
    wxyz[1] = q[0];
    wxyz[2] = -q[1];
    wxyz[3] = -q[2];
}

void ensure_parent_dir(const std::string& path) {
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
}

void gz_read_all(gzFile gz, void* ptr, size_t bytes) {
    uint8_t* p = static_cast<uint8_t*>(ptr);
    size_t remaining = bytes;
    while (remaining > 0) {
        const unsigned int chunk = static_cast<unsigned int>(std::min<size_t>(remaining, 1u << 28));
        const int got = gzread(gz, p, chunk);
        if (got <= 0) {
            throw std::runtime_error("gzread failed or truncated SPZ file");
        }
        p += got;
        remaining -= static_cast<size_t>(got);
    }
}

template <typename Job>
void for_spz_streams(size_t count, Job job) {
    std::array<std::future<void>, 6> tasks;
    for (size_t i = 0; i < count; ++i) {
        tasks[i] = std::async(std::launch::async, job, i);
    }
    for (size_t i = 0; i < count; ++i) tasks[i].get();
}

void write_spz_v4(const std::string& path, const SpzHeader& hdr, SpzStreams& streams) {
    SpzToc toc{};
    for_spz_streams(hdr.num_streams, [&](size_t i) {
        auto& src = streams[i];
        std::vector<uint8_t> frame(ZSTD_compressBound(src.size()));
        const size_t size = ZSTD_compress(frame.data(), frame.size(), src.data(), src.size(), 12);
        if (ZSTD_isError(size)) {
            throw std::runtime_error(std::string("SPZ compression failed: ") + ZSTD_getErrorName(size));
        }
        toc[i] = {size, src.size()};
        frame.resize(size);
        src.swap(frame);
    });

    std::ofstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Failed to open .spz for writing: " + path);
    file.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    file.write(reinterpret_cast<const char*>(toc.data()), hdr.num_streams * sizeof(SpzTocEntry));
    for (size_t i = 0; i < hdr.num_streams; ++i) {
        file.write(reinterpret_cast<const char*>(streams[i].data()), streams[i].size());
    }
    file.close();
    if (!file) throw std::runtime_error("Failed while writing .spz: " + path);
}

void check_spz_header(const SpzHeader& hdr, uint64_t file_size) {
    // Match the reference loader's sanity bound before allocating from the file's point count.
    if (hdr.magic != kSpzMagic || hdr.sh_degree > IGS_SH_MAX_DEGREE || hdr.fractional_bits > kMaxFractionalBits ||
        !hdr.num_points || hdr.num_points > INT32_MAX || uint64_t(hdr.num_points) * 9 > file_size * 1024) {
        throw std::runtime_error("Invalid SPZ header");
    }
}

void read_spz_streams(const std::string& path, SpzHeader& hdr, SpzStreams& streams) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("Failed to open .spz for reading: " + path);
    const std::streamoff file_size = file.tellg();
    file.seekg(0);
    if (file_size < 2) throw std::runtime_error("Truncated SPZ file: " + path);
    if (file.get() == 0x1f && file.peek() == 0x8b) {
        file.close();
        std::unique_ptr<gzFile_s, decltype(&gzclose)> gz(gzopen(path.c_str(), "rb"), gzclose);
        if (!gz) throw std::runtime_error("Failed to open gzipped SPZ: " + path);
        gz_read_all(gz.get(), &hdr, offsetof(SpzHeader, toc_offset));
        check_spz_header(hdr, file_size);
        if (hdr.version != 2 && hdr.version != 3) {
            throw std::runtime_error("Unsupported gzip SPZ version: " + std::to_string(hdr.version));
        }
        const auto sizes = spz_stream_sizes(hdr);
        for (size_t i = 0; i < streams.size(); ++i) {
            streams[i].resize(sizes[i]);
            gz_read_all(gz.get(), streams[i].data(), sizes[i]);
        }
        return;
    }

    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
        throw std::runtime_error("Truncated SPZ header: " + path);
    }
    check_spz_header(hdr, file_size);
    if (hdr.version != 4) throw std::runtime_error("Unsupported SPZ version: " + std::to_string(hdr.version));
    const size_t toc_bytes = hdr.num_streams * sizeof(SpzTocEntry);
    if (hdr.num_streams != (hdr.sh_degree ? 6 : 5) || hdr.toc_offset < sizeof(hdr) ||
        hdr.toc_offset + toc_bytes > uint64_t(file_size)) {
        throw std::runtime_error("Invalid SPZ stream table: " + path);
    }

    // Skip optional vendor extensions between the header and the table.
    SpzToc toc{};
    file.seekg(hdr.toc_offset);
    if (!file.read(reinterpret_cast<char*>(toc.data()), toc_bytes)) {
        throw std::runtime_error("Truncated SPZ stream table: " + path);
    }
    const auto sizes = spz_stream_sizes(hdr);
    uint64_t remaining = file_size - hdr.toc_offset - toc_bytes;
    for (size_t i = 0; i < hdr.num_streams; ++i) {
        if (toc[i].uncompressed != sizes[i] || !toc[i].compressed || toc[i].compressed > remaining) {
            throw std::runtime_error("Invalid SPZ stream size: " + path);
        }
        remaining -= toc[i].compressed;
    }
    if (remaining) throw std::runtime_error("Unexpected trailing SPZ data: " + path);

    for (size_t i = 0; i < hdr.num_streams; ++i) {
        streams[i].resize(toc[i].compressed);
        if (!file.read(reinterpret_cast<char*>(streams[i].data()), streams[i].size())) {
            throw std::runtime_error("Truncated SPZ stream: " + path);
        }
    }
    for_spz_streams(hdr.num_streams, [&](size_t i) {
        auto& src = streams[i];
        const auto content_size = ZSTD_getFrameContentSize(src.data(), src.size());
        if (content_size != ZSTD_CONTENTSIZE_UNKNOWN && content_size != sizes[i]) {
            throw std::runtime_error("Invalid SPZ frame size: " + path);
        }
        std::vector<uint8_t> data(sizes[i]);
        const size_t size = ZSTD_decompress(data.data(), data.size(), src.data(), src.size());
        if (ZSTD_isError(size) || size != sizes[i]) {
            throw std::runtime_error("Failed to decompress SPZ stream " + std::to_string(i) + ": " + path);
        }
        src.swap(data);
    });
}

}  // namespace

void export_splat(const std::string& path, const ExportGaussianData& data) {
    const uint32_t P = data.count;
    ensure_parent_dir(path);

    // Importance sort (descending opacity * volume) matching antimatter15 / web viewers.
    std::vector<uint32_t> order(P);
    std::iota(order.begin(), order.end(), 0u);
    std::vector<float> importance(P, 0.0f);
    for (uint32_t i = 0; i < P; ++i) {
        const float op = sigmoidf_safe(data.opacities[i]);
        const float log_vol = data.scales_raw[3u * i + 0u]
                            + data.scales_raw[3u * i + 1u]
                            + data.scales_raw[3u * i + 2u];
        importance[i] = op * std::exp(std::min(log_vol, 20.0f));
    }
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return importance[a] > importance[b];
    });

    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open .splat for writing: " + path);

    struct SplatRecord {
        float pos[3];
        float scale[3];
        uint8_t rgba[4];
        uint8_t rot[4];
    };
    static_assert(sizeof(SplatRecord) == 32, "SplatRecord must be 32 bytes");

    std::vector<SplatRecord> buf(P);
    for (uint32_t k = 0; k < P; ++k) {
        const uint32_t i = order[k];
        auto& r = buf[k];
        r.pos[0] = data.means3D[3u * i + 0u];
        r.pos[1] = data.means3D[3u * i + 1u];
        r.pos[2] = data.means3D[3u * i + 2u];
        r.scale[0] = std::exp(data.scales_raw[3u * i + 0u]);
        r.scale[1] = std::exp(data.scales_raw[3u * i + 1u]);
        r.scale[2] = std::exp(data.scales_raw[3u * i + 2u]);
        r.rgba[0] = to_u8((0.5f + kShC0 * data.sh_dc[3u * i + 0u]) * 255.0f);
        r.rgba[1] = to_u8((0.5f + kShC0 * data.sh_dc[3u * i + 1u]) * 255.0f);
        r.rgba[2] = to_u8((0.5f + kShC0 * data.sh_dc[3u * i + 2u]) * 255.0f);
        r.rgba[3] = to_u8(sigmoidf_safe(data.opacities[i]) * 255.0f);

        const float w = data.rotations[4u * i + 0u];
        const float x = data.rotations[4u * i + 1u];
        const float y = data.rotations[4u * i + 2u];
        const float z = data.rotations[4u * i + 3u];
        const float norm = std::sqrt(w * w + x * x + y * y + z * z);
        const float inv = norm > 0.0f ? 1.0f / norm : 1.0f;
        r.rot[0] = to_u8(w * inv * 128.0f + 128.0f);
        r.rot[1] = to_u8(x * inv * 128.0f + 128.0f);
        r.rot[2] = to_u8(y * inv * 128.0f + 128.0f);
        r.rot[3] = to_u8(z * inv * 128.0f + 128.0f);
    }
    if (P > 0u) {
        f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(SplatRecord)));
    }
    if (!f) throw std::runtime_error("Failed while writing .splat: " + path);
}

void export_spz(const std::string& path, const ExportGaussianData& data, uint8_t fractional_bits) {
    if (!data.count || data.count > INT32_MAX || !data.means3D || !data.rotations ||
        !data.scales_raw || !data.opacities || !data.sh_dc) {
        throw std::invalid_argument("SPZ export needs a non-empty Gaussian scene");
    }
    if (fractional_bits > kMaxFractionalBits) {
        throw std::invalid_argument("SPZ fractional bits must be in the range 0–24");
    }
    ensure_parent_dir(path);

    SpzHeader hdr{};
    hdr.magic = kSpzMagic;
    hdr.version = kSpzExportVersion;
    hdr.num_points = data.count;
    if (data.sh_degree > IGS_SH_MAX_DEGREE) throw std::invalid_argument("Unsupported SH degree");
    hdr.sh_degree = data.sh_rest_f ? data.sh_degree : 0u;
    hdr.fractional_bits = fractional_bits;
    hdr.flags = data.model == "antialiased" ? kSpzAntialiased : 0;
    hdr.num_streams = hdr.sh_degree ? 6 : 5;
    hdr.toc_offset = sizeof(hdr);

    SpzStreams streams;
    const auto sizes = spz_stream_sizes(hdr);
    for (size_t i = 0; i < streams.size(); ++i) streams[i].resize(sizes[i]);
    auto& [positions, alphas, colors, scales, rotations, sh] = streams;
    const float pos_scale = float(1u << fractional_bits);
    const size_t sh_dim = igs_sh_dim(hdr.sh_degree);
    const size_t stride = igs_sh_stride(hdr.sh_degree);
    for (size_t i = 0; i < data.count; ++i) {
        for (size_t c = 0; c < 3; ++c) {
            const size_t j = 3 * i + c;
            const float p = data.means3D[j] * (c == 0 ? pos_scale : -pos_scale);
            const int32_t q = std::lround(std::clamp(p, -8388608.0f, 8388607.0f));
            std::memcpy(&positions[3 * j], &q, 3);
            colors[j] = to_u8(data.sh_dc[j] * (kSpzColorScale * 255.0f) + 127.5f);
            scales[j] = to_u8((data.scales_raw[j] + 10.0f) * 16.0f);
        }
        alphas[i] = to_u8(sigmoidf_safe(data.opacities[i]) * 255.0f);
        pack_spz_rotation(&data.rotations[4 * i], &rotations[4 * i]);

        // Plinth uses [point, channel, coefficient], SPZ uses [point, coefficient, channel].
        for (size_t k = 0; k < sh_dim; ++k) {
            const int bucket = k < 3 ? 8 : 16;
            for (size_t c = 0; c < 3; ++c) {
                const float v = data.sh_rest_f[(3 * i + c) * stride + k];
                sh[(i * sh_dim + k) * 3 + c] = quantize_sh_spz(v * kSpzShSign[k], bucket);
            }
        }
    }
    write_spz_v4(path, hdr, streams);
}

void load_spz(const std::string& path, OwnedGaussianData& out) {
    SpzHeader hdr{};
    SpzStreams streams;
    read_spz_streams(path, hdr, streams);
    const auto& [positions, alphas, colors, scales, rotations, sh] = streams;
    const size_t n = hdr.num_points;
    const size_t sh_dim = igs_sh_dim(hdr.sh_degree);
    const size_t stride = igs_sh_stride(hdr.sh_degree);
    const float inv_pos_scale = 1.0f / float(1u << hdr.fractional_bits);
    // Plinth's original v2 writer stored native coordinates without converting to RUB.
    const bool legacy_v2 = hdr.version == 2;

    out.count = hdr.num_points;
    out.sh_degree = hdr.sh_degree;
    out.model = (hdr.flags & kSpzAntialiased) ? "antialiased" : "";
    out.opacity_linear.clear();
    out.means3D.resize(n * 3);
    out.scales_raw.resize(n * 3);
    out.rotations.resize(n * 4);
    out.opacities.resize(n);
    out.sh_dc.resize(n * 3);
    out.sh_rest_f.assign(n * 3 * stride, 0.0f);

    for (size_t i = 0; i < n; ++i) {
        for (size_t c = 0; c < 3; ++c) {
            const size_t j = 3 * i + c;
            int32_t q = 0;
            std::memcpy(&q, &positions[3 * j], 3);
            if (q & 0x800000) q |= ~0xFFFFFF;
            out.means3D[j] = float(q) * (legacy_v2 || c == 0 ? inv_pos_scale : -inv_pos_scale);
            out.sh_dc[j] = (float(colors[j]) / 255.0f - 0.5f) / kSpzColorScale;
            out.scales_raw[j] = float(scales[j]) / 16.0f - 10.0f;
        }
        out.opacities[i] = inv_sigmoidf_safe(float(alphas[i]) / 255.0f);

        float* rot = &out.rotations[4 * i];
        if (legacy_v2) {
            float remaining = 1.0f;
            for (size_t j = 0; j < 3; ++j) {
                rot[j + 1] = float(rotations[3 * i + j]) / 127.5f - 1.0f;
                remaining -= rot[j + 1] * rot[j + 1];
            }
            rot[0] = std::sqrt(std::max(0.0f, remaining));
        } else {
            unpack_spz_rotation(&rotations[4 * i], rot);
        }

        for (size_t k = 0; k < sh_dim; ++k) {
            const float sign = legacy_v2 ? 1.0f : kSpzShSign[k];
            for (size_t c = 0; c < 3; ++c) {
                const uint8_t v = sh[(i * sh_dim + k) * 3 + c];
                out.sh_rest_f[(3 * i + c) * stride + k] = sign * (float(v) - 128.0f) / 128.0f;
            }
        }
    }
}

void load_splat(const std::string& path, OwnedGaussianData& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Failed to open .splat for reading: " + path);
    const std::streamsize bytes = f.tellg();
    if (bytes < 0 || (bytes % 32) != 0) {
        throw std::runtime_error("Invalid .splat file size (must be multiple of 32 bytes): " + path);
    }
    f.seekg(0, std::ios::beg);

    struct SplatRecord {
        float pos[3];
        float scale[3];
        uint8_t rgba[4];
        uint8_t rot[4];
    };
    static_assert(sizeof(SplatRecord) == 32, "SplatRecord must be 32 bytes");

    const uint32_t P = static_cast<uint32_t>(bytes / 32);
    std::vector<SplatRecord> buf(P);
    if (P > 0u) {
        f.read(reinterpret_cast<char*>(buf.data()), bytes);
        if (!f) throw std::runtime_error("Failed reading .splat file: " + path);
    }

    out.count = P;
    out.sh_degree = 0u;
    out.means3D.resize(size_t(P) * 3u);
    out.scales_raw.resize(size_t(P) * 3u);
    out.rotations.resize(size_t(P) * 4u);
    out.opacities.resize(P);
    out.sh_dc.resize(size_t(P) * 3u);
    out.sh_rest_f.clear();

    for (uint32_t i = 0; i < P; ++i) {
        const auto& r = buf[i];
        for (int c = 0; c < 3; ++c) {
            out.means3D[3u * i + c] = r.pos[c];
            out.scales_raw[3u * i + c] = std::log(std::max(r.scale[c], 1.0e-7f));
            out.sh_dc[3u * i + c] = (static_cast<float>(r.rgba[c]) / 255.0f - 0.5f) / kShC0;
        }
        out.opacities[i] = inv_sigmoidf_safe(static_cast<float>(r.rgba[3]) / 255.0f);

        float qw = (static_cast<float>(r.rot[0]) - 128.0f) / 128.0f;
        float qx = (static_cast<float>(r.rot[1]) - 128.0f) / 128.0f;
        float qy = (static_cast<float>(r.rot[2]) - 128.0f) / 128.0f;
        float qz = (static_cast<float>(r.rot[3]) - 128.0f) / 128.0f;
        const float norm = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
        if (norm > 0.0f) {
            const float inv = 1.0f / norm;
            qw *= inv; qx *= inv; qy *= inv; qz *= inv;
        } else {
            qw = 1.0f; qx = qy = qz = 0.0f;
        }
        out.rotations[4u * i + 0u] = qw;
        out.rotations[4u * i + 1u] = qx;
        out.rotations[4u * i + 2u] = qy;
        out.rotations[4u * i + 3u] = qz;
    }
}

namespace {

uint32_t parse_iteration_from_path(const std::filesystem::path& p) {
    const std::string name = p.filename().string();
    const std::string prefix = "iteration_";
    if (name.rfind(prefix, 0) == 0 && name.size() > prefix.size()) {
        try {
            size_t consumed = 0;
            const unsigned long val = std::stoul(name.substr(prefix.size()), &consumed);
            if (consumed == name.size() - prefix.size()) return static_cast<uint32_t>(val);
        } catch (...) {}
    }
    return 0u;
}

size_t ply_type_bytes(const std::string& t) {
    if (t == "float" || t == "float32" || t == "int" || t == "int32" || t == "uint" || t == "uint32") return 4u;
    if (t == "double" || t == "float64") return 8u;
    if (t == "short" || t == "int16" || t == "ushort" || t == "uint16") return 2u;
    if (t == "char" || t == "int8" || t == "uchar" || t == "uint8") return 1u;
    throw std::runtime_error("Unsupported PLY property type: " + t);
}

float ply_read_as_float(const uint8_t* ptr, const std::string& t) {
    if (t == "float" || t == "float32") { float v; std::memcpy(&v, ptr, 4); return v; }
    if (t == "double" || t == "float64") { double v; std::memcpy(&v, ptr, 8); return static_cast<float>(v); }
    if (t == "uchar" || t == "uint8") return static_cast<float>(*ptr);
    if (t == "char" || t == "int8") return static_cast<float>(*reinterpret_cast<const int8_t*>(ptr));
    if (t == "ushort" || t == "uint16") { uint16_t v; std::memcpy(&v, ptr, 2); return static_cast<float>(v); }
    if (t == "short" || t == "int16") { int16_t v; std::memcpy(&v, ptr, 2); return static_cast<float>(v); }
    if (t == "uint" || t == "uint32") { uint32_t v; std::memcpy(&v, ptr, 4); return static_cast<float>(v); }
    if (t == "int" || t == "int32") { int32_t v; std::memcpy(&v, ptr, 4); return static_cast<float>(v); }
    return 0.0f;
}

}  // namespace

void export_ply(const std::string& path, const ExportGaussianData& d, const std::string& checkpoint_id) {
    if (d.count && (!d.means3D || !d.sh_dc || !d.rotations || !d.opacities || !d.scales_raw))
        throw std::invalid_argument("Incomplete PLY Gaussian data");
    const uint32_t degree = d.sh_rest_f ? d.sh_degree : 0u;
    export_ply_chunks(path, d.count, degree, [&](size_t first, uint32_t count) {
        return ExportGaussianData{count, degree, d.means3D + 3 * first, d.scales_raw + 3 * first,
            d.rotations + 4 * first, d.opacities + first, d.sh_dc + 3 * first,
            degree ? d.sh_rest_f + 3 * first * igs_sh_stride(degree) : nullptr, {}};
    }, checkpoint_id);
}

// Adapted from Gossamer's SplatFileWriter (a9d79d05, Apache-2.0). Both baking
// and packing use bounded storage, including when a training scene has SH4.
void export_ply_chunks(const std::string& path, uint32_t count, uint32_t degree,
                       const std::function<ExportGaussianData(uint32_t, uint32_t)>& read,
                       const std::string& checkpoint_id) {
    if (degree > IGS_SH_MAX_DEGREE) throw std::invalid_argument("Unsupported SH degree");
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    const auto status = std::filesystem::symlink_status(path);
    if (std::filesystem::exists(status) && !std::filesystem::is_regular_file(status))
        throw std::runtime_error("Refusing to replace non-file PLY target: " + path);

    const uint32_t sh_dim = igs_sh_dim(degree);
    const uint32_t stride = igs_sh_stride(degree);
    const uint32_t rest_vals = 3u * sh_dim;

    std::ostringstream f;
    f << "ply\n"
      << "format binary_little_endian 1.0\n";
    if (!checkpoint_id.empty()) f << "comment igs_checkpoint " << checkpoint_id << "\n";
    f << "element vertex " << count << "\n"
      << "property float x\nproperty float y\nproperty float z\n"
      << "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n";
    for (uint32_t i = 0; i < rest_vals; ++i) f << "property float f_rest_" << i << "\n";
    f << "property float opacity\n"
      << "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
      << "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
      << "end_header\n";

    const std::string header = f.str();
    constexpr uint32_t batch = 8192;
    const size_t width = 14u + rest_vals;
    std::vector<float> rows(std::min(count, batch) * width);
    const auto tmp = parent / (".igs-ply-" + std::to_string(std::random_device{}()));
    std::unique_ptr<std::FILE, decltype(&std::fclose)> file(std::fopen(tmp.c_str(), "wbx"), &std::fclose);
    if (!file) throw std::runtime_error("Failed to open PLY for writing: " + path);
    try {
        auto write = [&](const void* src, size_t bytes) {
            if (std::fwrite(src, 1, bytes, file.get()) != bytes)
                throw std::runtime_error("Failed while writing PLY: " + path);
        };
        write(header.data(), header.size());
        for (uint32_t first = 0; first < count;) {
            const uint32_t n = std::min(count - first, batch);
            const auto d = read(first, n);
            if (d.count != n || d.sh_degree != degree || !d.means3D || !d.sh_dc ||
                !d.rotations || !d.opacities || !d.scales_raw || (degree && !d.sh_rest_f))
                throw std::invalid_argument("Invalid PLY batch");
            float* dst = rows.data();
            for (uint32_t i = 0; i < n; ++i) {
                dst = std::copy_n(d.means3D + 3 * i, 3, dst);
                dst = std::copy_n(d.sh_dc + 3 * i, 3, dst);
                if (sh_dim) {
                    for (uint32_t c = 0; c < 3; ++c)
                        dst = std::copy_n(d.sh_rest_f + (3 * i + c) * stride, sh_dim, dst);
                }
                *dst++ = d.opacities[i];
                dst = std::copy_n(d.scales_raw + 3 * i, 3, dst);
                dst = std::copy_n(d.rotations + 4 * i, 4, dst);
            }
            write(rows.data(), n * width * sizeof(float));
            first += n;
        }
        if (std::fclose(file.release()) != 0)
            throw std::runtime_error("Failed while closing PLY: " + path);
        std::filesystem::rename(tmp, path);
    } catch (...) {
        file.reset();
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        throw;
    }
}

void load_ply_gaussians(const std::string& path, OwnedGaussianData& out,
                        std::string* checkpoint_id) {
    if (checkpoint_id) checkpoint_id->clear();
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open PLY for reading: " + path);

    std::string line;
    if (!std::getline(f, line) || line.rfind("ply", 0) != 0) {
        throw std::runtime_error("Not a valid PLY file: " + path);
    }
    bool binary_le = false;
    bool has_header_end = false;
    struct PlyProp { std::string name; std::string type; size_t offset; size_t bytes; };
    struct PlyElem { std::string name; uint64_t count = 0; std::vector<PlyProp> props; size_t stride = 0; };
    std::vector<PlyElem> elements;

    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "end_header") {
            has_header_end = true;
            break;
        }
        std::istringstream iss(line);
        std::string kw;
        iss >> kw;
        if (kw == "format") {
            std::string fmt;
            iss >> fmt;
            binary_le = (fmt == "binary_little_endian");
            if (!binary_le) throw std::runtime_error("Only binary_little_endian PLY supported: " + path);
        } else if (kw == "comment" && checkpoint_id) {
            std::string key;
            if (iss >> key && key == "igs_checkpoint") {
                if (!checkpoint_id->empty() || !(iss >> *checkpoint_id))
                    throw std::runtime_error("Invalid PLY checkpoint identifier: " + path);
            }
        } else if (kw == "element") {
            PlyElem elem;
            iss >> elem.name >> elem.count;
            elements.push_back(std::move(elem));
        } else if (kw == "property" && !elements.empty()) {
            std::string type, name;
            iss >> type >> name;
            if (type == "list") {
                throw std::runtime_error("Unsupported PLY list property in element '" + elements.back().name + "': " + path);
            }
            const size_t b = ply_type_bytes(type);
            auto& cur = elements.back();
            cur.props.push_back({name, type, cur.stride, b});
            cur.stride += b;
        }
    }
    if (!binary_le) throw std::runtime_error("PLY missing binary_little_endian format header: " + path);
    if (!has_header_end) throw std::runtime_error("PLY missing end_header: " + path);

    auto find_elem = [&](const std::string& name) -> const PlyElem* {
        for (const auto& e : elements) if (e.name == name) return &e;
        return nullptr;
    };
    auto find_prop = [&](const PlyElem& e, const std::string& name) -> const PlyProp* {
        for (const auto& p : e.props) if (p.name == name) return &p;
        return nullptr;
    };
    auto is_char_type = [](const std::string& t) { return t == "char" || t == "int8"; };
    auto is_float_type = [](const std::string& t) {
        return t == "float" || t == "float32" || t == "double" || t == "float64";
    };

    const PlyElem* vertex_elem = find_elem("vertex");
    if (!vertex_elem) throw std::runtime_error("PLY missing vertex element: " + path);
    const uint32_t vertex_count = static_cast<uint32_t>(vertex_elem->count);
    if (vertex_elem->count != static_cast<uint64_t>(vertex_count)) {
        throw std::runtime_error("PLY vertex count overflows uint32_t: " + path);
    }

    const PlyProp* px = find_prop(*vertex_elem, "x");
    const PlyProp* py = find_prop(*vertex_elem, "y");
    const PlyProp* pz = find_prop(*vertex_elem, "z");
    const PlyProp* pop = find_prop(*vertex_elem, "opacity");
    const PlyProp* ps[3] = {
        find_prop(*vertex_elem, "scale_0"),
        find_prop(*vertex_elem, "scale_1"),
        find_prop(*vertex_elem, "scale_2"),
    };
    const PlyProp* pr[4] = {
        find_prop(*vertex_elem, "rot_0"),
        find_prop(*vertex_elem, "rot_1"),
        find_prop(*vertex_elem, "rot_2"),
        find_prop(*vertex_elem, "rot_3"),
    };
    const PlyProp* pdc[3] = {
        find_prop(*vertex_elem, "f_dc_0"),
        find_prop(*vertex_elem, "f_dc_1"),
        find_prop(*vertex_elem, "f_dc_2"),
    };
    if (!px || !py || !pz || !pop || !ps[0] || !ps[1] || !ps[2] ||
        !pr[0] || !pr[1] || !pr[2] || !pr[3] || !pdc[0] || !pdc[1] || !pdc[2]) {
        throw std::runtime_error("PLY missing required 3DGS vertex properties: " + path);
    }

    // Discover contiguous f_rest_0..N-1 properties and check type/layout.
    const size_t rest_n = std::count_if(vertex_elem->props.begin(), vertex_elem->props.end(),
        [](const PlyProp& prop) { return prop.name.starts_with("f_rest_"); });
    if (rest_n != 0u && rest_n != 9u && rest_n != 24u && rest_n != 45u && rest_n != 72u) {
        throw std::runtime_error(
            "PLY has unsupported f_rest property count (" + std::to_string(rest_n) +
            "; expected 0, 9, 24, 45, or 72): " + path);
    }
    std::vector<const PlyProp*> prest(rest_n);
    for (size_t k = 0; k < rest_n; ++k) {
        prest[k] = find_prop(*vertex_elem, "f_rest_" + std::to_string(k));
        if (!prest[k]) throw std::runtime_error("PLY has non-contiguous f_rest_* properties: " + path);
    }
    const size_t rest_k = rest_n / 3u;  // 0, 3, 8, 15, or 24 per RGB channel
    const size_t stride = rest_k == 24u ? IGS_SH4_REST_COEFFS : IGS_SH_REST_COEFFS;

    bool rest_quantized = false;
    const PlyElem* exp_elem = nullptr;
    std::vector<const PlyProp*> pexp;
    const uint64_t expected_exp_count = (static_cast<uint64_t>(vertex_count) + 31ull) / 32ull;

    if (rest_n > 0u) {
        const bool first_char = is_char_type(prest[0]->type);
        const bool first_float = is_float_type(prest[0]->type);
        if (!first_char && !first_float) {
            throw std::runtime_error(
                "PLY has unsupported f_rest_0 type '" + prest[0]->type + "': " + path);
        }
        for (size_t k = 1; k < rest_n; ++k) {
            if ((first_char && !is_char_type(prest[k]->type)) ||
                (first_float && !is_float_type(prest[k]->type))) {
                throw std::runtime_error("PLY has mixed f_rest_* property types: " + path);
            }
        }
        rest_quantized = first_char;
        if (rest_quantized) {
            exp_elem = find_elem("f_rest_exponent");
            if (!exp_elem) {
                throw std::runtime_error(
                    "Quantized char f_rest_* PLY missing f_rest_exponent element: " + path);
            }
            if (exp_elem->count != expected_exp_count) {
                throw std::runtime_error(
                    "PLY f_rest_exponent count mismatch (expected " +
                    std::to_string(expected_exp_count) + ", got " +
                    std::to_string(exp_elem->count) + "): " + path);
            }
            pexp.reserve(rest_n);
            for (size_t k = 0; k < rest_n; ++k) {
                const PlyProp* ep = find_prop(*exp_elem, "f_rest_" + std::to_string(k));
                if (!ep || !is_char_type(ep->type)) {
                    throw std::runtime_error(
                        "PLY f_rest_exponent missing or non-char property f_rest_" +
                        std::to_string(k) + ": " + path);
                }
                pexp.push_back(ep);
            }
        }
    }

    out.count = vertex_count;
    out.means3D.resize(size_t(vertex_count) * 3u);
    out.scales_raw.resize(size_t(vertex_count) * 3u);
    out.rotations.resize(size_t(vertex_count) * 4u);
    out.opacities.resize(vertex_count);
    out.sh_dc.resize(size_t(vertex_count) * 3u);
    out.sh_rest_f.assign(size_t(vertex_count) * 3 * stride, 0.0f);

    std::vector<int8_t> raw_codes;
    std::vector<int8_t> exponents;
    if (rest_quantized) {
        raw_codes.resize(size_t(vertex_count) * rest_n);
        exponents.resize(size_t(expected_exp_count) * rest_n);
    }

    bool any_rest_nonzero = false;
    bool read_exp = false;
    for (const auto& elem : elements) {
        if (&elem == vertex_elem) {
            std::vector<uint8_t> row(elem.stride);
            for (uint32_t i = 0; i < vertex_count; ++i) {
                f.read(reinterpret_cast<char*>(row.data()), static_cast<std::streamsize>(elem.stride));
                if (!f) throw std::runtime_error("Truncated PLY payload at vertex " + std::to_string(i) + ": " + path);
                out.means3D[3u * i + 0u] = ply_read_as_float(row.data() + px->offset, px->type);
                out.means3D[3u * i + 1u] = ply_read_as_float(row.data() + py->offset, py->type);
                out.means3D[3u * i + 2u] = ply_read_as_float(row.data() + pz->offset, pz->type);
                out.opacities[i] = ply_read_as_float(row.data() + pop->offset, pop->type);
                for (int c = 0; c < 3; ++c) {
                    out.scales_raw[3u * i + c] = ply_read_as_float(row.data() + ps[c]->offset, ps[c]->type);
                    out.sh_dc[3u * i + c] = ply_read_as_float(row.data() + pdc[c]->offset, pdc[c]->type);
                }
                for (int k = 0; k < 4; ++k) {
                    out.rotations[4u * i + k] = ply_read_as_float(row.data() + pr[k]->offset, pr[k]->type);
                }
                if (rest_quantized) {
                    for (size_t k = 0; k < rest_n; ++k) {
                        int8_t code = 0;
                        std::memcpy(&code, row.data() + prest[k]->offset, 1);
                        raw_codes[size_t(i) * rest_n + k] = code;
                    }
                } else if (rest_n > 0u) {
                    for (size_t ch = 0; ch < 3u; ++ch) {
                        for (size_t c = 0; c < rest_k; ++c) {
                            const size_t src_idx = ch * rest_k + c;
                            const float v = ply_read_as_float(row.data() + prest[src_idx]->offset, prest[src_idx]->type);
                            out.sh_rest_f[(size_t(i) * 3 + ch) * stride + c] = v;
                            if (v != 0.0f) any_rest_nonzero = true;
                        }
                    }
                }
            }
        } else if (exp_elem && &elem == exp_elem) {
            std::vector<uint8_t> row(elem.stride);
            for (uint64_t b = 0; b < elem.count; ++b) {
                f.read(reinterpret_cast<char*>(row.data()), static_cast<std::streamsize>(elem.stride));
                if (!f) {
                    throw std::runtime_error(
                        "Truncated PLY f_rest_exponent payload at block " + std::to_string(b) + ": " + path);
                }
                for (size_t k = 0; k < rest_n; ++k) {
                    int8_t ex = 0;
                    std::memcpy(&ex, row.data() + pexp[k]->offset, 1);
                    exponents[size_t(b) * rest_n + k] = ex;
                }
            }
            read_exp = true;
        } else {
            const uint64_t skip_bytes = elem.count * static_cast<uint64_t>(elem.stride);
            if (skip_bytes > 0u) {
                f.seekg(static_cast<std::streamoff>(skip_bytes), std::ios::cur);
                if (!f) throw std::runtime_error("Truncated PLY element '" + elem.name + "': " + path);
            }
        }
    }

    if (rest_quantized) {
        if (!read_exp) {
            throw std::runtime_error("PLY failed to read f_rest_exponent element: " + path);
        }
        for (uint32_t i = 0; i < vertex_count; ++i) {
            const size_t blk = static_cast<size_t>(i) / 32u;
            for (size_t ch = 0; ch < 3u; ++ch) {
                for (size_t c = 0; c < rest_k; ++c) {
                    const size_t src_idx = ch * rest_k + c;
                    const float v = std::ldexp(
                        static_cast<float>(raw_codes[size_t(i) * rest_n + src_idx]),
                        static_cast<int>(exponents[blk * rest_n + src_idx]));
                    out.sh_rest_f[(size_t(i) * 3 + ch) * stride + c] = v;
                    if (v != 0.0f) any_rest_nonzero = true;
                }
            }
        }
    }

    uint32_t sh_deg = 0u;
    if (rest_k == 24u) sh_deg = 4u;
    else if (any_rest_nonzero) {
        if (rest_k == 15u) sh_deg = 3u;
        else if (rest_k == 8u) sh_deg = 2u;
        else if (rest_k == 3u) sh_deg = 1u;
    }
    out.sh_degree = sh_deg;
}

bool resolve_resume_checkpoint(
    const std::string& path_or_dir,
    std::string& out_ply_path,
    std::string& out_optimizer_path,
    uint32_t& out_iteration) {
    out_ply_path.clear();
    out_optimizer_path.clear();
    out_iteration = 0u;
    if (path_or_dir.empty()) return false;
    namespace fs = std::filesystem;
    const fs::path p(path_or_dir);
    if (!fs::exists(p)) return false;

    if (fs::is_regular_file(p)) {
        out_ply_path = p.string();
        out_iteration = parse_iteration_from_path(p.parent_path());
        const fs::path opt = p.parent_path() / "optimizer.bin";
        if (p.filename() == "point_cloud.ply" && fs::is_regular_file(opt)) out_optimizer_path = opt.string();
        return true;
    }
    if (!fs::is_directory(p)) return false;

    // Check model_dir/point_cloud/iteration_N/point_cloud.ply first.
    const fs::path pc_dir = p / "point_cloud";
    if (fs::is_directory(pc_dir)) {
        uint32_t best_it = 0u;
        fs::path best_dir;
        for (const auto& entry : fs::directory_iterator(pc_dir)) {
            if (!entry.is_directory()) continue;
            const fs::path cand_ply = entry.path() / "point_cloud.ply";
            if (!fs::is_regular_file(cand_ply)) continue;
            const uint32_t it = parse_iteration_from_path(entry.path());
            if (best_dir.empty() || it > best_it) {
                best_it = it;
                best_dir = entry.path();
            }
        }
        if (!best_dir.empty()) {
            out_ply_path = (best_dir / "point_cloud.ply").string();
            out_iteration = best_it;
            const fs::path opt = best_dir / "optimizer.bin";
            if (fs::is_regular_file(opt)) out_optimizer_path = opt.string();
            return true;
        }
    }

    // Direct iteration directory containing point_cloud.ply.
    const fs::path direct_ply = p / "point_cloud.ply";
    if (fs::is_regular_file(direct_ply)) {
        out_ply_path = direct_ply.string();
        out_iteration = parse_iteration_from_path(p);
        const fs::path opt = p / "optimizer.bin";
        if (fs::is_regular_file(opt)) out_optimizer_path = opt.string();
        return true;
    }
    return false;
}

}  // namespace igs_metal
