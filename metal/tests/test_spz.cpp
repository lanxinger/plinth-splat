#include "metal/common/exporters.h"

#include <zlib.h>
#include <zstd.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

namespace {
using namespace igs_metal;
using Bytes = std::vector<uint8_t>;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

Bytes read_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), {}};
}

void test_v4(const std::string& path) {
    const float xyz[] = {-0.5f, 1.5f, -1.25f};
    const float scales[] = {-1, -0.5f, -5};
    const float rotation[] = {0.4f, -0.8f, -0.2f, 0.3f};
    const float alpha = 1;
    const float dc[] = {1, -1, 0};
    float sh[45]{};
    for (int c = 0; c < 3; ++c) {
        for (int k = 0; k < 3; ++k) sh[c * 15 + k] = (c - 1) * 0.5f + k * 0.125f;
    }
    ExportGaussianData data{1, 1, xyz, scales, rotation, &alpha, dc, sh, "antialiased"};
    export_spz(path, data);
    const Bytes file = read_file(path);
    const uint8_t header[32] = {'N','G','S','P', 4,0,0,0, 1,0,0,0, 1,12,1,6, 32};
    check(file.size() > 128 && !std::memcmp(file.data(), header, sizeof(header)), "SPZ v4 header");

    // Uncompressed streams from nianticlabs/spz 467602e, PackOptions.from = RDF.
    // Compare the payload so a different libzstd version can still pass.
    const std::array<Bytes, 6> expected = {{
        {0,248,255, 0,232,255, 0,20,0}, {186}, {166,89,128}, {144,152,80},
        {44,135,99,41}, {192,128,64, 176,112,48, 96,160,224}
    }};
    size_t offset = 128;
    for (size_t i = 0; i < expected.size(); ++i) {
        uint64_t sizes[2];
        std::memcpy(sizes, file.data() + 32 + 16 * i, sizeof(sizes));
        check(sizes[0] <= file.size() - offset && sizes[1] == expected[i].size(), "SPZ stream sizes");
        Bytes decoded(sizes[1]);
        check(ZSTD_decompress(decoded.data(), decoded.size(), file.data() + offset, sizes[0]) == decoded.size()
              && decoded == expected[i], "SPZ reference payload mismatch");
        offset += sizes[0];
    }
    check(offset == file.size(), "SPZ frame boundaries");

    // Insert an unknown length-delimited extension before the stream table.
    Bytes extended = file;
    extended.insert(extended.begin() + 32, {1,0,1,0, 1,0,0,0, 42});
    extended[14] |= 2;
    extended[16] = 41;
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(extended.data()), extended.size());
    OwnedGaussianData scene;
    load_spz(path, scene);
    check(scene.count == 1 && scene.sh_degree == 1 && scene.model == "antialiased", "SPZ metadata");
    check(std::equal(scene.means3D.begin(), scene.means3D.end(), std::begin(xyz), std::end(xyz)) &&
          std::equal(scene.sh_rest_f.begin(), scene.sh_rest_f.end(), std::begin(sh), std::end(sh)),
          "SPZ coordinate and SH conversion");
    // The omitted X component was negative, so decoding returns -q.
    for (size_t j = 0; j < 4; ++j) {
        check(std::abs(scene.rotations[j] + rotation[j] / std::sqrt(0.93f)) < 0.002f, "SPZ rotation");
    }

    auto reject = [&](Bytes bad) {
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(bad.data()), bad.size());
        try { load_spz(path, scene); } catch (const std::runtime_error&) { return; }
        throw std::runtime_error("Accepted malformed SPZ");
    };
    for (size_t pos : {4, 12, 13, 15, 16, 32, 40, 128}) {
        Bytes bad = file;
        bad[pos] = 255;
        reject(bad);
    }
    reject(Bytes(file.begin(), file.end() - 1));

    // nianticlabs/spz 467602e, RDF -> RUB. Use distinct RGB values so a
    // channel-order bug cannot cancel out between our writer and reader.
    float full_sh[72]{};
    for (int j = 15; j < 24; ++j) {
        full_sh[j] = 0.125f;
        full_sh[24 + j] = 0.25f;
        full_sh[48 + j] = -0.5f;
    }
    data.sh_degree = 4;
    data.sh_rest_f = full_sh;
    export_spz(path, data);
    const Bytes sh4 = read_file(path);
    check(sh4.size() > 128 && sh4[12] == 4, "SPZ SH4 degree");
    uint64_t sizes[2];
    std::memcpy(sizes, sh4.data() + 112, sizeof(sizes));
    check(sizes[0] <= sh4.size() - 128 && sizes[1] == 72, "SH4 stream sizes");
    Bytes decoded(72);
    check(ZSTD_decompress(decoded.data(), 72, sh4.data() + sh4.size() - sizes[0], sizes[0]) == 72,
          "Decode SH4 stream");
    const Bytes band4 = {112,96,192, 144,160,64, 112,96,192, 144,160,64, 144,160,64,
                         112,96,192, 144,160,64, 112,96,192, 112,96,192};
    check(std::equal(band4.begin(), band4.end(), decoded.begin() + 45), "SH4 axis conversion");
    load_spz(path, scene);
    check(scene.sh_degree == 4 && scene.sh_rest_f == std::vector<float>(full_sh, full_sh + 72),
          "SPZ SH4 channel order");

    data.sh_rest_f = nullptr;
    data.model.clear();
    export_spz(path, data, 9);
    const Bytes no_sh = read_file(path);
    check(no_sh.size() > 112 && no_sh[12] == 0 && no_sh[13] == 9 && no_sh[15] == 5, "SH0 stream count");
    load_spz(path, scene);
    check(scene.sh_degree == 0 && scene.model.empty() && scene.means3D[2] == xyz[2], "SH0 reload");
}

void test_legacy(const std::string& path, uint8_t version) {
    // Plinth v2 stored native XYZ. V3 uses RUB and a four-byte rotation.
    Bytes bytes = {'N','G','S','P', version,0,0,0, 1,0,0,0, 0,12,0,0,
                   0,16,0, 0,32,0, 0,48,0, 128, 128,128,128, 160,160,160};
    if (version == 2) bytes.insert(bytes.end(), {128,128,128});
    else bytes.insert(bytes.end(), {0,0,0,192});
    gzFile gz = gzopen(path.c_str(), "wb");
    check(gz && gzwrite(gz, bytes.data(), bytes.size()) == int(bytes.size()), "Write gzip fixture");
    check(gzclose(gz) == Z_OK, "Close gzip fixture");
    OwnedGaussianData scene;
    load_spz(path, scene);
    const float sign = version == 2 ? 1 : -1;
    check(scene.means3D == std::vector<float>{1, sign * 2, sign * 3} &&
          scene.rotations[0] > 0.999f, "Legacy SPZ coordinates and rotation");
}
}  // namespace

int main() {
    const std::string path = (std::filesystem::temp_directory_path() /
                              ("plinth-test-" + std::to_string(getpid()) + ".spz")).string();
    try {
        test_v4(path);
        test_legacy(path, 2);
        test_legacy(path, 3);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        std::filesystem::remove(path);
        return 1;
    }
    std::filesystem::remove(path);
}
