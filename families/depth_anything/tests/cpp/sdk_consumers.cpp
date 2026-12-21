/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <limits>
#include <trtmc/perception.hpp>

extern "C" int depth_anything_c(const char*, const char*, const uint8_t*, uint32_t, uint32_t,
                                float*);
namespace {
uint32_t dimension(const char* text) {
    std::size_t end = 0;
    const auto value = std::stoul(text, &end);
    if (text[end] || value == 0 || value > std::numeric_limits<int32_t>::max())
        throw std::invalid_argument("invalid dimension");
    return static_cast<uint32_t>(value);
}
void store(const std::string& path, const float* values, std::size_t count) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write(reinterpret_cast<const char*>(values), count * sizeof(float));
    out.close();
}
void run(char** argv, bool fixture) {
    const auto height = dimension(argv[4]), width = dimension(argv[5]);
    const auto count = static_cast<size_t>(height) * width;
    std::ifstream input(argv[3], std::ios::binary | std::ios::ate);
    if (!input || static_cast<uint64_t>(input.tellg()) != count * 3)
        throw std::runtime_error("RGB byte count does not match dimensions");
    std::vector<uint8_t> bytes(count * 3);
    input.seekg(0);
    input.exceptions(std::ios::badbit | std::ios::failbit);
    input.read(reinterpret_cast<char*>(bytes.data()), bytes.size());
    std::vector<float> c_result(count);
    if (depth_anything_c(argv[1], argv[2], bytes.data(), height, width, c_result.data()))
        throw std::runtime_error("public C depth consumer failed");
    store(std::string(argv[6]) + ".c.f32", c_result.data(), count);

    std::vector<float> pixels;
    pixels.reserve(bytes.size());
    for (uint8_t value : bytes)
        pixels.push_back(static_cast<float>(value) / 255);
    trtmc::LoadOptions options;
    options.runtime_root = argv[2];
    const trtmc::ImageInput image({pixels.data(), pixels.size()}, height, width);
    auto result = [&] {
        auto model = trtmc::Model::load(argv[1], options);
        const auto task = model.task<trtmc::ImageToRelativeDepth>();
        trtmc::Config invalid;
        invalid.add("scale", 1.0);
        try {
            task.run({image}, invalid);
            throw std::runtime_error("undeclared Config was accepted");
        } catch (const trtmc::Error& error) {
            if (error.code() != TRTMC_INVALID_CONFIG)
                throw;
        }
        return task.run({image});
    }();
    const auto& depth = result.view().depth;
    if (depth.rows != height || depth.columns != width || depth.count != count)
        throw std::runtime_error("incorrect public C++ result dimensions");
    if (fixture) {
        // The normalized red plane is [-1,1]. The fixture engine adds 2 on
        // its second row. Nearest upsampling from 2 to 3 rows selects 0,0,1.
        const std::array<float, 6> expected{-1, 1, -1, 1, 1, 3};
        if (count != expected.size() ||
            !std::equal(expected.begin(), expected.end(), c_result.begin()) ||
            !std::equal(expected.begin(), expected.end(), depth.data))
            throw std::runtime_error("incorrect RGB preprocessing or nearest depth resize");
    }
    store(std::string(argv[6]) + ".cpp.f32", depth.data, count);
}
} // namespace
int main(int argc, char** argv) {
    try {
        const bool fixture = argc == 8 && std::string(argv[7]) == "--check-fixture";
        if (argc != 7 && !fixture)
            throw std::invalid_argument("usage: test_depth_anything_sdk_contract BUNDLE ROOT RGB "
                                        "HEIGHT WIDTH OUTPUT_PREFIX");
        run(argv, fixture);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
