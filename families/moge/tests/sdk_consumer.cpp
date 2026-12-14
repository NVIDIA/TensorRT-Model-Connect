/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <trtmc/trtmc.hpp>

extern "C" int moge_check_c(const char*, const char*, trtmc_image_input_v1,
                            const trtmc_metric_geometry_view_v1*);

namespace {
uint32_t dimension(std::string_view text) {
    uint32_t value = 0;
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value < 64 || value > 2048)
        throw std::invalid_argument("unsupported test image dimensions");
    return value;
}

template <class T>
void write_array(const std::filesystem::path& path, const T* values, size_t count) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(values),
               static_cast<std::streamsize>(count * sizeof(T)));
    file.close();
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 7)
            throw std::invalid_argument(
                "usage: moge_sdk BUNDLE RUNTIME RGB_F32 HEIGHT WIDTH OUTPUT_DIR");
        const auto height = dimension(argv[4]), width = dimension(argv[5]);
        const size_t area = static_cast<size_t>(height) * width;
        std::vector<float> pixels(area * 3);
        std::ifstream input(argv[3], std::ios::binary);
        if (!input.read(reinterpret_cast<char*>(pixels.data()),
                        static_cast<std::streamsize>(pixels.size() * sizeof(float))) ||
            input.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("invalid FP32 fixture length");
        const trtmc::ImageInput image({pixels.data(), pixels.size()}, height, width);
        const auto result = [&] {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], options);
            auto task = model.task<trtmc::ImageToMetricGeometry>();
            if (!task.config_fields().empty())
                throw std::runtime_error("unexpected geometry controls");
            try {
                (void)task.run({image}, {{"unknown", int64_t{1}}});
                throw std::runtime_error("accepted undeclared geometry option");
            } catch (const trtmc::Error& error) {
                if (error.code() != TRTMC_INVALID_CONFIG)
                    throw;
            }
            return task.run({image});
        }();
        const auto& v = result.view();
        if (v.height != height || v.width != width || v.point_value_count != area * 3 ||
            v.pixel_count != area || !moge_check_c(argv[1], argv[2], image.wire, &v))
            throw std::runtime_error("C11/C++17 geometry results differ");
        const std::filesystem::path output = argv[6];
        std::filesystem::create_directories(output);
        write_array(output / "points.f32", v.points, v.point_value_count);
        write_array(output / "depth.f32", v.depth, v.pixel_count);
        write_array(output / "mask.u8", v.valid, v.pixel_count);
        write_array(output / "intrinsics.f32", v.normalized_intrinsics, 9);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
