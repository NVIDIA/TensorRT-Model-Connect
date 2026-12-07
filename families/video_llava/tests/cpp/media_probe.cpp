/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/video_llava/runtime/media.h"

#include <array>
#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: video_llava_media_probe SPEC.json OUT.f32\n";
        return 2;
    }
    try {
        std::ifstream spec_file(argv[1], std::ios::binary);
        const auto spec = nlohmann::json::parse(spec_file);
        const std::string mode = spec.at("mode").get<std::string>();
        const int image_size = spec.at("image_size").get<int>();
        const auto mean_vec = spec.at("image_mean").get<std::vector<float>>();
        const auto std_vec = spec.at("image_std").get<std::vector<float>>();
        const std::array<float, 3> mean{mean_vec.at(0), mean_vec.at(1), mean_vec.at(2)};
        const std::array<float, 3> std_dev{std_vec.at(0), std_vec.at(1), std_vec.at(2)};

        std::ifstream raw_file(spec.at("raw_path").get<std::string>(), std::ios::binary);
        if (!raw_file)
            throw std::runtime_error("Cannot open raw pixel file");
        const std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(raw_file),
                                         std::istreambuf_iterator<char>()};
        const bool is_f32 = spec.value("format", "uint8") == "float32";
        trtmc::internal::ImageView view{bytes.data(),
                                        bytes.size(),
                                        spec.at("height").get<uint32_t>(),
                                        spec.at("width").get<uint32_t>(),
                                        spec.at("channels").get<uint32_t>(),
                                        is_f32 ? trtmc::internal::ImageFormat::Float32
                                               : trtmc::internal::ImageFormat::UInt8};

        std::vector<float> pixels;
        if (mode == "image") {
            pixels = trtmc::video_llava::image_pixels(view, image_size, mean, std_dev);
        } else if (mode == "video") {
            const bool float_resize = trtmc::video_llava::video_uses_float_resize({&view, 1});
            pixels = trtmc::video_llava::video_frame_pixels(view, image_size, mean, std_dev,
                                                            float_resize);
        } else {
            throw std::invalid_argument("Unsupported media probe mode");
        }

        std::ofstream out(argv[2], std::ios::binary);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.write(reinterpret_cast<const char*>(pixels.data()),
                  static_cast<std::streamsize>(pixels.size() * sizeof(float)));
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
