/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C++ SDK consumer for OmDet-Turbo (trtmc::ImageTextToBoxes). */
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <trtmc/perception.hpp>
#include <vector>

namespace {

std::uint32_t parse_dim(const char* arg) {
    const std::string text(arg);
    std::size_t consumed = 0;
    const auto val = std::stoull(text, &consumed);
    if (consumed != text.size() || !val || val > std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument("invalid image dimension");
    return static_cast<std::uint32_t>(val);
}

void print_json_string(std::string_view value) {
    std::cout << '"';
    for (const unsigned char b : value) {
        if (b == '"' || b == '\\') {
            std::cout << '\\' << static_cast<char>(b);
        } else if (b < 32) {
            std::cout << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                      << static_cast<unsigned>(b) << std::dec << std::setfill(' ');
        } else {
            std::cout << static_cast<char>(b);
        }
    }
    std::cout << '"';
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 9) {
        std::cerr << "Usage: " << argv[0]
                  << " BUNDLE RUNTIME_ROOT RGB_F32 HEIGHT WIDTH PROMPT SCORE_THR NMS_THR\n";
        return 2;
    }
    try {
        static_assert(sizeof(float) == 4, "input uses float32");
        const auto height = parse_dim(argv[4]);
        const auto width = parse_dim(argv[5]);
        const double score_thr = std::stod(argv[7]);
        const double nms_thr = std::stod(argv[8]);
        const auto count = static_cast<std::size_t>(height) * static_cast<std::size_t>(width) * 3U;
        std::vector<float> pixels(count);
        std::ifstream file(argv[3], std::ios::binary);
        file.read(reinterpret_cast<char*>(pixels.data()),
                  static_cast<std::streamsize>(count * sizeof(float)));
        if (!file || file.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("input must contain exactly H x W x 3 float32 RGB values");

        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        const auto task = model.task<trtmc::ImageTextToBoxes>();

        trtmc::Config cfg;
        cfg.add("score_threshold", score_thr);
        cfg.add("nms_threshold", nms_thr);
        const auto result = task.run(
            {trtmc::ImageInput({pixels.data(), pixels.size()}, height, width), argv[6]}, cfg);
        const auto& view = result.view();

        std::cout << std::setprecision(std::numeric_limits<float>::max_digits10)
                  << "{\"image_height\":" << height << ",\"image_width\":" << width
                  << ",\"parse_complete\":" << (view.parse_complete ? "true" : "false")
                  << ",\"labels\":[";
        for (std::uint64_t i = 0; i < view.count; ++i) {
            if (i)
                std::cout << ',';
            const auto& lbl = view.boxes[i].label;
            print_json_string(std::string_view(lbl.data, static_cast<std::size_t>(lbl.size)));
        }
        std::cout << "],\"scores\":[";
        for (std::uint64_t i = 0; i < view.count; ++i) {
            if (i)
                std::cout << ',';
            std::cout << view.boxes[i].confidence;
        }
        std::cout << "],\"boxes\":[";
        for (std::uint64_t i = 0; i < view.count; ++i) {
            if (i)
                std::cout << ',';
            const auto& b = view.boxes[i].box;
            std::cout << b.x_min << ',' << b.y_min << ',' << b.x_max << ',' << b.y_max;
        }
        std::cout << "]}\n";
        std::cout.flush();
        return std::cout ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
