/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/features.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>

int main(int argc, char** argv) {
    if (argc < 5)
        return 2;
    try {
        constexpr std::size_t kFrames = 32;
        constexpr std::size_t kSide = 224;
        constexpr std::size_t kFrameBytes = kSide * kSide * 3;
        std::ifstream file(argv[3], std::ios::binary);
        std::array<unsigned char, 10> header{};
        constexpr std::array<unsigned char, 8> magic{0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
        file.read(reinterpret_cast<char*>(header.data()), header.size());
        if (!file || !std::equal(magic.begin(), magic.end(), header.begin()))
            throw std::runtime_error("expected a NumPy v1.0 RGB clip");
        const auto length = header[8] + 256U * header[9];
        std::string description(length, '\0');
        file.read(description.data(), description.size());
        if (!file || description.find("'descr': '|u1'") == std::string::npos ||
            description.find("'fortran_order': False") == std::string::npos ||
            description.find("'shape': (32, 224, 224, 3)") == std::string::npos)
            throw std::runtime_error("unexpected RGB clip geometry or dtype");
        std::vector<std::uint8_t> pixels(kFrames * kFrameBytes);
        file.read(reinterpret_cast<char*>(pixels.data()), pixels.size());
        if (!file || file.peek() != EOF)
            throw std::runtime_error("unexpected RGB clip payload length");

        trtmc::TextVideoToRelevanceRequest request;
        for (std::size_t frame = 0; frame < kFrames; ++frame) {
            request.video.frames.emplace_back(
                trtmc::Span<const std::uint8_t>{pixels.data() + frame * kFrameBytes, kFrameBytes},
                kSide, kSide);
            request.video.timestamps_seconds.push_back(static_cast<double>(frame) / 12.0);
        }
        request.candidates.assign(argv + 4, argv + argc);
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        const auto result =
            trtmc::Model::load(argv[1], options).task<trtmc::TextVideoToRelevance>().run(request);
        std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
        for (const float score : result.scores())
            std::cout << score << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
