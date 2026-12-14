/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/features.hpp"

#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc < 5)
        return 2;
    try {
        constexpr int side = 288;
        constexpr std::size_t frame_bytes = side * side * 3;
        const std::string_view mode(argv[3]);
        if (mode != "image" && mode != "video")
            throw std::invalid_argument("expected image or video");
        const std::size_t frame_count = mode == "image" ? 1 : 16;

        std::vector<std::uint8_t> bytes(frame_count * frame_bytes);
        if (!std::cin.read(reinterpret_cast<char*>(bytes.data()), bytes.size()) ||
            std::cin.peek() != std::istream::traits_type::eof())
            throw std::invalid_argument("invalid RGB input payload length");

        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
        if (mode == "image") {
            const auto task = model.task<trtmc::TextImageToRelevance>();
            const trtmc::ImageInput image({bytes.data(), frame_bytes}, side, side);
            for (int i = 4; i < argc; ++i)
                std::cout << task.run({argv[i], image}).score() << '\n';
        } else {
            trtmc::TextVideoToRelevanceRequest request;
            for (std::size_t i = 0; i < frame_count; ++i) {
                request.video.frames.emplace_back(
                    trtmc::Span<const std::uint8_t>{bytes.data() + i * frame_bytes, frame_bytes},
                    side, side);
                request.video.timestamps_seconds.push_back(static_cast<double>(i) / 12);
            }
            request.candidates.assign(argv + 4, argv + argc);
            const auto result = model.task<trtmc::TextVideoToRelevance>().run(request);
            for (const float score : result.scores())
                std::cout << score << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
