/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../runtime/sampling.h"

#include <fstream>
#include <iostream>
#include <trtmc/video.hpp>

int main(int argc, char** argv) {
    using trtmc::helios::kFps;
    using trtmc::helios::kFrames;
    if (argc != 11) {
        std::cerr << "Usage: " << argv[0]
                  << " BUNDLE RUNTIME_ROOT RGB_U8 WIDTH HEIGHT SEED STEPS GUIDANCE PROMPT OUTPUT\n";
        return 2;
    }
    try {
        const auto width = std::stoul(argv[4]), height = std::stoul(argv[5]);
        if (width == 0 || height == 0 || width > 1920 || height > 1920)
            throw std::invalid_argument("Invalid clip shape");
        const std::size_t frame_size = width * height * 3;
        std::vector<uint8_t> pixels(kFrames * frame_size);
        std::ifstream input(argv[3], std::ios::binary);
        input.read(reinterpret_cast<char*>(pixels.data()), pixels.size());
        if (!input || input.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("Source clip size does not match its profile");
        trtmc::VideoInput history;
        for (int f = 0; f < kFrames; ++f) {
            history.frames.emplace_back(
                trtmc::Span<const uint8_t>{pixels.data() + f * frame_size, frame_size}, height,
                width);
            history.timestamps_seconds.push_back(f / kFps);
        }
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::VideoTextToFutureVideo>();
        trtmc::Config config;
        config.add("seed", static_cast<int64_t>(std::stoll(argv[6])));
        config.add("num_steps", static_cast<int64_t>(std::stoll(argv[7])));
        config.add("guidance_scale", std::stod(argv[8]));
        auto result = task.run({std::move(history), argv[9]}, config);
        const auto frames = result.frames();
        const auto timestamps = result.timestamps_seconds();
        if (frames.size() != kFrames || timestamps.size() != frames.size() ||
            result.conditioned_prefix_frames() != 0)
            throw std::runtime_error("Helios output must contain exactly one future window");
        std::ofstream output(argv[10], std::ios::binary);
        for (std::size_t index = 0; index < frames.size(); ++index) {
            const auto& frame = frames[index];
            if (!frame.pixels || frame.pixel_count != frame_size || frame.width != width ||
                frame.height != height || frame.channels != 3 ||
                std::abs(timestamps[index] - (index + kFrames) / kFps) > 1e-12)
                throw std::runtime_error("Invalid Helios frame or timestamp");
            output.write(reinterpret_cast<const char*>(frame.pixels), frame_size * sizeof(float));
        }
        output.close();
        if (!output)
            throw std::runtime_error("Failed to write Helios video");
        std::cout << "Generated " << frames.size() << " future frames\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
