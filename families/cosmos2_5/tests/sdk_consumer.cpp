/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#include <stdexcept>
#include <string>
#include <trtmc/video.hpp>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 10) {
        std::cerr << "Usage: " << argv[0]
                  << " BUNDLE RUNTIME IMAGE_GIF PROMPT SEED STEPS GUIDANCE FPS OUTPUT\n";
        return 2;
    }
    try {
        std::ifstream input(argv[3], std::ios::binary);
        const std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(input)), {});
        if (bytes.empty() ||
            bytes.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("expected a readable GIF input");
        }
        int height{}, width{}, count{}, channels{};
        std::unique_ptr<unsigned char, decltype(&stbi_image_free)> pixels(
            stbi_load_gif_from_memory(bytes.data(), static_cast<int>(bytes.size()), nullptr, &width,
                                      &height, &count, &channels, 3),
            &stbi_image_free);
        if (!pixels || count < 1 || width < 1 || height < 1) {
            throw std::runtime_error("unable to decode source video");
        }

        const int fps = std::stoi(argv[8]);
        if (fps <= 0)
            throw std::invalid_argument("expected a positive frame rate");
        trtmc::VideoInput clip;
        const auto size = static_cast<std::size_t>(width) * height * 3;
        for (int i = 0; i < count; ++i) {
            clip.frames.emplace_back(trtmc::Span<const std::uint8_t>(pixels.get() + i * size, size),
                                     height, width, 3);
            clip.timestamps_seconds.push_back(static_cast<double>(i) / fps);
        }
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        const auto task = model.task<trtmc::VideoTextToVideoEdit>();
        trtmc::Config config;
        config.add("seed", static_cast<std::int64_t>(std::stoll(argv[5])));
        config.add("num_steps", static_cast<std::int64_t>(std::stoll(argv[6])));
        config.add("guidance_scale", std::stod(argv[7]));
        const auto output = task.run({clip, argv[4]}, config);
        const auto result_frames = output.frames();
        const auto clock = output.timestamps_seconds();
        if (result_frames.size() != clip.frames.size() || clock.size() != clip.frames.size() ||
            output.conditioned_prefix_frames() != 0) {
            throw std::runtime_error("invalid output frame count or timeline");
        }
        std::ofstream frames(argv[9], std::ios::binary);
        for (std::size_t i = 0; i < result_frames.size(); ++i) {
            const auto& frame = result_frames[i];
            if (frame.pixels == nullptr || frame.pixel_count != size ||
                frame.height != static_cast<std::uint32_t>(height) ||
                frame.width != static_cast<std::uint32_t>(width) || frame.channels != 3 ||
                clock[i] != clip.timestamps_seconds[i]) {
                throw std::runtime_error("output video does not match source geometry");
            }
            frames.write(reinterpret_cast<const char*>(frame.pixels),
                         static_cast<std::streamsize>(size * sizeof(float)));
        }
        frames.close();
        if (!frames) {
            throw std::runtime_error("unable to save output video");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
