/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <trtmc/video.hpp>
#include <vector>

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

int main(int argc, char** argv) {
    if (argc != 12 && argc != 13) {
        std::cerr << "Usage: anyflow BUNDLE RUNTIME PROMPT_FILE SOURCE_GIF_OR_DASH SEED STEPS FPS "
                     "RESULT WIDTH HEIGHT FRAMES [INITIAL_LATENTS]\n";
        return 2;
    }
    try {
        std::ifstream prompt_file(argv[3], std::ios::binary);
        const std::string prompt((std::istreambuf_iterator<char>(prompt_file)), {});
        if (!prompt_file.is_open())
            throw std::runtime_error("could not read prompt file");

        const double fps = std::stod(argv[7]);
        trtmc::Config config;
        config.add("seed", static_cast<int64_t>(std::stoll(argv[5])));
        config.add("num_steps", static_cast<int64_t>(std::stoll(argv[6])));
        config.add("fps", fps);
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        const auto output = [&]() {
            if (std::string_view(argv[4]) == "-") {
                std::vector<float> latents;
                if (argc == 13) {
                    std::ifstream raw(argv[12], std::ios::binary | std::ios::ate);
                    const auto size = raw.tellg();
                    if (size <= 0 || size % sizeof(float) || size > 16 * 1024 * 1024)
                        throw std::runtime_error("invalid initial latent file");
                    latents.resize(static_cast<std::size_t>(size) / sizeof(float));
                    raw.seekg(0);
                    if (!raw.read(reinterpret_cast<char*>(latents.data()), size))
                        throw std::runtime_error("could not read initial latents");
                }
                return model.task<trtmc::TextToVideo>().run(
                    {prompt, {latents.data(), latents.size()}}, config);
            }
            std::ifstream source_file(argv[4], std::ios::binary);
            const std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(source_file)),
                                                   {});
            if (bytes.empty() || bytes.size() > 32 * 1024 * 1024)
                throw std::runtime_error("invalid source GIF size");
            int h = 0, w = 0, count = 0, channels = 0;
            std::unique_ptr<unsigned char, decltype(&stbi_image_free)> rgba(
                stbi_load_gif_from_memory(bytes.data(), static_cast<int>(bytes.size()), nullptr, &w,
                                          &h, &count, &channels, 4),
                &stbi_image_free);
            if (!rgba || w < 1 || w > 832 || h < 1 || h > 480 || count < 1 || count > 17)
                throw std::runtime_error("invalid source GIF geometry");
            const auto pixels = static_cast<std::size_t>(w) * h;
            std::vector<uint8_t> rgb(pixels * count * 3);
            for (std::size_t i = 0; i < pixels * count; ++i) {
                for (std::size_t c = 0; c < 3; ++c)
                    rgb[i * 3 + c] = rgba.get()[i * 4 + c];
            }
            trtmc::VideoInput clip;
            for (int i = 0; i < count; ++i) {
                clip.frames.emplace_back(
                    trtmc::Span<const uint8_t>(rgb.data() + i * pixels * 3, pixels * 3), h, w, 3);
                clip.timestamps_seconds.push_back(static_cast<double>(i) / fps);
            }
            auto result = model.task<trtmc::VideoTextToVideoEdit>().run({clip, prompt}, config);
            if (result.conditioned_prefix_frames() != static_cast<uint64_t>(count))
                throw std::runtime_error("invalid SDK result prefix count");
            return result;
        }();

        std::ofstream stream(argv[8], std::ios::binary);
        const auto frames = output.frames();
        const auto timestamps = output.timestamps_seconds();
        const auto width = std::stoul(argv[9]);
        const auto height = std::stoul(argv[10]);
        const auto count = std::stoul(argv[11]);
        if (frames.size() != count || timestamps.size() != count)
            throw std::runtime_error("invalid SDK video result");
        for (std::size_t i = 0; i < frames.size(); ++i) {
            const auto& frame = frames[i];
            if (!frame.pixels || frame.channels != 3 || frame.width != width ||
                frame.height != height || frame.pixel_count != width * height * 3 ||
                timestamps[i] != static_cast<double>(i) / fps)
                throw std::runtime_error("invalid SDK frame");
            stream.write(reinterpret_cast<const char*>(frame.pixels),
                         static_cast<std::streamsize>(frame.pixel_count * sizeof(float)));
        }
        stream.close();
        if (!stream)
            throw std::runtime_error("could not write SDK video result");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
