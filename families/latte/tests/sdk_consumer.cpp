/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Public C++17 SDK consumer for Latte E2E.
// Loads a text_to_video bundle, runs text_to_video with the given prompt,
// seed, step count and guidance scale, releases the model before inspecting
// the result, writes THWC float32 frames, and prints a JSON summary.
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <trtmc/video.hpp>
#include <utility>

namespace {

std::int64_t parse_i64(const char* argument, std::int64_t minimum, std::int64_t maximum) {
    const std::string text(argument);
    std::size_t consumed = 0;
    const auto value = std::stoll(text, &consumed);
    if (consumed != text.size() || value < minimum || value > maximum)
        throw std::invalid_argument("integer argument out of range: " + text);
    return value;
}

double parse_f64(const char* argument) {
    const std::string text(argument);
    std::size_t consumed = 0;
    const double value = std::stod(text, &consumed);
    if (consumed != text.size() || !std::isfinite(value))
        throw std::invalid_argument("float argument invalid: " + text);
    return value;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 10) {
        std::cerr << "Usage: " << argv[0]
                  << " BUNDLE RUNTIME_ROOT PROMPT NEGATIVE_PROMPT SEED STEPS GUIDANCE FPS "
                     "FRAMES_F32\n";
        return 2;
    }
    try {
        static_assert(sizeof(float) == 4, "frames are float32");
        const std::string prompt(argv[3]);
        const std::string negative_prompt(argv[4]);
        const auto seed = parse_i64(argv[5], 0, 4294967295LL);
        const auto steps = parse_i64(argv[6], 1, 1000);
        const double guidance = parse_f64(argv[7]);
        const double fps = parse_f64(argv[8]);
        if (!(fps > 0.0 && fps <= 240.0))
            throw std::invalid_argument("fps out of range");

        auto result = [&] {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], options);
            const auto task = model.task<trtmc::TextToVideo>();
            constexpr std::array expected{
                std::pair{"negative_prompt", trtmc::ConfigKind::String},
                std::pair{"num_steps", trtmc::ConfigKind::I64},
                std::pair{"guidance_scale", trtmc::ConfigKind::F64},
                std::pair{"seed", trtmc::ConfigKind::I64},
                std::pair{"height", trtmc::ConfigKind::I64},
                std::pair{"width", trtmc::ConfigKind::I64},
                std::pair{"num_frames", trtmc::ConfigKind::I64},
                std::pair{"fps", trtmc::ConfigKind::F64},
            };
            const auto fields = task.config_fields();
            if (fields.size() != expected.size())
                throw std::runtime_error("unexpected Latte C++ Config field count");
            for (std::size_t i = 0; i < fields.size(); ++i) {
                const auto& [name, kind] = expected[i];
                if (!fields[i].default_value || fields[i].name != name || fields[i].kind != kind)
                    throw std::runtime_error(std::string("unexpected Latte C++ Config field: ") +
                                             name);
            }
            trtmc::Config config;
            config.add("negative_prompt", negative_prompt);
            config.add("seed", seed);
            config.add("num_steps", steps);
            config.add("guidance_scale", guidance);
            config.add("fps", fps);
            return task.run({prompt, {}}, config);
        }();

        const auto frames = result.frames();
        const auto timestamps = result.timestamps_seconds();
        if (frames.empty() || timestamps.size() != frames.size() ||
            result.conditioned_prefix_frames() != 0)
            throw std::runtime_error("video result has no frames, a prefix or no clock");
        const auto height = frames[0].height;
        const auto width = frames[0].width;
        const std::size_t expected_count = static_cast<std::size_t>(height) * width * 3;
        std::ofstream output(argv[9], std::ios::binary);
        for (std::size_t index = 0; index < frames.size(); ++index) {
            const auto& frame = frames[index];
            if (frame.height != height || frame.width != width || frame.channels != 3 ||
                frame.pixel_count != expected_count || !frame.pixels ||
                !std::isfinite(timestamps[index]) ||
                std::fabs(timestamps[index] - static_cast<double>(index) / fps) > 1e-12)
                throw std::runtime_error("frame " + std::to_string(index) + " contract mismatch");
            for (std::size_t px = 0; px < frame.pixel_count; ++px) {
                const float value = frame.pixels[px];
                if (!std::isfinite(value) || value < 0.0F || value > 1.0F)
                    throw std::runtime_error("frame " + std::to_string(index) +
                                             " pixel outside [0, 1]");
            }
            output.write(reinterpret_cast<const char*>(frame.pixels),
                         static_cast<std::streamsize>(frame.pixel_count * sizeof(float)));
        }
        output.close();
        if (!output)
            throw std::runtime_error("failed to write frames");
        std::cout << "{\"task\":\"text_to_video\",\"frames\":" << frames.size()
                  << ",\"height\":" << height << ",\"width\":" << width
                  << ",\"inference_ms\":" << result.inference_ms() << "}\n";
        std::cout.flush();
        return std::cout ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
