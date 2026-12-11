/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Public C++17 SDK consumer for the HunyuanVideo 1.5 text_to_video end-to-end test.
// Replays caller-supplied CTHW initial latents through text_to_video, releases the
// model before reading the owned result, writes THWC float32 frames, and prints JSON.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <trtmc/video.hpp>
#include <vector>

namespace {

std::vector<float> read_floats(const char* path) {
    std::ifstream file(path, std::ios::binary);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(file)),
                                  std::istreambuf_iterator<char>());
    if (!file || bytes.empty() || bytes.size() % sizeof(float) != 0)
        throw std::runtime_error("LATENTS_F32 must be a non-empty float32 file");
    std::vector<float> values(bytes.size() / sizeof(float));
    std::copy(bytes.begin(), bytes.end(), reinterpret_cast<char*>(values.data()));
    return values;
}

double parse_f64(const char* arg) {
    const std::string text(arg);
    std::size_t consumed = 0;
    const double value = std::stod(text, &consumed);
    if (consumed != text.size() || !std::isfinite(value))
        throw std::invalid_argument("expected finite float: " + text);
    return value;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 8 && argc != 10) {
        std::cerr << "Usage: " << argv[0]
                  << " BUNDLE RUNTIME_ROOT PROMPT_FILE LATENTS_F32 NUM_STEPS FPS FRAMES_F32"
                     " [CFG_SCALE NEGATIVE_PROMPT]\n";
        return 2;
    }
    try {
        static_assert(sizeof(float) == 4, "latents and frames use float32");
        const std::string steps_text(argv[5]);
        std::size_t consumed = 0;
        const auto steps = std::stoll(steps_text, &consumed);
        if (consumed != steps_text.size() || steps < 1 || steps > 1000)
            throw std::invalid_argument("NUM_STEPS must be an integer in 1..1000");
        const double fps = parse_f64(argv[6]);
        if (!(fps > 0.0 && fps <= 240.0))
            throw std::invalid_argument("FPS must be in (0, 240]");
        std::ifstream prompt_file(argv[3], std::ios::binary);
        if (!prompt_file)
            throw std::runtime_error("Failed to read PROMPT_FILE");
        const std::string prompt((std::istreambuf_iterator<char>(prompt_file)),
                                 std::istreambuf_iterator<char>());
        auto latents = read_floats(argv[4]);

        auto result = [&] {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], options);
            const auto task = model.task<trtmc::TextToVideo>();
            const auto fields = task.config_fields();
            const bool declares_steps =
                std::any_of(fields.begin(), fields.end(), [](const trtmc::ConfigField& field) {
                    return field.name == "num_steps" && field.kind == trtmc::ConfigKind::I64;
                });
            if (!declares_steps)
                throw std::runtime_error(
                    "HunyuanVideo 1.5 must declare the integer Config field num_steps");
            trtmc::Config config;
            config.add("num_steps", static_cast<std::int64_t>(steps));
            config.add("fps", fps);
            if (argc == 10) {
                config.add("guidance_scale", parse_f64(argv[8]));
                config.add("negative_prompt", std::string(argv[9]));
            }
            return task.run({prompt, {latents.data(), latents.size()}}, config);
        }();
        latents.clear();
        latents.shrink_to_fit();

        const auto frames = result.frames();
        const auto timestamps = result.timestamps_seconds();
        if (frames.empty() || timestamps.size() != frames.size() ||
            result.conditioned_prefix_frames() != 0)
            throw std::runtime_error("video result has no frames, a prefix, or no clock");
        const auto height = frames[0].height;
        const auto width = frames[0].width;
        const auto expected = static_cast<std::uint64_t>(height) * width * 3ULL;
        const std::string output_name(argv[7]);
        if (output_name.empty() || output_name == "." || output_name == ".." ||
            output_name.find('/') != std::string::npos ||
            output_name.find('\\') != std::string::npos)
            throw std::invalid_argument(
                "FRAMES_F32 must be a plain filename in the working directory");
        std::FILE* output = std::fopen(output_name.c_str(), "wbx");
        if (!output)
            throw std::runtime_error("failed to create FRAMES_F32 exclusively");
        for (std::size_t index = 0; index < frames.size(); ++index) {
            const auto& frame = frames[index];
            if (frame.height != height || frame.width != width || frame.channels != 3 ||
                frame.pixel_count != expected || !frame.pixels ||
                !std::isfinite(timestamps[index]) ||
                std::fabs(timestamps[index] - static_cast<double>(index) / fps) > 1e-12) {
                std::fclose(output);
                throw std::runtime_error("frame " + std::to_string(index) + " contract mismatch");
            }
            for (std::size_t px = 0; px < frame.pixel_count; ++px) {
                const float value = frame.pixels[px];
                if (!std::isfinite(value) || value < 0.0F || value > 1.0F) {
                    std::fclose(output);
                    throw std::runtime_error("frame " + std::to_string(index) +
                                             " pixel outside [0, 1]");
                }
            }
            if (std::fwrite(frame.pixels, sizeof(float),
                            static_cast<std::size_t>(frame.pixel_count),
                            output) != static_cast<std::size_t>(frame.pixel_count)) {
                std::fclose(output);
                throw std::runtime_error("failed to write FRAMES_F32");
            }
        }
        if (std::fclose(output) != 0)
            throw std::runtime_error("failed to close FRAMES_F32");

        std::cout << "{\"task\":\"text_to_video\",\"frames\":" << frames.size()
                  << ",\"height\":" << height << ",\"width\":" << width << ",\"channels\":3}\n";
        std::cout.flush();
        if (!std::cout)
            throw std::runtime_error("failed to write the result shape");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
