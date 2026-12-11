/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <trtmc/video.hpp>

namespace {
void write(const std::string& path, const float* values, std::size_t count) {
    std::ofstream stream(path, std::ios::binary);
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream.write(reinterpret_cast<const char*>(values),
                 static_cast<std::streamsize>(count * sizeof(float)));
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "usage: test_ltx2_sdk_cpp BUNDLE RUNTIME_ROOT OUTPUT_STEM PROMPT SEED\n";
        return 2;
    }
    try {
        std::size_t parsed = 0;
        const auto seed = std::stoll(argv[5], &parsed);
        if (parsed != std::string(argv[5]).size() || seed < 0 ||
            seed > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max()))
            throw std::invalid_argument("SDK seed must be an unsigned 32-bit integer");
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::TextToAudioVideo>();
        // These requests must fail before text encoding or GPU execution.
        for (const std::int64_t invalid : {std::int64_t{-1}, std::int64_t{4294967296}}) {
            bool rejected = false;
            try {
                task.run({argv[4]}, {{"seed", invalid}});
            } catch (const std::exception&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("LTX-2 accepted an out-of-range sampling seed");
        }
        const auto result = task.run({argv[4]}, {{"seed", seed}});
        const auto frames = result.frames();
        const auto audio = result.audio();
        const auto times = result.timestamps_seconds();
        if (frames.empty() || frames.size() != times.size() || audio.samples.empty() ||
            !audio.sample_rate || *audio.sample_rate != 24000 || audio.channels != 2 ||
            result.audio_start_seconds() != 0.0)
            throw std::runtime_error("LTX-2 omitted actual synchronized video/audio output");
        const auto width = frames[0].width;
        const auto height = frames[0].height;
        std::vector<float> video;
        std::vector<double> timestamps;
        for (std::size_t frame = 0; frame < frames.size(); ++frame) {
            const auto& image = frames[frame];
            if (image.width != width || image.height != height || image.channels != 3 ||
                image.pixel_count != static_cast<std::uint64_t>(width) * height * 3 ||
                !std::isfinite(times[frame]) || times[frame] < 0 ||
                (frame && times[frame] <= times[frame - 1]))
                throw std::runtime_error("LTX-2 invalid frame geometry or clock");
            video.insert(video.end(), image.pixels, image.pixels + image.pixel_count);
            timestamps.push_back(times[frame]);
        }
        for (const auto value : video)
            if (!std::isfinite(value) || value < 0 || value > 1)
                throw std::runtime_error("LTX-2 nonfinite or unnormalized video output");
        for (const auto value : audio.samples)
            if (!std::isfinite(value))
                throw std::runtime_error("LTX-2 nonfinite PCM output");
        const std::string stem = argv[3];
        write(stem + ".video.f32", video.data(), video.size());
        write(stem + ".audio.f32", audio.samples.data(), audio.samples.size());
        nlohmann::json metadata{
            {"width", width},
            {"height", height},
            {"num_frames", frames.size()},
            {"channels", 3},
            {"sample_rate", *audio.sample_rate},
            {"audio_channels", audio.channels},
            {"audio_samples", audio.samples.size()},
            {"audio_frames", audio.samples.size() / audio.channels},
            {"audio_start_seconds", result.audio_start_seconds()},
            {"timestamps_seconds", timestamps},
            {"fps",
             frames.size() > 1 ? (frames.size() - 1) / (times[times.size() - 1] - times[0]) : 0.0},
            {"video_layout", "THWC"},
            {"audio_layout", "interleaved"},
            {"dtype", "float32"},
            {"seed", seed}};
        std::ofstream stream(stem + ".json");
        stream.exceptions(std::ios::failbit | std::ios::badbit);
        stream << metadata.dump(2) << '\n';
        std::cout << metadata.dump() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
