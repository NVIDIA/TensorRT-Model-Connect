/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <trtmc/video.hpp>
#include <vector>

namespace {

std::string read_prompt(const char* path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("could not open prompt");
    return {std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
}

std::vector<float> read_latents(const char* path) {
    std::ifstream file(path, std::ios::ate | std::ios::binary);
    const auto bytes = file.tellg();
    if (!file || bytes <= 0 || bytes > std::streamoff{32 * 1024 * 1024} ||
        bytes % sizeof(float) != 0)
        throw std::runtime_error("invalid float32 latent input");
    std::vector<float> data(static_cast<std::size_t>(bytes) / sizeof(float));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(data.data()), bytes))
        throw std::runtime_error("could not read latent input");
    return data;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 10) {
        std::cerr << "Usage: sdk_consumer bundle runtime prompt latents negative_prompt steps "
                     "guidance fps output\n";
        return 2;
    }
    try {
        const auto prompt = read_prompt(argv[3]);
        const auto latents = read_latents(argv[4]);
        const auto fps = std::stod(argv[8]);
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        const auto task = model.task<trtmc::TextToVideo>();
        trtmc::Config rejected;
        rejected.add("num_steps", std::int64_t{133});
        bool rejected_steps = false;
        try {
            task.run({prompt, {latents.data(), latents.size()}}, rejected);
        } catch (const trtmc::Error& error) {
            rejected_steps = error.code() == TRTMC_INVALID_CONFIG;
        }
        if (!rejected_steps)
            throw std::runtime_error("repeating timesteps must be rejected as an invalid config");
        trtmc::Config config;
        config.add("negative_prompt", std::string(argv[5]));
        config.add("num_steps", static_cast<std::int64_t>(std::stoll(argv[6])));
        config.add("guidance_scale", std::stod(argv[7]));
        config.add("fps", fps);
        const auto result = task.run({prompt, {latents.data(), latents.size()}}, config);
        const auto frames = result.frames();
        const auto timestamps = result.timestamps_seconds();
        if (frames.empty() || timestamps.size() != frames.size() ||
            result.conditioned_prefix_frames() != 0)
            throw std::runtime_error("invalid SANA-Video result");
        std::ofstream output(argv[9], std::ios::binary);
        for (std::size_t i = 0; i < frames.size(); ++i) {
            const auto& frame = frames[i];
            if (!frame.pixels || frame.channels != 3 || frame.width != frames[0].width ||
                frame.height != frames[0].height || !std::isfinite(timestamps[i]) ||
                std::abs(timestamps[i] - static_cast<double>(i) / fps) > 1e-12)
                throw std::runtime_error("video frame or timestamp is invalid");
            output.write(reinterpret_cast<const char*>(frame.pixels),
                         static_cast<std::streamsize>(frame.pixel_count * sizeof(float)));
        }
        output.close();
        if (!output)
            throw std::runtime_error("could not write result frames");
        std::cout << frames.size() << ' ' << frames[0].height << ' ' << frames[0].width << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
