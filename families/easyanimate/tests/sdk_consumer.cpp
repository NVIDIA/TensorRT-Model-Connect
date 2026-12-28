/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/video.hpp"

#include <chrono>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
int main(int argc, char** argv) {
    if (argc != 5)
        return 2;
    using Clock = std::chrono::steady_clock;
    auto secs = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double>(b - a).count();
    };
    try {
        const auto t_start = Clock::now();
        nlohmann::json input;
        std::ifstream(argv[3]) >> input;
        {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], options);
            const auto t_load = Clock::now();
            std::cerr << "[easyanimate_sdk] load=" << secs(t_start, t_load) << "s" << std::endl;
            auto task = model.task<trtmc::TextToVideo>();
            auto noise = input.value("initial_latents", std::vector<float>{});
            auto result =
                task.run({input.at("prompt").get<std::string>(), {noise.data(), noise.size()}},
                         {{"num_steps", input.at("num_steps").get<int64_t>()},
                          {"seed", input.at("seed").get<int64_t>()},
                          {"guidance_scale", input.at("guidance_scale").get<double>()}});
            const auto t_run = Clock::now();
            std::cerr << "[easyanimate_sdk] run=" << secs(t_load, t_run) << "s" << std::endl;
            auto frames = result.frames();
            std::ofstream raw(std::string(argv[4]) + ".f32", std::ios::binary);
            for (const auto& frame : frames)
                raw.write(reinterpret_cast<const char*>(frame.pixels),
                          static_cast<size_t>(frame.height) * frame.width * frame.channels *
                              sizeof(float));
            if (frames.empty())
                throw std::runtime_error("easyanimate SDK returned no frames");
            std::ofstream(argv[4]) << nlohmann::json{
                {"height", frames[0].height},
                {"width", frames[0].width},
                {"channels", frames[0].channels},
                {"frames", frames.size()}}.dump();
            const auto t_write = Clock::now();
            std::cerr << "[easyanimate_sdk] write=" << secs(t_run, t_write) << "s" << std::endl;
        }
        const auto t_end = Clock::now();
        std::cerr << "[easyanimate_sdk] total=" << secs(t_start, t_end) << "s" << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
