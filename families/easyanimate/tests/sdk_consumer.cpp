/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/video.hpp"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
int main(int argc, char** argv) {
    if (argc != 5)
        return 2;
    try {
        nlohmann::json input;
        std::ifstream(argv[3]) >> input;
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::TextToVideo>();
        auto noise = input.value("initial_latents", std::vector<float>{});
        auto result =
            task.run({input.at("prompt").get<std::string>(), {noise.data(), noise.size()}},
                     {{"num_steps", input.at("num_steps").get<int64_t>()},
                      {"seed", input.at("seed").get<int64_t>()},
                      {"guidance_scale", input.at("guidance_scale").get<double>()}});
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
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
