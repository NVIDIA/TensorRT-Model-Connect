/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/runtime/family_loader.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
trtmc::ImageGenerationConfig config_for(const nlohmann::json& r) {
    trtmc::ImageGenerationConfig c;
    c.num_steps = r.at("steps");
    c.guidance_scale = r.at("guidance_scale");
    c.height = 64;
    c.width = 64;
    c.seed = 337;
    c.initial_latents.resize(2048);
    std::ifstream input(r.at("initial_file").get<std::string>(), std::ios::binary);
    input.read(reinterpret_cast<char*>(c.initial_latents.data()), 2048 * sizeof(float));
    if (!input)
        throw std::runtime_error("cannot read video latent fixture");
    return c;
}
int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument(
                "usage: hunyuan_video_e2e BUNDLE ROOT INPUTS OUTPUT_DIRECTORY");
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        auto model = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::IImageGeneration*>(model.get());
        if (!task)
            throw std::runtime_error("hunyuan_video missing image-generation Task");
        auto results = nlohmann::json::array();
        std::vector<float> first;
        for (const auto& r : requests) {
            const auto image = task->generate_image(r.at("prompt"), config_for(r));
            const auto name = "native-" + std::to_string(results.size()) + ".f32";
            std::ofstream out(std::filesystem::path(argv[4]) / name, std::ios::binary);
            out.write(reinterpret_cast<const char*>(image.pixels.data()),
                      image.pixels.size() * sizeof(float));
            if (!out)
                throw std::runtime_error("cannot write video fixture");
            results.push_back({{"file", name},
                               {"height", image.height},
                               {"width", image.width},
                               {"channels", image.channels},
                               {"num_frames", image.num_frames}});
            if (first.empty())
                first = image.pixels;
        }
        for (int mode = 0; mode < 16; ++mode) {
            auto c = config_for(requests[0]);
            auto prompt = requests[0].at("prompt").get<std::string>();
            if (mode == 0)
                c.num_steps = 0;
            if (mode == 1)
                c.num_steps = 9;
            if (mode == 2)
                c.num_samples = 2;
            if (mode == 3)
                c.seed = -2;
            if (mode == 4)
                c.height = 32;
            if (mode == 5)
                c.width = 32;
            if (mode == 6)
                c.guidance_scale = .5F;
            if (mode == 7)
                c.guidance_scale = 21;
            if (mode == 8)
                c.guidance_scale = std::numeric_limits<float>::quiet_NaN();
            if (mode == 9)
                c.cfg_scale = 2;
            if (mode == 10)
                c.negative_prompt = "noise";
            if (mode == 11)
                c.initial_latents.resize(2047);
            if (mode == 12)
                c.initial_latents[0] = std::numeric_limits<float>::infinity();
            if (mode == 13)
                prompt = std::string(1, static_cast<char>(0xff));
            if (mode == 14)
                prompt = std::string(10000, '?');
            if (mode == 15)
                prompt = "A caf&eacute;";
            bool rejected = false;
            try {
                task->generate_image(prompt, c);
            } catch (const std::exception&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("hunyuan_video accepted an unsupported request");
        }
        auto c = config_for(requests[0]);
        c.num_steps = -1;
        c.guidance_scale = -1;
        c.height = 0;
        c.width = 0;
        if (task->generate_image(requests[0].at("prompt"), c).pixels != first)
            throw std::runtime_error("hunyuan_video defaults or rejection recovery changed output");
        c.num_steps = 1;
        c.initial_latents.clear();
        const auto seeded = task->generate_image("Ocean waves.", c).pixels;
        if (task->generate_image("Ocean waves.", c).pixels != seeded)
            throw std::runtime_error("hunyuan_video seeded generation changed output");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
