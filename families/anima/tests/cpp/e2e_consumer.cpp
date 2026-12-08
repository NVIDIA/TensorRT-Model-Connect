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
#include <stdexcept>
int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument("usage: anima_e2e BUNDLE ROOT REQUESTS OUTPUT_DIRECTORY");
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        auto model = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::IImageGeneration*>(model.get());
        if (!task)
            throw std::runtime_error("anima missing image-generation Task");
        auto results = nlohmann::json::array();
        trtmc::ImageGenerationConfig first;
        std::vector<float> expected;
        for (const auto& request : requests) {
            trtmc::ImageGenerationConfig config;
            config.num_steps = request.at("steps");
            config.guidance_scale = request.at("guidance_scale");
            config.negative_prompt = request.at("negative_prompt");
            config.initial_latents.resize(1024);
            std::ifstream input(request.at("initial_file").get<std::string>(), std::ios::binary);
            input.read(reinterpret_cast<char*>(config.initial_latents.data()),
                       1024 * sizeof(float));
            if (!input)
                throw std::runtime_error("cannot read initial latent fixture");
            const auto output = task->generate_image(request.at("prompt"), config);
            const auto name = "native-" + std::to_string(results.size()) + ".f32";
            std::ofstream out(std::filesystem::path(argv[4]) / name, std::ios::binary);
            out.write(reinterpret_cast<const char*>(output.pixels.data()),
                      output.pixels.size() * sizeof(float));
            if (!out)
                throw std::runtime_error("cannot write image fixture");
            results.push_back({{"file", name},
                               {"height", output.height},
                               {"width", output.width},
                               {"channels", output.channels},
                               {"num_frames", output.num_frames}});
            if (expected.empty()) {
                expected = output.pixels;
                first = config;
            }
        }
        for (int mode = 0; mode < 12; ++mode) {
            auto config = first;
            auto prompt = requests[0].at("prompt").get<std::string>();
            if (mode == 0)
                config.num_samples = 2;
            if (mode == 1)
                config.num_steps = 0;
            if (mode == 2)
                config.num_steps = 9;
            if (mode == 3)
                config.height = 63;
            if (mode == 4)
                config.guidance_scale = std::numeric_limits<float>::quiet_NaN();
            if (mode == 5)
                config.initial_latents.resize(5);
            if (mode == 6)
                config.initial_latents[0] = std::numeric_limits<float>::infinity();
            if (mode == 7)
                config.cfg_scale = 3;
            if (mode == 8)
                config.sde_gamma = 0;
            if (mode == 9)
                prompt = std::string(10000, 'a');
            if (mode == 10)
                prompt = std::string(1, static_cast<char>(0xff));
            if (mode == 11)
                config.seed = -2;
            bool rejected = false;
            try {
                task->generate_image(prompt, config);
            } catch (const std::exception&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("anima accepted unsupported request");
        }
        if (task->generate_image(requests[0].at("prompt"), first).pixels != expected)
            throw std::runtime_error("anima state leaked after rejected request");
        auto seeded = first;
        seeded.initial_latents.clear();
        seeded.seed = 417;
        const auto a = task->generate_image(requests[0].at("prompt"), seeded).pixels;
        if (task->generate_image(requests[0].at("prompt"), seeded).pixels != a)
            throw std::runtime_error("anima seeded noise is not reproducible");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
