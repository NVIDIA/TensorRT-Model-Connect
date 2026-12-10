/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/image.hpp"
#include "trtmc/runtime/family_loader.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: ernie_image_e2e BUNDLE RUNTIME_ROOT REQUESTS");
        std::ifstream f(argv[3]);
        const auto requests = nlohmann::json::parse(f);
        auto loaded = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::IImageGeneration*>(loaded.get());
        if (!task || std::string(task->task()) != "image_generation")
            throw std::runtime_error("ernie_image does not expose IImageGeneration");
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        const auto sdk_model = trtmc::Model::load(argv[1], options);
        const auto sdk = sdk_model.task<trtmc::TextToImage>();
        auto run = [&](const nlohmann::json& request) {
            trtmc::ImageGenerationConfig c;
            c.height = c.width = 64;
            c.seed = request.at("seed");
            c.num_steps = request.at("num_steps");
            c.guidance_scale = request.at("guidance_scale");
            c.negative_prompt = request.at("negative_prompt");
            if (request.contains("initial_latents"))
                c.initial_latents = request.at("initial_latents").get<std::vector<float>>();
            const auto prompt = request.at("prompt").get<std::string>();
            auto native = task->generate_image(prompt, c);
            trtmc::Config config;
            config.add("seed", static_cast<std::int64_t>(c.seed));
            config.add("num_steps", static_cast<std::int64_t>(c.num_steps));
            config.add("guidance_scale", static_cast<double>(c.guidance_scale));
            config.add("negative_prompt", c.negative_prompt);
            const auto result =
                sdk.run({prompt, {c.initial_latents.data(), c.initial_latents.size()}}, config);
            const auto pixels = result.pixels();
            if (!std::equal(pixels.begin(), pixels.end(), native.pixels.begin(),
                            native.pixels.end()))
                throw std::runtime_error("ernie_image SDK output differs from the legacy task");
            return native;
        };
        nlohmann::json results = nlohmann::json::array();
        for (const auto& request : requests) {
            const auto r = run(request);
            if (r.height != 64 || r.width != 64 || r.channels != 3 || r.num_frames != 1)
                throw std::runtime_error("ernie_image incorrect output geometry");
            results.push_back(r.pixels);
        }
        for (int invalid = 0; invalid < 9; ++invalid) {
            trtmc::ImageGenerationConfig c;
            c.num_steps = 2;
            c.seed = 42;
            c.guidance_scale = 1;
            std::string prompt = "Hello";
            switch (invalid) {
            case 0:
                c.num_steps = 0;
                break;
            case 1:
                c.height = 128;
                break;
            case 2:
                c.width = 128;
                break;
            case 3:
                c.num_samples = 2;
                break;
            case 4:
                c.guidance_scale = std::numeric_limits<float>::quiet_NaN();
                break;
            case 5:
                prompt = std::string(129, 'H');
                break;
            case 6:
                c.initial_latents = {1};
                break;
            case 7:
                c.initial_latents.resize(256, std::numeric_limits<float>::infinity());
                break;
            case 8:
                c.cfg_scale = 2;
                break;
            }
            bool rejected = false;
            try {
                (void)task->generate_image(prompt, c);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("ernie_image accepted invalid request");
            if (run(requests.at(0)).pixels != results.at(0).get<std::vector<float>>())
                throw std::runtime_error("ernie_image state leaked after rejected request");
        }
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
