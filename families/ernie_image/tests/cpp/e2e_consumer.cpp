/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/runtime/family_loader.h"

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
        auto run = [&](const nlohmann::json& request) {
            trtmc::ImageGenerationConfig c;
            c.height = c.width = 64;
            c.seed = request.at("seed");
            c.num_steps = request.at("num_steps");
            c.guidance_scale = request.at("guidance_scale");
            c.negative_prompt = request.at("negative_prompt");
            if (request.contains("initial_latents"))
                c.initial_latents = request.at("initial_latents").get<std::vector<float>>();
            return task->generate_image(request.at("prompt"), c);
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
