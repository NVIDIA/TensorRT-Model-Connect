/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/bundle.h"
#include "trtmc/image.hpp"
#include "trtmc/runtime/family_loader.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument(
                "usage: ddpm_e2e BUNDLE RUNTIME_ROOT REQUESTS_JSON PLAN_OUTPUT");
        {
            const trtmc::BundleReader bundle(argv[1]);
            std::ofstream output(argv[4], std::ios::binary);
            bundle.copy_section("unet.plan", output);
            if (!output)
                throw std::runtime_error(
                    "could not extract the DDPM denoiser for boundary comparison");
        }
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        auto model = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::IImageGeneration*>(model.get());
        if (!task || std::string(task->task()) != "image_generation")
            throw std::runtime_error("DDPM does not expose the abstract image generation Task");
        nlohmann::json results = nlohmann::json::array();
        for (const auto& request : requests) {
            trtmc::ImageGenerationConfig config;
            config.seed = request.at("seed");
            config.num_steps = request.at("num_steps");
            config.initial_latents = request.at("initial_latents").get<std::vector<float>>();
            const auto result = task->generate_image("", config);
            results.push_back({{"height", result.height},
                               {"width", result.width},
                               {"channels", result.channels},
                               {"num_frames", result.num_frames},
                               {"pixels", result.pixels}});
        }
        {
            auto sdk = trtmc::Model::load(argv[1], {.runtime_root = argv[2]});
            const auto& first = requests.at(0);
            const auto latents = first.at("initial_latents").get<std::vector<float>>();
            const auto generated = sdk.task<trtmc::TextToImage>().run(
                {"", {latents.data(), latents.size()}},
                {{"seed", first.at("seed").get<std::int64_t>()},
                 {"num_steps", first.at("num_steps").get<std::int64_t>()}});
            const auto expected = results.at(0).at("pixels").get<std::vector<float>>();
            const auto pixels = generated.pixels();
            if (!std::equal(pixels.begin(), pixels.end(), expected.begin(), expected.end()))
                throw std::runtime_error("DDPM public SDK output differs from the native Task");
        }
        bool rejected = false;
        try {
            trtmc::ImageGenerationConfig invalid;
            invalid.num_steps = 0;
            task->generate_image("", invalid);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("DDPM accepted zero inference steps");
        trtmc::ImageGenerationConfig retry;
        retry.seed = requests.at(0).at("seed");
        retry.num_steps = requests.at(0).at("num_steps");
        retry.initial_latents = requests.at(0).at("initial_latents").get<std::vector<float>>();
        if (task->generate_image("", retry).pixels !=
            results.at(0).at("pixels").get<std::vector<float>>())
            throw std::runtime_error("DDPM request state leaked after a rejected request");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
