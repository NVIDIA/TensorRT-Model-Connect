/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/image.hpp"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
    try {
        nlohmann::json input;
        std::cin >> input;
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        const auto model = trtmc::Model::load(argv[1], options);
        const auto task = model.task<trtmc::TextToImage>();
        trtmc::Config invalid;
        invalid.add("guidance_scale", 1e36);
        bool rejected = false;
        try {
            task.run({"invalid guidance"}, invalid);
        } catch (const std::exception& error) {
            rejected = std::string(error.what()).find("scaled guidance") != std::string::npos;
        }
        if (!rejected)
            throw std::runtime_error("Scaled guidance overflow was not rejected");
        const auto latents = input.at("initial_latents").get<std::vector<float>>();
        trtmc::Config config;
        config.add("num_steps", input.at("num_steps").get<int64_t>());
        config.add("seed", input.at("seed").get<int64_t>());
        config.add("guidance_scale", input.at("guidance_scale").get<double>());
        const auto result = task.run(
            {input.at("prompt").get<std::string>(), {latents.data(), latents.size()}}, config);
        const auto pixels = result.pixels();
        std::ofstream output(input.at("output_path").get<std::string>(), std::ios::binary);
        output.write(reinterpret_cast<const char*>(pixels.data()), pixels.size() * sizeof(float));
        if (!output)
            throw std::runtime_error("Could not write SDK image output");
        std::cout << nlohmann::json{{"height", result.height()},
                                    {"width", result.width()},
                                    {"channels", result.channels()}}
                         .dump()
                  << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
