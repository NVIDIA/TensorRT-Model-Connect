/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/image.hpp"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
int main(int argc, char** argv) {
    if (argc != 5)
        return 2;
    try {
        nlohmann::json input;
        std::ifstream(argv[3]) >> input;
        std::vector<float> latents;
        if (input.contains("initial_latents"))
            latents = input.at("initial_latents").get<std::vector<float>>();
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto result = model.task<trtmc::TextToImage>().run(
            {input.at("prompt").get<std::string>(), {latents.data(), latents.size()}},
            {{"seed", input.value("seed", int64_t{0})},
             {"num_steps", input.at("num_steps").get<int64_t>()},
             {"guidance_scale", input.at("guidance_scale").get<double>()}});
        const auto pixels = result.pixels();
        std::ofstream raw(std::string(argv[4]) + ".f32", std::ios::binary);
        raw.write(reinterpret_cast<const char*>(pixels.data()), pixels.size() * sizeof(float));
        std::ofstream metadata(argv[4]);
        metadata << nlohmann::json{{"height", result.height()},
                                   {"width", result.width()},
                                   {"channels", result.channels()}}
                        .dump();
        raw.close();
        metadata.close();
        if (!raw || !metadata)
            throw std::runtime_error("cannot write SDK evidence outputs");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
