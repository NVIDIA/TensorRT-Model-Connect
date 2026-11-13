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
        const auto embedding = input.at("embedding").get<std::vector<float>>();
        const auto negative = input.value("negative_embedding", std::vector<float>{});
        const auto latents = input.value("initial_latents", std::vector<float>{});
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto result = model.task<trtmc::EmbeddingToImage>().run(
            {{embedding.data(), embedding.size()},
             {negative.data(), negative.size()},
             {latents.data(), latents.size()}},
            {{"seed", input.at("seed").get<int64_t>()},
             {"num_steps", input.at("num_steps").get<int64_t>()},
             {"guidance_scale", input.at("guidance_scale").get<double>()}});
        const auto pixels = result.pixels();
        std::ofstream raw(std::string(argv[4]) + ".f32", std::ios::binary);
        raw.write(reinterpret_cast<const char*>(pixels.data()), pixels.size() * sizeof(float));
        std::ofstream(argv[4]) << nlohmann::json{
            {"height", result.height()},
            {"width", result.width()},
            {"channels",
             result.channels()}}.dump();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
