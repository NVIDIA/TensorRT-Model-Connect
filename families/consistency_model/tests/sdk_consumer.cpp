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
        auto result = model.task<trtmc::ClassIdToImage>().run(
            {input.at("class_id").get<uint64_t>(), {latents.data(), latents.size()}},
            {{"seed", input.value("seed", int64_t{0})}});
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
