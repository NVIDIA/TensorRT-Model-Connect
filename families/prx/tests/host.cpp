/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/prx/runtime/json.h"
#include "families/prx/runtime/sampling.h"
#include "families/prx/runtime/tokenizer.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    using namespace trtmc::prx;
    if (argc == 4 || argc == 6) {
        std::ifstream input(argv[1], std::ios::binary);
        if (!input)
            throw std::runtime_error("could not open the tokenizer asset");
        const std::string bytes((std::istreambuf_iterator<char>(input)), {});
        Tokenizer tokenizer(bytes, 256000);
        try {
            const auto limit = std::stoul(argv[3]);
            if (argc == 6)
                tokenizer.encode_prompts(argv[2], argv[4], std::string_view(argv[5]) == "guided",
                                         limit);
            else
                std::cout << nlohmann::json(tokenizer.encode(argv[2], limit)) << '\n';
            return 0;
        } catch (const std::invalid_argument& error) {
            std::cerr << error.what() << '\n';
            return 9;
        }
    }
    if (argc != 1)
        return 2;

    const auto raw = std::string_view{R"({"left":{"x":1},"right":{"x":2}})"};
    if (parse_unique_json(raw).at("right").at("x") != 2)
        return 7;
    try {
        parse_unique_json(R"({"left":{"x":1,"x":2}})");
        return 8;
    } catch (const std::invalid_argument&) {
    }

    // The reference shifts a linspace ending at the pre-shifted training sigma.
    const auto sigma = flow_match_sigmas(4, 3.0F);
    const std::vector<float> expected{1.0F, 0.857693F, 0.60215054F, 0.00892857F, 0.0F};
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (std::abs(sigma[i] - expected[i]) > 0.000005F)
            return 3;
    }
    // The BF16 timestep would round 729.125 to 728. The encoder uses FP32 sin/cos.
    const auto features = timestep_features(729.125F);
    if (std::abs(features[0] - std::cos(729.125F)) > 0.0001F ||
        std::abs(features[128] - std::sin(729.125F)) > 0.0001F)
        return 4;

    // The scheduler multiplies by an FP32 scalar and rounds the product once.
    std::vector<float> sample{0.0F};
    euler_step(sample, {13.125F}, 0.338139F, 0.214683F, true);
    if (sample[0] != -1.6171875F)
        return 6;

    const LatentShape shape{2, 2, 4};
    const std::vector<float> latents{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    const std::vector<float> patches{0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15};
    if (pack_latents(latents, shape) != patches || unpack_latents(patches, shape) != latents)
        return 5;
    return 0;
}
