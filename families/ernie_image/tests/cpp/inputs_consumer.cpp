/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/ernie_image/runtime/noise.h"
#include "families/ernie_image/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 3)
            throw std::invalid_argument("usage: ernie_image_inputs TOKENIZER INPUTS");
        std::ifstream t(argv[1]), f(argv[2]);
        trtmc::ernie_image::Tokenizer tokenizer(nlohmann::json::parse(t));
        const auto inputs = nlohmann::json::parse(f);
        nlohmann::json result = {{"ids", nlohmann::json::array()},
                                 {"noise", nlohmann::json::array()}};
        for (const auto& prompt : inputs.at("prompts"))
            result["ids"].push_back(tokenizer.encode(prompt));
        for (const auto& seed : inputs.at("seeds"))
            result["noise"].push_back(
                trtmc::ernie_image::Noise(seed.get<std::uint64_t>()).normal(256));
        std::cout << result.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
