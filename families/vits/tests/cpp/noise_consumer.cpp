/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/vits/runtime/noise.h"

#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc < 3)
            throw std::invalid_argument("expected seed and normal sample counts");
        trtmc::vits::Noise noise(std::stoull(argv[1]));
        if (std::string(argv[2]) == "--audio") {
            if (argc != 6)
                throw std::invalid_argument("expected text tokens, channels, and frames");
            const auto duration = noise.normal(2 * std::stoull(argv[3]));
            const auto acoustic =
                noise.transposed_normal(std::stoull(argv[4]), std::stoull(argv[5]));
            std::cout << nlohmann::json({{"duration", duration}, {"acoustic", acoustic}}).dump()
                      << '\n';
        } else {
            nlohmann::json values = nlohmann::json::array();
            for (int i = 2; i < argc; ++i)
                values.push_back(noise.normal(std::stoull(argv[i])));
            std::cout << values.dump() << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
