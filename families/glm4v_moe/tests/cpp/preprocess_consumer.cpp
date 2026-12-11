/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/glm4v_moe/runtime/preprocess.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument("usage: glm4v_moe_preprocess INPUT H W OUTPUT");
        const int h = std::stoi(argv[2]), w = std::stoi(argv[3]);
        if (h <= 0 || w <= 0 || h > 8192 || w > 8192)
            throw std::invalid_argument("invalid RGB fixture geometry");
        std::vector<float> pixels(static_cast<std::size_t>(h) * w * 3);
        std::ifstream input(argv[1], std::ios::binary);
        input.read(reinterpret_cast<char*>(pixels.data()), pixels.size() * sizeof(float));
        if (!input)
            throw std::runtime_error("cannot read RGB fixture");
        const auto prepared = trtmc::glm4v_moe::preprocess(pixels.data(), h, w);
        std::ofstream output(argv[4], std::ios::binary);
        output.write(reinterpret_cast<const char*>(prepared.data()),
                     prepared.size() * sizeof(float));
        if (!output)
            throw std::runtime_error("cannot save prepared RGB fixture");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
