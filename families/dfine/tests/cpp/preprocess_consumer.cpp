/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/dfine/runtime/preprocess.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument("usage: dfine_preprocess INPUT H W OUTPUT");
        const int h = std::stoi(argv[2]), w = std::stoi(argv[3]);
        if (h <= 0 || w <= 0 || h > 8192 || w > 8192)
            throw std::invalid_argument("invalid fixture geometry");
        std::vector<float> source(static_cast<std::size_t>(h) * w * 3);
        std::ifstream input(argv[1], std::ios::binary);
        input.read(reinterpret_cast<char*>(source.data()), source.size() * sizeof(float));
        if (!input)
            throw std::runtime_error("cannot read RGB fixture");
        const auto values = trtmc::dfine::preprocess(source.data(), h, w);
        std::ofstream output(argv[4], std::ios::binary);
        output.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
        if (!output)
            throw std::runtime_error("cannot save prepared image");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
