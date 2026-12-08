/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/zoedepth/runtime/preprocess.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    try {
        if (argc != 6)
            throw std::invalid_argument("usage: zoedepth_preprocess MODE INPUT H W OUTPUT");
        const int h = std::stoi(argv[3]), w = std::stoi(argv[4]);
        if (h < 2 || w < 2 || h > 8192 || w > 8192)
            throw std::invalid_argument("invalid image geometry");
        const std::string mode(argv[1]);
        if (mode != "pre" && mode != "post")
            throw std::invalid_argument("zoedepth preprocess mode must be pre or post");
        const bool pre = mode == "pre";
        const std::size_t count = pre ? static_cast<std::size_t>(h) * w * 3 : 384 * 512;
        std::vector<float> source(count);
        std::ifstream input(argv[2], std::ios::binary);
        input.read(reinterpret_cast<char*>(source.data()), count * sizeof(float));
        if (!input)
            throw std::runtime_error("cannot read image input");
        const auto result = pre ? trtmc::zoedepth::preprocess(source.data(), h, w)
                                : trtmc::zoedepth::postprocess(source.data(), h, w);
        std::ofstream output(argv[5], std::ios::binary);
        output.write(reinterpret_cast<const char*>(result.data()), result.size() * sizeof(float));
        if (!output)
            throw std::runtime_error("cannot save processed image");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
