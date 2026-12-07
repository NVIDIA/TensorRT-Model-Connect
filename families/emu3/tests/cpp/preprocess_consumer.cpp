/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/emu3/runtime/preprocess.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
int main(int argc, char** argv) {
    try {
        if (argc != 3)
            throw std::invalid_argument("usage: emu3_preprocess INPUT OUTPUT");
        std::vector<float> pixels(512 * 512 * 3);
        std::ifstream input(argv[1], std::ios::binary);
        input.read(reinterpret_cast<char*>(pixels.data()), pixels.size() * sizeof(float));
        if (!input)
            throw std::runtime_error("cannot read RGB input");
        const auto values =
            trtmc::emu3::preprocess(pixels.data(), 512, 512, {.5F, .5F, .5F}, {.5F, .5F, .5F});
        std::ofstream output(argv[2], std::ios::binary);
        output.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
        if (!output)
            throw std::runtime_error("cannot write normalized pixels");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
