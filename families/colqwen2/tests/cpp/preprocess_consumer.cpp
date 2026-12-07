/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/colqwen2/runtime/preprocess.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
int main(int argc, char** argv) {
    try {
        if (argc != 3)
            return 1;
        std::vector<float> pixels(224 * 224 * 3);
        std::ifstream f(argv[1], std::ios::binary);
        f.read(reinterpret_cast<char*>(pixels.data()), pixels.size() * sizeof(float));
        if (!f)
            throw std::runtime_error("cannot read RGB fixture");
        const auto values = trtmc::colqwen2::preprocess({pixels.data(), pixels.size()}, 224, 224,
                                                        {.48145466F, .4578275F, .40821073F},
                                                        {.26862954F, .26130258F, .27577711F});
        std::ofstream out(argv[2], std::ios::binary);
        out.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
        return !out;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
