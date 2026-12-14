/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/cosmos2_video/runtime/noise.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc == 4) {
            const auto count = std::stoul(argv[1]), seed = std::stoul(argv[2]);
            if (!count || count > 10000000 || seed > 4294967295UL)
                throw std::invalid_argument("invalid noise replay dimensions");
            auto values = trtmc::cosmos2_video::gaussian(seed, count);
            std::ofstream output(argv[3], std::ios::binary);
            output.write(reinterpret_cast<const char*>(values.data()),
                         values.size() * sizeof(float));
            if (!output)
                throw std::runtime_error("noise replay could not be written");
            return 0;
        }
        if (argc != 1)
            return 2;
        const auto values = trtmc::cosmos2_video::gaussian(42, 100000);
        if (values != trtmc::cosmos2_video::gaussian(42, 100000) ||
            values == trtmc::cosmos2_video::gaussian(43, 100000))
            throw std::runtime_error("noise seed does not select a deterministic stream");
        double mean = 0, square = 0;
        for (auto value : values) {
            if (!std::isfinite(value))
                throw std::runtime_error("nonfinite Gaussian sample");
            mean += value;
            square += value * value;
        }
        mean /= values.size();
        square /= values.size();
        if (std::abs(mean) > .02 || std::abs(square - 1) > .02)
            throw std::runtime_error("invalid Gaussian moments");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
