/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <trtmc/image.hpp>
#include <trtmc/trtmc.hpp>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
    try {
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::TextToImage>();
        const trtmc::Config config{{"num_steps", std::int64_t{2}},
                                   {"prior_steps", std::int64_t{2}},
                                   {"seed", std::int64_t{42}}};
        const auto image = task.run({"A red apple on a white plate", {}}, config);
        if (image.channels() != 3 || image.height() != 512 || image.width() != 512 ||
            image.pixels().size() != 512U * 512U * 3U)
            throw std::runtime_error("unexpected Kandinsky output geometry");
        for (auto value : image.pixels()) {
            if (!std::isfinite(value) || value < 0.0F || value > 1.0F)
                throw std::runtime_error("invalid Kandinsky pixel");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
