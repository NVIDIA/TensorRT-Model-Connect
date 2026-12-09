/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_fixture.h"

#include <algorithm>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <trtmc/trtmc.hpp>

int main(int argc, char** argv) {
    if (argc != 8)
        return 2;
    try {
        auto result = [&] {
            const uint32_t h = clipseg_dimension(argv[4]), w = clipseg_dimension(argv[5]);
            size_t count = 0;
            std::unique_ptr<unsigned char, decltype(&std::free)> rgb(
                clipseg_read_rgb(argv[3], h, w, &count), &std::free);
            if (!rgb)
                throw std::invalid_argument("invalid RGB fixture");
            std::vector<float> pixels(count);
            std::transform(rgb.get(), rgb.get() + count, pixels.begin(),
                           [](unsigned char byte) { return static_cast<float>(byte) / 255.0F; });
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], options);
            auto task = model.task<trtmc::ImageTextToForegroundProbabilityMap>();
            auto image = trtmc::ImageInput({pixels.data(), pixels.size()}, h, w);
            return task.run({image, argv[6]});
        }();
        return clipseg_write_map(argv[7], result.view().probabilities) ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
