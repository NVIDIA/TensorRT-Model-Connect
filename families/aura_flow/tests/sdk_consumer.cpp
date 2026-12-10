/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <trtmc/image.hpp>
#include <trtmc/trtmc.hpp>

int main(int argc, char** argv) {
    if (argc != 6)
        return 2;
    try {
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::TextToImage>();
        const trtmc::Config sampling{
            {"num_steps", std::int64_t{2}}, {"guidance_scale", 1.0}, {"seed", std::int64_t{410}}};

        const float wrong = 0.0F;
        bool rejected = false;
        try {
            (void)task.run({argv[3], {&wrong, 1}}, sampling);
        } catch (const std::exception& error) {
            rejected = std::string(error.what()).find("initial latents") != std::string::npos;
        }
        if (!rejected)
            throw std::runtime_error("an invalid latent count was not rejected");

        const std::string too_long(65537, 'a');
        for (const bool negative : {false, true}) {
            rejected = false;
            try {
                if (negative) {
                    const trtmc::Config oversized_negative{{"guidance_scale", 3.5},
                                                           {"negative_prompt", too_long}};
                    (void)task.run({argv[3], {}}, oversized_negative);
                } else {
                    (void)task.run({too_long, {}}, sampling);
                }
            } catch (const std::exception& error) {
                rejected = std::string(error.what()).find("65536 UTF-8 bytes") != std::string::npos;
            }
            if (!rejected)
                throw std::runtime_error("an oversized prompt was not rejected");
        }

        const auto image = task.run({argv[3], {}}, sampling);
        const auto height = std::stoul(argv[4]);
        const auto width = std::stoul(argv[5]);
        const auto pixels = image.pixels();
        if (image.height() != height || image.width() != width || image.channels() != 3 ||
            pixels.size() != height * width * 3)
            throw std::runtime_error("unexpected image dimensions");
        for (const float pixel : pixels) {
            if (!std::isfinite(pixel) || pixel < 0.0F || pixel > 1.0F)
                throw std::runtime_error("invalid image pixel");
        }
        const auto extrema = std::minmax_element(pixels.begin(), pixels.end());
        if (*extrema.first == *extrema.second)
            throw std::runtime_error("constant image");
    } catch (const std::exception& error) {
        std::cerr << "AuraFlow C++ SDK: " << error.what() << '\n';
        return 1;
    }
    std::cout << "AuraFlow C++ SDK accepted generation and rejected invalid initial latents\n";
}
