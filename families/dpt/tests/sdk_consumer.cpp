/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_image.h"

#include <memory>
#include <stdexcept>
#include <trtmc/trtmc.hpp>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 5)
        return 1;
    try {
        int height, width, channels;
        auto result = [&] {
            std::unique_ptr<unsigned char, decltype(&stbi_image_free)> rgb(
                stbi_load(argv[3], &width, &height, &channels, 3), &stbi_image_free);
            if (!rgb)
                throw std::runtime_error("unable to decode the input image");
            const auto count = static_cast<std::size_t>(height) * width * 3;
            std::vector<float> pixels(count);
            for (std::size_t i = 0; i < count; ++i)
                pixels[i] = rgb.get()[i] / 255.0F;
            trtmc::LoadOptions load;
            load.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], load);
            auto task = model.task<trtmc::ImageToRelativeDepth>();
            if (!task.config_fields().empty())
                throw std::runtime_error("DPT must expose no runtime Config fields");
            trtmc::ImageInput input({pixels.data(), pixels.size()}, height, width);
            try {
                (void)task.run({input}, {{"unknown", true}});
                throw std::runtime_error("unexpectedly accepted unknown Config");
            } catch (const trtmc::Error& error) {
                if (error.code() != TRTMC_INVALID_CONFIG)
                    throw;
            }
            return task.run({input});
        }();
        return write_depth(argv[4], result.view().depth, height, width) ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
