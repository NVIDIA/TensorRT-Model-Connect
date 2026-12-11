/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <array>
#include <iostream>
#include <limits>
#include <trtmc/trtmc.hpp>

extern "C" int verify_deformable_detr_cpp(const char* bundle, const char* runtime,
                                          const float* pixels, uint32_t height, uint32_t width) {
    try {
        trtmc::LoadOptions options;
        options.runtime_root = runtime;
        const auto model = trtmc::Model::load(bundle, options);
        const auto task = model.task<trtmc::ImageToBoxes>();
        const std::array<float, 3> bad_pixel{0, std::numeric_limits<float>::quiet_NaN(), 0};
        try {
            (void)task.run({trtmc::ImageInput({bad_pixel.data(), bad_pixel.size()}, 1, 1)});
            return 0;
        } catch (const trtmc::Error& e) {
            if (e.code() != TRTMC_INVALID_ARGUMENT)
                throw;
        }
        const trtmc::ImageToBoxesRequest request{
            trtmc::ImageInput({pixels, static_cast<size_t>(height) * width * 3}, height, width)};
        try {
            (void)task.run(request, {{"unknown", int64_t{1}}});
            return 0;
        } catch (const trtmc::Error& e) {
            if (e.code() != TRTMC_INVALID_CONFIG)
                throw;
        }
        const auto result = task.run(request);
        return result.view().image_height == height && result.view().image_width == width;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 0;
    }
}
