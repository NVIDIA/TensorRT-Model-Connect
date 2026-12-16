/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/deepseek_vl/runtime/image.h"

#include <array>
#include <limits>
#include <stdexcept>

int main() {
    using trtmc::deepseek_vl::preprocess;
    using trtmc::internal::ImageFormat;

    constexpr std::size_t area = 384 * 384;
    const std::array<std::uint8_t, 6> red{255, 0, 0, 255, 0, 0};
    const auto pixels = preprocess({red.data(), red.size(), 1, 2, 3, ImageFormat::UInt8});
    const auto border = (127.0F / 255.0F - 0.5F) / 0.5F;
    if (pixels.size() != 3 * area || pixels[95 * 384] != border || pixels[96 * 384] != 1.0F ||
        pixels[area + 96 * 384] != -1.0F || pixels[288 * 384] != border)
        throw std::runtime_error("DeepSeek-VL must center and normalize the RGB resize");
    const std::array<float, 3> invalid{1, std::numeric_limits<float>::infinity(), 0};
    try {
        preprocess({invalid.data(), sizeof(invalid), 1, 1, 3, ImageFormat::Float32});
    } catch (const std::invalid_argument&) {
        return 0;
    }
    throw std::runtime_error("DeepSeek-VL must reject nonfinite pixels");
}
