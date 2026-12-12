/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pp_ocrv6_rec/runtime/preprocess.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::pp_ocrv6_rec {
std::vector<float> preprocess(const internal::ImageView& image) {
    if (!image.data || image.height == 0 || image.width == 0 || image.channels != 3)
        throw std::invalid_argument("pp_ocrv6_rec requires a nonempty RGB image");
    const bool bytes = image.format == internal::ImageFormat::UInt8;
    if (!bytes && image.format != internal::ImageFormat::Float32)
        throw std::invalid_argument("pp_ocrv6_rec accepts UInt8 or Float32 RGB");
    const auto elements = static_cast<uint64_t>(image.height) * image.width * 3;
    const auto element_bytes = bytes ? 1U : 4U;
    if (elements > image.byte_size / element_bytes || image.byte_size % element_bytes != 0)
        throw std::invalid_argument("pp_ocrv6_rec image storage does not match its shape");
    const auto resized_width = static_cast<int64_t>(std::ceil(48.0 * image.width / image.height));
    if (resized_width <= 0 || resized_width > 320)
        throw std::invalid_argument(
            "pp_ocrv6_rec image aspect ratio exceeds the 320-column profile");
    if (!bytes)
        for (uint64_t index = 0; index < elements; ++index) {
            const auto value = static_cast<const float*>(image.data)[index];
            if (!std::isfinite(value) || value < 0 || value > 1)
                throw std::invalid_argument("pp_ocrv6_rec float image must be finite in [0,1]");
        }
    auto pixel = [&](int64_t y, int64_t x, int channel) {
        y = std::clamp<int64_t>(y, 0, image.height - 1);
        x = std::clamp<int64_t>(x, 0, image.width - 1);
        const auto index = (y * image.width + x) * 3 + channel;
        return bytes ? static_cast<float>(static_cast<const uint8_t*>(image.data)[index])
                     : static_cast<const float*>(image.data)[index] * 255.0F;
    };
    std::vector<float> result(3 * 48 * 320, 0);
    for (int y = 0; y < 48; ++y) {
        const float sy = (y + 0.5F) * image.height / 48.0F - 0.5F;
        const auto y0 = static_cast<int64_t>(std::floor(sy));
        const float dy = sy - y0;
        for (int x = 0; x < resized_width; ++x) {
            const float sx = (x + 0.5F) * image.width / static_cast<float>(resized_width) - 0.5F;
            const auto x0 = static_cast<int64_t>(std::floor(sx));
            const float dx = sx - x0;
            for (int channel = 0; channel < 3; ++channel) {
                const auto c = 2 - channel;
                float value =
                    (1 - dy) * ((1 - dx) * pixel(y0, x0, c) + dx * pixel(y0, x0 + 1, c)) +
                    dy * ((1 - dx) * pixel(y0 + 1, x0, c) + dx * pixel(y0 + 1, x0 + 1, c));
                if (bytes)
                    value = std::nearbyint(value);
                result[(channel * 48 + y) * 320 + x] = (value / 255.0F) * 2.0F - 1.0F;
            }
        }
    }
    return result;
}
} // namespace trtmc::pp_ocrv6_rec
