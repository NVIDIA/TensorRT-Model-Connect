/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pp_ocrv5_rec/runtime/preprocess.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::pp_ocrv5_rec {
std::vector<float> preprocess(const internal::ImageView& image) {
    if (!image.data || image.height == 0 || image.width == 0 || image.channels != 3)
        throw std::invalid_argument("pp_ocrv5_rec requires a nonempty RGB image");
    const bool bytes = image.format == internal::ImageFormat::UInt8;
    if (!bytes && image.format != internal::ImageFormat::Float32)
        throw std::invalid_argument("pp_ocrv5_rec accepts UInt8 or Float32 RGB");
    const auto elements = static_cast<uint64_t>(image.height) * image.width * 3;
    const auto element_bytes = bytes ? 1U : 4U;
    if (elements > image.byte_size / element_bytes || image.byte_size % element_bytes != 0)
        throw std::invalid_argument("pp_ocrv5_rec image storage does not match its shape");
    const auto resized_width = static_cast<int64_t>(std::ceil(48.0 * image.width / image.height));
    if (resized_width <= 0 || resized_width > 320)
        throw std::invalid_argument(
            "pp_ocrv5_rec image aspect ratio exceeds the 320-column profile");
    if (!bytes)
        for (uint64_t index = 0; index < elements; ++index) {
            const auto value = static_cast<const float*>(image.data)[index];
            if (!std::isfinite(value) || value < 0 || value > 1)
                throw std::invalid_argument("pp_ocrv5_rec float image must be finite in [0,1]");
        }
    struct Filter {
        std::vector<int64_t> indices;
        std::vector<float> weights;
    };
    auto filters = [](int64_t source, int64_t target) {
        const float scale = static_cast<float>(source) / target;
        const float support = std::max(scale, 1.0F);
        std::vector<Filter> result(static_cast<size_t>(target));
        for (int64_t out = 0; out < target; ++out) {
            const float center = (out + 0.5F) * scale;
            const auto begin = std::max<int64_t>(static_cast<int64_t>(center - support + 0.5F), 0);
            const auto end =
                std::min<int64_t>(static_cast<int64_t>(center + support + 0.5F), source);
            float total = 0;
            auto& filter = result[out];
            for (auto index = begin; index < end; ++index) {
                const auto weight = std::max(0.0F, 1 - std::abs((index + 0.5F - center) / support));
                filter.indices.push_back(index);
                filter.weights.push_back(weight);
                total += weight;
            }
            for (auto& weight : filter.weights)
                weight /= total;
        }
        return result;
    };
    const auto horizontal = filters(image.width, resized_width);
    const auto vertical = filters(image.height, 48);
    std::vector<float> intermediate(static_cast<size_t>(image.height) * resized_width * 3);
    for (uint32_t y = 0; y < image.height; ++y)
        for (int64_t x = 0; x < resized_width; ++x)
            for (int c = 0; c < 3; ++c) {
                float value = 0;
                const auto& filter = horizontal[x];
                for (size_t index = 0; index < filter.indices.size(); ++index) {
                    const auto source =
                        (static_cast<uint64_t>(y) * image.width + filter.indices[index]) * 3 + c;
                    const auto pixel =
                        bytes ? static_cast<float>(static_cast<const uint8_t*>(image.data)[source])
                              : static_cast<const float*>(image.data)[source] * 255.0F;
                    value += pixel * filter.weights[index];
                }
                intermediate[(y * resized_width + x) * 3 + c] = value;
            }
    std::vector<float> result(3 * 48 * 320, 0);
    for (int y = 0; y < 48; ++y)
        for (int64_t x = 0; x < resized_width; ++x)
            for (int c = 0; c < 3; ++c) {
                float value = 0;
                const auto& filter = vertical[y];
                for (size_t index = 0; index < filter.indices.size(); ++index)
                    value += intermediate[(filter.indices[index] * resized_width + x) * 3 + c] *
                             filter.weights[index];
                result[(c * 48 + y) * 320 + x] = (value / 255.0F) * 2.0F - 1.0F;
            }
    return result;
}
} // namespace trtmc::pp_ocrv5_rec
