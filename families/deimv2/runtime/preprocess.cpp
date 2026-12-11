/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deimv2/runtime/preprocess.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace trtmc::deimv2 {
std::vector<float> preprocess(const internal::ImageView& image) {
    if (!image.data || image.height == 0 || image.width == 0 || image.channels != 3)
        throw std::invalid_argument("deimv2 requires a nonempty RGB image");
    const bool bytes = image.format == internal::ImageFormat::UInt8;
    if (!bytes && image.format != internal::ImageFormat::Float32)
        throw std::invalid_argument("deimv2 accepts UInt8 or Float32 RGB");
    const auto elements = static_cast<uint64_t>(image.height) * image.width * 3;
    const auto element_bytes = bytes ? 1U : 4U;
    if (elements > image.byte_size / element_bytes || image.byte_size % element_bytes != 0)
        throw std::invalid_argument("deimv2 image storage does not match its shape");
    constexpr int64_t resized_width = 640;
    constexpr float means[]{0.485F, 0.456F, 0.406F}, stds[]{0.229F, 0.224F, 0.225F};
    if (!bytes)
        for (uint64_t index = 0; index < elements; ++index) {
            const auto value = static_cast<const float*>(image.data)[index];
            if (!std::isfinite(value) || value < 0 || value > 1)
                throw std::invalid_argument("deimv2 float image must be finite in [0,1]");
        }
    struct Filter {
        int64_t first = 0;
        std::vector<double> weights;
        std::vector<int32_t> fixed_weights;
    };
    struct FilterAxis {
        std::vector<Filter> filters;
        int precision = 0;
    };
    auto make_filters = [bytes](int64_t source, int64_t target) {
        const double scale = static_cast<double>(source) / target;
        const double support = std::max(scale, 1.0);
        const double inverse_support = 1.0 / support;
        FilterAxis axis;
        axis.filters.resize(static_cast<size_t>(target));
        double max_weight = 0;
        for (int64_t out = 0; out < target; ++out) {
            const double center = (out + 0.5) * scale;
            auto& filter = axis.filters[out];
            filter.first = std::max<int64_t>(static_cast<int64_t>(center - support + 0.5), 0);
            const auto last =
                std::min<int64_t>(static_cast<int64_t>(center + support + 0.5), source);
            double total = 0;
            for (auto index = filter.first; index < last; ++index) {
                const double weight =
                    std::max(0.0, 1.0 - std::abs((index - center + 0.5) * inverse_support));
                filter.weights.push_back(weight);
                total += weight;
            }
            for (auto& weight : filter.weights) {
                weight /= total;
                max_weight = std::max(max_weight, weight);
            }
        }
        // The CPU UInt8 reference uses signed 16-bit coefficients and rounds
        // each pass independently. Keep enough bits to retain small coefficients.
        if (bytes) {
            while (axis.precision < 22 &&
                   std::round(max_weight * (1 << (axis.precision + 1))) < (1 << 15))
                ++axis.precision;
            const auto scale_factor = 1 << axis.precision;
            for (auto& filter : axis.filters) {
                filter.fixed_weights.reserve(filter.weights.size());
                for (const auto weight : filter.weights)
                    filter.fixed_weights.push_back(
                        static_cast<int32_t>(std::round(weight * scale_factor)));
            }
        }
        return axis;
    };
    auto round_byte = [](int32_t accumulated, int precision) {
        return std::min((accumulated + (1 << (precision - 1))) >> precision, 255);
    };
    constexpr int64_t resized_height = 640;
    const auto horizontal = make_filters(image.width, resized_width);
    const auto vertical = make_filters(image.height, resized_height);
    std::array<float, resized_width * 3> horizontal_row{};
    std::array<float, resized_width * 3> accumulated{};
    std::array<int32_t, resized_width * 3> accumulated_bytes{};
    int64_t cached_row = -1;
    std::vector<float> result(3 * resized_height * resized_width, 0);

    auto resize_row = [&](int64_t row) {
        for (int64_t x = 0; x < resized_width; ++x) {
            const auto& filter = horizontal.filters[x];
            const auto first = (static_cast<uint64_t>(row) * image.width + filter.first) * 3;
            for (int c = 0; c < 3; ++c) {
                if (bytes) {
                    const auto* pixels = static_cast<const uint8_t*>(image.data) + first + c;
                    int32_t sum = 0;
                    for (size_t i = 0; i < filter.fixed_weights.size(); ++i)
                        sum += pixels[i * 3] * filter.fixed_weights[i];
                    horizontal_row[x * 3 + c] = round_byte(sum, horizontal.precision);
                } else {
                    const auto* pixels = static_cast<const float*>(image.data) + first + c;
                    float sum = 0;
                    for (size_t i = 0; i < filter.weights.size(); ++i)
                        sum += pixels[i * 3] * 255.0F * static_cast<float>(filter.weights[i]);
                    horizontal_row[x * 3 + c] = sum;
                }
            }
        }
    };

    // Accumulate one output row at a time, reusing the last horizontal row
    // when adjacent output rows share it. The intermediate pixel storage
    // stays independent of the source height.
    for (int64_t y = 0; y < resized_height; ++y) {
        accumulated.fill(0);
        accumulated_bytes.fill(0);
        const auto& row_filter = vertical.filters[y];
        for (size_t tap = 0; tap < row_filter.weights.size(); ++tap) {
            const auto row = row_filter.first + static_cast<int64_t>(tap);
            if (row != cached_row) {
                resize_row(row);
                cached_row = row;
            }
            if (bytes) {
                const auto weight = row_filter.fixed_weights[tap];
                for (size_t i = 0; i < horizontal_row.size(); ++i)
                    accumulated_bytes[i] += static_cast<int32_t>(horizontal_row[i]) * weight;
            } else {
                const auto weight = static_cast<float>(row_filter.weights[tap]);
                for (size_t i = 0; i < horizontal_row.size(); ++i)
                    accumulated[i] += horizontal_row[i] * weight;
            }
        }
        for (int64_t x = 0; x < resized_width; ++x)
            for (int c = 0; c < 3; ++c) {
                const auto i = x * 3 + c;
                const float pixel =
                    bytes ? round_byte(accumulated_bytes[i], vertical.precision) : accumulated[i];
                result[(c * resized_height + y) * resized_width + x] =
                    (pixel / 255.0F - means[c]) / stds[c];
            }
    }
    return result;
}
} // namespace trtmc::deimv2
