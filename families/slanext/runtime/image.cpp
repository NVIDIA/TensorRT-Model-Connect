/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/slanext/runtime/image.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace trtmc::slanext {
namespace {

constexpr int kScale = 2048;

struct Sample {
    int lower;
    int upper;
    int upper_weight;
};

int resized_extent(int extent, int long_side) {
    const double scaled = extent * (static_cast<double>(kImageSize) / long_side);
    const auto lower = static_cast<int>(scaled);
    const double fraction = scaled - lower;
    // Match Python round() on exact ties and keep one-pixel axes usable.
    return std::max(1, lower + (fraction > 0.5 || (fraction == 0.5 && lower % 2 != 0)));
}

std::vector<Sample> coordinates(int source, int target) {
    std::vector<Sample> result;
    result.reserve(target);
    const float scale = static_cast<float>(source) / static_cast<float>(target);
    for (int index = 0; index < target; ++index) {
        // Use separate operations to match the reference's float32 coordinate tensors.
        const volatile float center = (static_cast<float>(index) + 0.5F) * scale;
        const float position = center - 0.5F;
        const auto lower = static_cast<int>(std::floor(position));
        if (lower < 0) {
            result.push_back({0, 0, 0});
        } else if (lower >= source - 1) {
            result.push_back({source - 1, source - 1, 0});
        } else {
            const auto weight =
                static_cast<int>((position - static_cast<float>(lower)) * kScale + 0.5F);
            result.push_back({lower, lower + 1, weight});
        }
    }
    return result;
}

std::vector<std::uint8_t> image_bytes(const internal::ImageView& image) {
    if (!image.data || !image.height || !image.width || image.channels != 3 ||
        image.height > 8192 || image.width > 8192 ||
        (image.format != internal::ImageFormat::UInt8 &&
         image.format != internal::ImageFormat::Float32))
        throw std::invalid_argument("SLANeXt requires one nonempty host RGB image");
    const std::uint64_t count = static_cast<std::uint64_t>(image.height) * image.width * 3;
    if (count > 3ULL * 4096 * 4096)
        throw std::invalid_argument("SLANeXt RGB image exceeds the 16-megapixel work limit");
    const std::size_t item_size = image.format == internal::ImageFormat::UInt8 ? 1 : sizeof(float);
    if (count > std::numeric_limits<std::size_t>::max() / item_size ||
        image.byte_size != count * item_size)
        throw std::invalid_argument("SLANeXt RGB storage does not match its dimensions");
    std::vector<std::uint8_t> result(static_cast<std::size_t>(count));
    if (image.format == internal::ImageFormat::UInt8) {
        std::memcpy(result.data(), image.data, result.size());
    } else {
        const auto* bytes = static_cast<const unsigned char*>(image.data);
        for (std::size_t i = 0; i < result.size(); ++i) {
            float value;
            std::memcpy(&value, bytes + i * sizeof(float), sizeof(float));
            if (!std::isfinite(value) || value < 0 || value > 1)
                throw std::invalid_argument("SLANeXt float RGB pixels must be finite in [0,1]");
            result[i] = static_cast<std::uint8_t>(std::lround(value * 255.0F));
        }
    }
    return result;
}

} // namespace

std::vector<float> preprocess(const internal::ImageView& image) {
    const auto bytes = image_bytes(image);
    const auto width = static_cast<int>(image.width);
    const auto height = static_cast<int>(image.height);
    const int long_side = std::max(width, height);
    const int target_width = resized_extent(width, long_side);
    const int target_height = resized_extent(height, long_side);
    const auto cols = coordinates(width, target_width);
    const auto rows = coordinates(height, target_height);
    // The reference fuses rescaling into the normalization constants in FP32.
    constexpr float mean[]{0.485F * 255.0F, 0.456F * 255.0F, 0.406F * 255.0F};
    constexpr float stddev[]{0.229F * 255.0F, 0.224F * 255.0F, 0.225F * 255.0F};
    constexpr auto area = static_cast<std::size_t>(kImageSize) * kImageSize;
    std::vector<float> result(area * 3, 0.0F);
    for (int dst_y = 0; dst_y < target_height; ++dst_y) {
        const auto [top, bottom, bottom_weight] = rows[dst_y];
        for (int dst_x = 0; dst_x < target_width; ++dst_x) {
            const auto [left, right, right_weight] = cols[dst_x];
            for (std::size_t channel = 0; channel < 3; ++channel) {
                const auto pixel = [&](int y, int x) {
                    return bytes[(static_cast<std::size_t>(y) * width + x) * 3 + channel];
                };
                const int upper =
                    (kScale - right_weight) * pixel(top, left) + right_weight * pixel(top, right);
                const int lower = (kScale - right_weight) * pixel(bottom, left) +
                                  right_weight * pixel(bottom, right);
                const int rounded =
                    ((kScale - bottom_weight) * upper + bottom_weight * lower + (1 << 21)) >> 22;
                result[channel * area + static_cast<std::size_t>(dst_y) * kImageSize + dst_x] =
                    (static_cast<float>(rounded) - mean[channel]) / stddev[channel];
            }
        }
    }
    return result;
}

} // namespace trtmc::slanext
