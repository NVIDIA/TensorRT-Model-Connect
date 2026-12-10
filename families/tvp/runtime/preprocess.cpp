/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "preprocess.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace trtmc::tvp {
namespace {

struct Tap {
    int index;
    double weight;
};

std::vector<std::vector<Tap>> weights(int source, int target) {
    std::vector<std::vector<Tap>> spans(target);
    const double scale = double(source) / target;
    const double radius = std::max(1.0, scale);
    for (int out = 0; out < target; ++out) {
        const auto center = (out + 0.5) * scale;
        const int first = std::max(0, int(std::floor(center - radius + 0.5)));
        const int end = std::min(source, int(std::floor(center + radius + 0.5)));
        double total = 0;
        for (int in = first; in < end; ++in) {
            const auto weight = std::max(0.0, 1.0 - std::abs(in + 0.5 - center) / radius);
            spans[out].push_back({in, weight});
            total += weight;
        }
        for (auto& tap : spans[out])
            tap.weight /= total;
    }
    return spans;
}

int rounded_pixel(double value) {
    return std::clamp(int(std::floor(value + 0.5)), 0, 255);
}

} // namespace

void preprocess(const internal::ImageView& input, const FrameNormalization& normalization,
                float* output) {
    constexpr uint32_t max_edge = 16384;
    if (!input.data || input.channels != 3 || input.format != internal::ImageFormat::UInt8 ||
        input.height == 0 || input.width == 0 || input.height > max_edge ||
        input.width > max_edge || input.byte_size != size_t(input.width) * input.height * 3)
        throw std::invalid_argument("TVP requires contiguous uint8 RGB frames");

    const int height = input.height, width = input.width;
    const int longest = std::max(height, width);
    const int resized_height =
        height == longest ? kFrameSize : int(kFrameSize * (double(height) / longest));
    const int resized_width =
        width == longest ? kFrameSize : int(kFrameSize * (double(width) / longest));
    if (resized_height < 1 || resized_width < 1)
        throw std::invalid_argument("TVP frame aspect ratio is outside the resize profile");

    const auto* pixels = static_cast<const uint8_t*>(input.data);
    const auto rows = weights(height, resized_height), columns = weights(width, resized_width);
    std::vector<uint8_t> horizontal(size_t(height) * resized_width * 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < resized_width; ++x) {
            for (int channel = 0; channel < 3; ++channel) {
                double pixel = 0;
                for (const auto& tap : columns[x])
                    pixel += tap.weight * pixels[(size_t(y) * width + tap.index) * 3 + channel];
                horizontal[(size_t(y) * resized_width + x) * 3 + channel] = rounded_pixel(pixel);
            }
        }
    }

    constexpr size_t plane = kFrameSize * kFrameSize;
    std::fill_n(output, plane * 3, 0.0F);
    for (int y = 0; y < resized_height; ++y) {
        for (int x = 0; x < resized_width; ++x) {
            for (int channel = 0; channel < 3; ++channel) {
                double pixel = 0;
                for (const auto& tap : rows[y])
                    pixel += tap.weight *
                             horizontal[(size_t(tap.index) * resized_width + x) * 3 + channel];
                output[(2 - channel) * plane + size_t(y) * kFrameSize + x] =
                    (rounded_pixel(pixel) - normalization.mean[channel]) /
                    normalization.std[channel];
            }
        }
    }
}

} // namespace trtmc::tvp
