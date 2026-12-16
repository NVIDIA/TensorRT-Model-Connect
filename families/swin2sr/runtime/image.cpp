/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/swin2sr/runtime/image.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::swin2sr {
namespace {

constexpr int kWindow = 8;
constexpr int kChannels = 3;

// Symmetric padding includes the last source pixel at the reflection boundary.
int symmetric_index(int index, int extent) {
    return index < extent ? index : 2 * extent - 1 - index;
}

float validate_sample(float value) {
    if (!std::isfinite(value) || value < 0.0F || value > 1.0F)
        throw std::invalid_argument("swin2sr requires finite RGB samples in [0, 1]");
    return value;
}

float clamp_output(float value) {
    if (!std::isfinite(value))
        throw std::runtime_error("swin2sr produced a nonfinite output sample");
    return std::clamp(value, 0.0F, 1.0F);
}

} // namespace

void Geometry::validate() const {
    if (height < kMinImageSize || height > kMaxImageSize || width < kMinImageSize ||
        width > kMaxImageSize)
        throw std::invalid_argument("swin2sr image dimensions must be in [8, 511]");
}

std::int32_t Geometry::padded_height() const {
    return (height / kWindow + 1) * kWindow;
}

std::int32_t Geometry::padded_width() const {
    return (width / kWindow + 1) * kWindow;
}

std::vector<float> prepare_image(const float* rgb, Geometry geometry) {
    geometry.validate();
    if (rgb == nullptr)
        throw std::invalid_argument("swin2sr requires an RGB input");
    const int height = geometry.padded_height();
    const int width = geometry.padded_width();
    std::vector<float> planar(kChannels * height * width);
    for (int row = 0; row < height; ++row) {
        const int source_row = symmetric_index(row, geometry.height);
        for (int col = 0; col < width; ++col) {
            const int source_col = symmetric_index(col, geometry.width);
            const auto* pixel = rgb + kChannels * (source_row * geometry.width + source_col);
            for (int channel = 0; channel < kChannels; ++channel)
                planar[(channel * height + row) * width + col] = validate_sample(pixel[channel]);
        }
    }
    return planar;
}

ImageResult unpack_image(const float* planar, Geometry geometry) {
    geometry.validate();
    if (planar == nullptr)
        throw std::runtime_error("swin2sr reconstruction buffer is missing");
    ImageResult result;
    result.height = kScale * geometry.height;
    result.width = kScale * geometry.width;
    result.channels = kChannels;
    result.pixels.resize(kChannels * result.height * result.width);
    const int padded_height = kScale * geometry.padded_height();
    const int padded_width = kScale * geometry.padded_width();
    for (int row = 0; row < result.height; ++row)
        for (int col = 0; col < result.width; ++col)
            for (int channel = 0; channel < kChannels; ++channel)
                result.pixels[(row * result.width + col) * kChannels + channel] =
                    clamp_output(planar[(channel * padded_height + row) * padded_width + col]);
    return result;
}

} // namespace trtmc::swin2sr
