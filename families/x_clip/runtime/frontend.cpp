/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/x_clip/runtime/frontend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace trtmc::x_clip {
namespace {

constexpr std::uint32_t kMaxImageSize = 4096;
constexpr std::uint32_t kMaxResizeSize = 4096;
constexpr int kCoefficientBits = 22;
constexpr std::int64_t kCoefficientScale = std::int64_t{1} << kCoefficientBits;

struct BilinearSpan {
    int first;
    std::vector<std::int32_t> weights;
};

// PIL's bilinear antialiasing widens the triangle when reducing a frame.
// Compute only the output region retained by the center crop.
std::vector<BilinearSpan> crop_plan(int input, int resized) {
    const double scale = static_cast<double>(input) / resized;
    const double width = std::max(1.0, scale);
    const double inverse_width = 1.0 / width;
    const int crop_offset = (resized - kFrameSize) / 2;
    std::vector<BilinearSpan> plan;
    plan.reserve(kFrameSize);
    for (int i = 0; i < kFrameSize; ++i) {
        const double center = (i + crop_offset + 0.5) * scale;
        const int first = std::max(0, static_cast<int>(center - width + 0.5));
        const int end = std::min(input, static_cast<int>(center + width + 0.5));
        BilinearSpan span{first, {}};
        double total = 0.0;
        for (int j = first; j < end; ++j)
            total += std::max(0.0, 1.0 - std::abs((j - center + 0.5) * inverse_width));
        for (int j = first; j < end; ++j) {
            const double weight = std::max(0.0, 1.0 - std::abs((j - center + 0.5) * inverse_width));
            span.weights.push_back(static_cast<std::int32_t>(
                std::lround(weight / total * static_cast<double>(kCoefficientScale))));
        }
        plan.push_back(std::move(span));
    }
    return plan;
}

std::uint8_t apply_span(const std::uint8_t* input, std::size_t stride, const BilinearSpan& span) {
    std::int64_t sum = kCoefficientScale / 2;
    for (std::size_t i = 0; i < span.weights.size(); ++i)
        sum += static_cast<std::int64_t>(input[(span.first + i) * stride]) * span.weights[i];
    return static_cast<std::uint8_t>(std::min<std::int64_t>(255, sum >> kCoefficientBits));
}

std::vector<std::uint8_t> resize_rgb(const std::uint8_t* input, int height, int width) {
    const int shortest = std::min(height, width);
    const int resized_h = kFrameSize * height / shortest;
    const int resized_w = kFrameSize * width / shortest;
    if (std::max(resized_h, resized_w) > static_cast<int>(kMaxResizeSize))
        throw std::invalid_argument("X-CLIP frame aspect ratio exceeds the resize limit");
    const auto x = crop_plan(width, resized_w);
    const auto y = crop_plan(height, resized_h);
    const std::size_t row_size = kFrameSize * 3;
    std::vector<std::uint8_t> intermediate(static_cast<std::size_t>(height) * row_size);
    for (int row = 0; row < height; ++row) {
        const auto* source = input + static_cast<std::size_t>(row) * width * 3;
        for (int col = 0; col < kFrameSize; ++col)
            for (std::size_t channel = 0; channel < 3; ++channel)
                intermediate[row * row_size + 3 * col + channel] =
                    apply_span(source + channel, 3, x[col]);
    }
    std::vector<std::uint8_t> output(kFrameElements);
    for (int row = 0; row < kFrameSize; ++row)
        for (std::size_t i = 0; i < row_size; ++i)
            output[row * row_size + i] = apply_span(intermediate.data() + i, row_size, y[row]);
    return output;
}

void store_pixel(float* destination, std::size_t index, float value) {
    constexpr std::array<float, 3> mean{0.485F, 0.456F, 0.406F};
    constexpr std::array<float, 3> stddev{0.229F, 0.224F, 0.225F};
    const auto channel = index % 3;
    destination[channel * (kFrameElements / 3) + index / 3] =
        (value - mean[channel]) / stddev[channel];
}

} // namespace

void prepare_frame(const internal::ImageView& frame, float* destination) {
    if (frame.data == nullptr || frame.height < 1 || frame.width < 1 ||
        frame.height > kMaxImageSize || frame.width > kMaxImageSize || frame.channels != 3)
        throw std::invalid_argument(
            "X-CLIP expects a nonempty RGB frame up to 4096 pixels per side");
    const auto count = static_cast<std::size_t>(frame.height) * frame.width * 3;
    const bool resized = frame.height != kFrameSize || frame.width != kFrameSize;
    if (frame.format == internal::ImageFormat::Float32 &&
        frame.byte_size == count * sizeof(float)) {
        std::vector<std::uint8_t> quantized(resized ? count : 0);
        const auto* source = static_cast<const unsigned char*>(frame.data);
        for (std::size_t i = 0; i < count; ++i) {
            float value;
            std::memcpy(&value, source + i * sizeof(float), sizeof(float));
            if (!std::isfinite(value) || value < 0 || value > 1)
                throw std::invalid_argument("X-CLIP float RGB values must be finite and in [0, 1]");
            if (resized)
                quantized[i] = static_cast<std::uint8_t>(std::lround(value * 255.0F));
            else
                store_pixel(destination, i, value);
        }
        if (!resized)
            return;
        const auto cropped = resize_rgb(quantized.data(), frame.height, frame.width);
        for (std::size_t i = 0; i < cropped.size(); ++i)
            store_pixel(destination, i, static_cast<float>(cropped[i]) / 255.0F);
    } else if (frame.format == internal::ImageFormat::UInt8 && frame.byte_size == count) {
        const auto* source = static_cast<const std::uint8_t*>(frame.data);
        const auto cropped =
            resized ? resize_rgb(source, frame.height, frame.width) : std::vector<std::uint8_t>{};
        if (resized)
            source = cropped.data();
        for (std::size_t i = 0; i < kFrameElements; ++i)
            store_pixel(destination, i, static_cast<float>(source[i]) / 255.0F);
    } else {
        throw std::invalid_argument("X-CLIP RGB data size or format is invalid");
    }
}

} // namespace trtmc::x_clip
