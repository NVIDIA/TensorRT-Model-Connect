/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/depth_pro/runtime/geometry.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>

namespace trtmc::depth_pro {
namespace {

struct Sample {
    std::uint32_t first, second;
    double fraction;
};

Sample sample_at(std::uint32_t src, double scale, std::uint32_t index) {
    const auto position = std::clamp(scale * (index + 0.5) - 0.5, 0.0, double(src - 1));
    const auto first = static_cast<std::uint32_t>(position);
    return {first, std::min(first + 1, src - 1), position - first};
}

std::vector<Sample> sampling(std::uint32_t src, std::uint32_t dst) {
    std::vector<Sample> result(dst);
    const auto scale = static_cast<double>(src) / dst;
    for (std::uint32_t index = 0; index < dst; ++index)
        result[index] = sample_at(src, scale, index);
    return result;
}

double lerp(double left, double right, double t) {
    return (1.0 - t) * left + t * right;
}

template <typename Pixel>
double sample(Pixel pixel, const Sample& y, const Sample& x) {
    const double top = lerp(pixel(y.first, x.first), pixel(y.first, x.second), x.fraction);
    const double bottom = lerp(pixel(y.second, x.first), pixel(y.second, x.second), x.fraction);
    return lerp(top, bottom, y.fraction);
}

std::size_t checked_size(std::uint32_t height, std::uint32_t width) {
    constexpr std::size_t kMaxPixels = 16U * 1024U * 1024U;
    if (height == 0 || width == 0 || width > kMaxPixels / height)
        throw std::invalid_argument("DepthPro requires an image with 1 to 16777216 pixels");
    return static_cast<std::size_t>(height) * width;
}

} // namespace

std::vector<float> prepare_image(internal::ImageView image, int side) {
    const std::size_t pixels = checked_size(image.height, image.width);
    if (side <= 0 || side > kInputSide)
        throw std::invalid_argument("Invalid DepthPro network input size");
    if (!image.data || image.channels != 3)
        throw std::invalid_argument("DepthPro requires contiguous RGB");
    const bool is_byte = image.format == internal::ImageFormat::UInt8;
    if (!is_byte && image.format != internal::ImageFormat::Float32)
        throw std::invalid_argument("DepthPro expects UInt8 or Float32 RGB");
    if (image.byte_size != pixels * 3 * (is_byte ? 1 : sizeof(float)))
        throw std::invalid_argument("DepthPro image byte size does not match its shape");
    const auto* bytes = static_cast<const unsigned char*>(image.data);
    const auto read_float = [bytes](std::size_t index) {
        float value;
        std::memcpy(&value, bytes + index * sizeof(float), sizeof(value));
        return value;
    };
    if (!is_byte) {
        for (std::size_t i = 0; i < pixels * 3; ++i) {
            const float value = read_float(i);
            if (!std::isfinite(value) || value < 0.0F || value > 1.0F)
                throw std::invalid_argument("DepthPro Float32 image values must be in [0,1]");
        }
    }
    const auto ys = sampling(image.height, side);
    const auto xs = sampling(image.width, side);
    const auto area = static_cast<std::size_t>(side) * side;
    std::vector<float> result(area * 3);
    for (std::size_t channel = 0; channel < 3; ++channel) {
        const auto pixel = [&](std::uint32_t y, std::uint32_t x) {
            const auto i = (static_cast<std::size_t>(y) * image.width + x) * 3 + channel;
            if (is_byte)
                return 2.0 * bytes[i] / 255.0 - 1.0;
            return 2.0 * read_float(i) - 1.0;
        };
        for (int y = 0; y < side; ++y)
            for (int x = 0; x < side; ++x)
                result[channel * area + static_cast<std::size_t>(y) * side + x] =
                    static_cast<float>(sample(pixel, ys[y], xs[x]));
    }
    return result;
}

internal::MetricGeometryResult metric_geometry(const float* inverse_depth, int side,
                                               float fov_degrees, std::uint32_t height,
                                               std::uint32_t width) {
    const auto count = checked_size(height, width);
    if (side <= 0 || side > kInputSide || inverse_depth == nullptr)
        throw std::invalid_argument("Invalid DepthPro inverse depth input");
    if (!std::isfinite(fov_degrees) || fov_degrees <= 0.0F || fov_degrees >= 180.0F)
        throw std::runtime_error("DepthPro predicted a field of view outside (0,180) degrees");
    const auto source_count = static_cast<std::size_t>(side) * side;
    if (!std::all_of(inverse_depth, inverse_depth + source_count,
                     [](float v) { return std::isfinite(v) && v >= 0; }))
        throw std::runtime_error("DepthPro predicted invalid inverse depth");

    constexpr auto kPi = 3.14159265358979323846;
    const double calibration = 2.0 * std::tan(fov_degrees * (kPi / 360.0));
    const double fx = 1.0 / calibration;
    // Horizontal FOV determines focal length in pixels. The projection
    // assumes square pixels and a centered principal point.
    const double fy = fx * width / height;
    internal::MetricGeometryResult result;
    result.height = height;
    result.width = width;
    const auto fx32 = static_cast<float>(fx);
    const auto fy32 = static_cast<float>(fy);
    if (!std::isfinite(fx32) || !std::isfinite(fy32) || fx32 <= 0 || fy32 <= 0)
        throw std::runtime_error("DepthPro intrinsics do not fit Float32");
    result.normalized_intrinsics = {fx32, 0, 0.5F, 0, fy32, 0.5F, 0, 0, 1};
    result.depth.resize(count);
    result.points.resize(3 * count);
    result.valid.resize(count, 1);
    const auto vertical_scale = static_cast<double>(side) / height;
    const auto horizontal_scale = static_cast<double>(side) / width;
    const auto pixel = [&](std::uint32_t y, std::uint32_t x) {
        return static_cast<double>(inverse_depth[static_cast<std::size_t>(y) * side + x]);
    };

    for (std::uint32_t y = 0; y < height; ++y) {
        const auto sy = sample_at(side, vertical_scale, y);
        const double camera_y = (static_cast<double>(y) / height - 0.5) / fy;
        for (std::uint32_t x = 0; x < width; ++x) {
            const double camera_x = (static_cast<double>(x) / width - 0.5) / fx;
            const auto i = static_cast<std::size_t>(y) * width + x;
            // Interpolation and positive scale commute. Calibrating in double
            // after interpolation avoids overflowing a finite FP32 map.
            const auto sx = sample_at(side, horizontal_scale, x);
            const double value = sample(pixel, sy, sx) * calibration;
            const double z = 1.0 / std::clamp(value, 1e-4, 1e4);
            result.depth[i] = static_cast<float>(z);
            result.points[3 * i] = static_cast<float>(camera_x * z);
            result.points[3 * i + 1] = static_cast<float>(camera_y * z);
            result.points[3 * i + 2] = result.depth[i];
        }
    }
    return result;
}

} // namespace trtmc::depth_pro
