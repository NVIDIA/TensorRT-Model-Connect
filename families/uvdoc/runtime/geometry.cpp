/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/uvdoc/runtime/geometry.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace trtmc::uvdoc {
std::vector<float> rgb_pixels(const internal::ImageView& image) {
    const bool bytes = image.format == internal::ImageFormat::UInt8;
    const auto count = static_cast<uint64_t>(image.height) * image.width * 3;
    if (!image.data || image.height == 0 || image.width == 0 ||
        image.height > std::numeric_limits<int32_t>::max() ||
        image.width > std::numeric_limits<int32_t>::max() || image.channels != 3 ||
        (!bytes && image.format != internal::ImageFormat::Float32) ||
        count != image.byte_size / (bytes ? 1 : sizeof(float)) ||
        image.byte_size % (bytes ? 1 : sizeof(float)) != 0)
        throw std::invalid_argument("uvdoc requires a nonempty contiguous RGB image");
    std::vector<float> rgb(static_cast<size_t>(count));
    for (size_t index = 0; index < rgb.size(); ++index) {
        rgb[index] = bytes ? static_cast<const uint8_t*>(image.data)[index] / 255.0F
                           : static_cast<const float*>(image.data)[index];
        if (!std::isfinite(rgb[index]) || rgb[index] < 0 || rgb[index] > 1)
            throw std::invalid_argument("uvdoc pixels must be finite in [0,1]");
    }
    return rgb;
}
namespace {
float interpolate(const std::vector<float>& values, int32_t height, int32_t width, float y, float x,
                  size_t channel, bool planar, bool zero_padding) {
    if (zero_padding && (y <= -1 || x <= -1 || y >= height || x >= width))
        return 0;
    const auto y0 = static_cast<int32_t>(std::floor(y)), x0 = static_cast<int32_t>(std::floor(x));
    const float dy = y - y0, dx = x - x0;
    auto pixel = [&](int32_t py, int32_t px) {
        if (zero_padding && (py < 0 || px < 0 || py >= height || px >= width))
            return 0.0F;
        py = std::clamp(py, 0, height - 1);
        px = std::clamp(px, 0, width - 1);
        const auto index = static_cast<size_t>(py) * width + px;
        return values[planar ? channel * height * width + index : index * 3 + channel];
    };
    return (1 - dy) * ((1 - dx) * pixel(y0, x0) + dx * pixel(y0, x0 + 1)) +
           dy * ((1 - dx) * pixel(y0 + 1, x0) + dx * pixel(y0 + 1, x0 + 1));
}
} // namespace
std::vector<float> predictor_input(const std::vector<float>& rgb, int32_t height, int32_t width) {
    if (height <= 0 || width <= 0 || rgb.size() != static_cast<size_t>(height) * width * 3)
        throw std::invalid_argument("uvdoc RGB storage does not match its dimensions");
    std::vector<float> result(3 * 712 * 488);
    for (int32_t y = 0; y < 712; ++y)
        for (int32_t x = 0; x < 488; ++x) {
            const float sy = y * static_cast<float>(height - 1) / 711;
            const float sx = x * static_cast<float>(width - 1) / 487;
            for (size_t channel = 0; channel < 3; ++channel)
                result[(channel * 712 + y) * 488 + x] =
                    interpolate(rgb, height, width, sy, sx, 2 - channel, false, false);
        }
    return result;
}
std::vector<float> rectify(const std::vector<float>& rgb, int32_t height, int32_t width,
                           const std::vector<float>& mesh, int32_t grid_height,
                           int32_t grid_width) {
    if (height <= 0 || width <= 0 || grid_height < 2 || grid_width < 2 ||
        rgb.size() != static_cast<size_t>(height) * width * 3 ||
        mesh.size() != static_cast<size_t>(grid_height) * grid_width * 2)
        throw std::invalid_argument("uvdoc rectification shapes are invalid");
    for (const auto value : mesh)
        if (!std::isfinite(value))
            throw std::runtime_error("uvdoc mesh is nonfinite");
    std::vector<float> result(rgb.size());
    for (int32_t y = 0; y < height; ++y)
        for (int32_t x = 0; x < width; ++x) {
            const float gy =
                height == 1 ? 0 : y * static_cast<float>(grid_height - 1) / (height - 1);
            const float gx = width == 1 ? 0 : x * static_cast<float>(grid_width - 1) / (width - 1);
            const float sx =
                (interpolate(mesh, grid_height, grid_width, gy, gx, 0, true, false) + 1) * 0.5F *
                (width - 1);
            const float sy =
                (interpolate(mesh, grid_height, grid_width, gy, gx, 1, true, false) + 1) * 0.5F *
                (height - 1);
            for (size_t channel = 0; channel < 3; ++channel)
                result[(static_cast<size_t>(y) * width + x) * 3 + channel] =
                    interpolate(rgb, height, width, sy, sx, channel, false, true);
        }
    return result;
}
} // namespace trtmc::uvdoc
