/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/conditional_detr/runtime/image_preprocess_seam.h"

#define STB_IMAGE_RESIZE_STATIC
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image_resize2.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace trtmc::conditional_detr {

void validate_preprocess_config(const PreprocessConfig& config) {
    if (config.input_image_h <= 0 || config.input_image_w <= 0) {
        throw std::invalid_argument("Conditional DETR input dimensions must be positive");
    }
    if (config.shortest_edge <= 0 || config.longest_edge < config.shortest_edge ||
        config.longest_edge > 1333 || config.input_image_h > config.longest_edge ||
        config.input_image_w > config.longest_edge)
        throw std::invalid_argument("Invalid Conditional DETR resize or profile limits");
    // The rounded capped resize can preserve a one-pixel short side.
    if (std::min(config.input_image_h, config.input_image_w) < config.shortest_edge &&
        3 * std::max(config.input_image_h, config.input_image_w) <= 2 * config.longest_edge)
        throw std::invalid_argument("Conditional DETR image profile cannot fit a resized image");
    if (config.image_mean.size() != 3 || config.image_std.size() != 3) {
        throw std::invalid_argument("Conditional DETR image mean/std must contain three channels");
    }
    for (std::size_t channel = 0; channel < 3; ++channel) {
        const float mean = config.image_mean[channel];
        const float stddev = config.image_std[channel];
        if (!std::isfinite(mean) || !std::isfinite(stddev) || stddev <= 0.F ||
            !std::isfinite((0.F - mean) / stddev) || !std::isfinite((1.F - mean) / stddev))
            throw std::invalid_argument("Conditional DETR normalization is invalid in float32");
    }
}

namespace {

int32_t hf_round(double value) {
    // Python's round() chooses the even integer at a half tie.
    const auto lower = static_cast<int32_t>(std::floor(value));
    const double fraction = value - lower;
    return lower + (fraction > 0.5 || (fraction == 0.5 && lower % 2 != 0));
}

struct ResizePlan {
    double raw_size{0.0};
    bool has_raw_size{false};
    int32_t short_edge{0};
};

ResizePlan compute_resize_plan(double height, double width, const PreprocessConfig& config) {
    const double size = static_cast<double>(config.shortest_edge);
    const double max_size = static_cast<double>(config.longest_edge);
    const double min_original = std::min(height, width);
    const double max_original = std::max(height, width);
    ResizePlan plan;
    plan.short_edge = config.shortest_edge;
    if (max_original / min_original * size > max_size) {
        plan.raw_size = max_size * min_original / max_original;
        plan.has_raw_size = true;
        plan.short_edge = hf_round(plan.raw_size);
    }
    return plan;
}

int32_t resize_other_axis(const ResizePlan& plan, double size, double primary, double secondary) {
    if (plan.has_raw_size) {
        return static_cast<int32_t>(plan.raw_size * secondary / primary);
    }
    return static_cast<int32_t>(size * secondary / primary);
}

} // namespace

ResizeShape compute_resize_shape(int32_t image_height, int32_t image_width,
                                 const PreprocessConfig& config) {
    if (image_height <= 0 || image_width <= 0) {
        throw std::invalid_argument("Conditional DETR source dimensions must be positive");
    }
    validate_preprocess_config(config);

    const double size = static_cast<double>(config.shortest_edge);
    const double height = static_cast<double>(image_height);
    const double width = static_cast<double>(image_width);
    const ResizePlan plan = compute_resize_plan(height, width, config);

    if (std::min(height, width) == plan.short_edge) {
        return {image_height, image_width};
    }
    if (width < height) {
        return {resize_other_axis(plan, size, width, height), plan.short_edge};
    }
    return {plan.short_edge, resize_other_axis(plan, size, height, width)};
}

std::vector<float> preprocess_image(const float* image_pixels, int32_t image_height,
                                    int32_t image_width, const PreprocessConfig& config) {
    if (image_pixels == nullptr || image_height <= 0 || image_width <= 0) {
        throw std::invalid_argument("Conditional DETR source image must be non-empty");
    }
    validate_preprocess_config(config);

    constexpr auto kMaxRowPixels = std::numeric_limits<int>::max() / (3 * sizeof(float));
    if (static_cast<std::size_t>(image_width) > kMaxRowPixels ||
        static_cast<std::size_t>(config.input_image_w) > kMaxRowPixels)
        throw std::invalid_argument("Conditional DETR image row exceeds the resize library limit");

    const auto resize_shape = compute_resize_shape(image_height, image_width, config);
    const int32_t resized_h = resize_shape.height;
    const int32_t resized_w = resize_shape.width;
    if (resized_h <= 0 || resized_w <= 0)
        throw std::invalid_argument("Conditional DETR resize produced an empty image");
    if (resized_h > config.input_image_h || resized_w > config.input_image_w) {
        throw std::invalid_argument(
            "Conditional DETR resized image " + std::to_string(resized_h) + "x" +
            std::to_string(resized_w) + " exceeds the engine input limit " +
            std::to_string(config.input_image_h) + "x" + std::to_string(config.input_image_w));
    }
    const auto width = static_cast<std::size_t>(image_width);
    const auto height = static_cast<std::size_t>(image_height);
    if (height > std::numeric_limits<std::size_t>::max() / width / 3 / sizeof(float))
        throw std::invalid_argument("Conditional DETR image size overflows host storage");
    const auto count = height * width * 3;
    if (std::any_of(image_pixels, image_pixels + count, [](float value) {
            return !std::isfinite(value) || value < 0.F || value > 1.F;
        }))
        throw std::invalid_argument("Conditional DETR RGB pixels must be finite and within [0, 1]");

    const int32_t out_h = resized_h;
    const int32_t out_w = resized_w;

    std::vector<float> resized(static_cast<std::size_t>(resized_h) * resized_w * 3U);
    if (stbir_resize(image_pixels, image_width, image_height,
                     image_width * 3 * static_cast<int32_t>(sizeof(float)), resized.data(),
                     resized_w, resized_h, resized_w * 3 * static_cast<int32_t>(sizeof(float)),
                     STBIR_RGB, STBIR_TYPE_FLOAT, STBIR_EDGE_CLAMP,
                     STBIR_FILTER_TRIANGLE) == nullptr) {
        throw std::runtime_error("Failed to resize Conditional DETR input image");
    }

    const auto output_plane = static_cast<std::size_t>(out_h) * out_w;
    std::vector<float> pixel_values(3U * output_plane);

    for (int32_t y = 0; y < resized_h; ++y) {
        for (int32_t x = 0; x < resized_w; ++x) {
            const auto src_idx = (static_cast<std::size_t>(y) * resized_w + x) * 3;
            const float r = (resized[src_idx] - config.image_mean[0]) / config.image_std[0];
            const float g = (resized[src_idx + 1] - config.image_mean[1]) / config.image_std[1];
            const float b = (resized[src_idx + 2] - config.image_mean[2]) / config.image_std[2];
            pixel_values[static_cast<std::size_t>(y) * out_w + x] = r;
            pixel_values[output_plane + static_cast<std::size_t>(y) * out_w + x] = g;
            pixel_values[2U * output_plane + static_cast<std::size_t>(y) * out_w + x] = b;
        }
    }
    return pixel_values;
}

} // namespace trtmc::conditional_detr
