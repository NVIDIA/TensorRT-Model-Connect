/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/pp_ocrv6_small_det/runtime/detector.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <utility>

namespace trtmc::pp_ocrv6_small_det {
namespace {

constexpr int kMinSide = 736;
constexpr int kMaxSide = 4000;
constexpr int kAlignment = 32;
constexpr float kPixelThreshold = 0.2F;
constexpr float kBoxThreshold = 0.4F;
constexpr float kUnclipRatio = 1.4F;
constexpr int kMaxCandidates = 3000;

int round_even(double value) {
    const double lower = std::floor(value);
    const double fraction = value - lower;
    if (fraction == 0.5)
        return static_cast<int>(lower) + (static_cast<int>(lower) % 2 != 0);
    return static_cast<int>(std::round(value));
}

std::array<int, 2> resize_shape(int height, int width) {
    const auto shorter = std::min(height, width);
    const double ratio = shorter < kMinSide ? static_cast<double>(kMinSide) / shorter : 1.0;
    double resized_height = std::trunc(height * ratio);
    double resized_width = std::trunc(width * ratio);
    const double longer = std::max(resized_height, resized_width);
    if (longer > kMaxSide) {
        const double limit = kMaxSide / longer;
        resized_height = std::trunc(resized_height * limit);
        resized_width = std::trunc(resized_width * limit);
    }
    const auto align = [](double size) {
        return std::max(kAlignment, round_even(size / kAlignment) * kAlignment);
    };
    return {align(resized_height), align(resized_width)};
}

struct Filter {
    int first;
    std::vector<float> weights;
};

std::vector<Filter> filter_axis(int input, int output) {
    const float scale = static_cast<float>(input) / static_cast<float>(output);
    const float support = std::max(1.0F, scale);
    const float inverse_support = 1.0F / support;
    std::vector<Filter> filters;
    filters.reserve(output);
    for (int i = 0; i < output; ++i) {
        // Torch's antialiased float resize rounds the center to FP32 before
        // evaluating the triangle. Double coordinates change weights on long sides.
        const float center = (i + 0.5F) * scale;
        const int first = static_cast<int>(std::max(0.0, (center - support) + 0.5));
        const int end = static_cast<int>(std::min(double(input), (center + support) + 0.5));
        Filter filter{first, {}};
        float total = 0.0F;
        for (int j = first; j < end; ++j) {
            const float distance =
                static_cast<float>(((static_cast<float>(j) - center) + 0.5) * inverse_support);
            const float weight = std::max(0.0F, 1.0F - std::abs(distance));
            filter.weights.push_back(weight);
            total += weight;
        }
        for (float& weight : filter.weights)
            weight /= total;
        filters.push_back(std::move(filter));
    }
    return filters;
}

std::array<cv::Point2f, 4> ordered_vertices(const cv::RotatedRect& rect) {
    std::array<cv::Point2f, 4> points;
    rect.points(points.data());
    std::stable_sort(points.begin(), points.end(),
                     [](const auto& left, const auto& right) { return left.x < right.x; });
    if (points[0].y > points[1].y)
        std::swap(points[0], points[1]);
    if (points[2].y > points[3].y)
        std::swap(points[2], points[3]);
    return {points[0], points[1], points[3], points[2]};
}

float box_score(const cv::Mat& map, const cv::RotatedRect& rect) {
    const auto points = ordered_vertices(rect);
    const cv::Rect bounds = rect.boundingRect() & cv::Rect(0, 0, map.cols, map.rows);
    if (bounds.empty())
        return 0;
    std::vector<cv::Point> polygon;
    for (const auto& point : points)
        polygon.emplace_back(static_cast<int>(point.x - bounds.x),
                             static_cast<int>(point.y - bounds.y));
    cv::Mat mask(bounds.size(), CV_8UC1, cv::Scalar(0));
    cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{polygon}, cv::Scalar(1));
    return static_cast<float>(cv::mean(map(bounds), mask)[0]);
}

} // namespace

PreparedImage prepare_image(const float* rgb, int height, int width) {
    if (!rgb || height <= 0 || width <= 0)
        throw std::invalid_argument("invalid PP-OCRv6 image dimensions");
    constexpr auto max_elements =
        static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(float);
    if (static_cast<std::size_t>(height) > max_elements / width / 3)
        throw std::invalid_argument("PP-OCRv6 RGB storage exceeds addressable size");
    const auto size = static_cast<std::size_t>(height) * width * 3;
    if (std::any_of(rgb, rgb + size, [](float value) {
            return !std::isfinite(value) || value < 0.0F || value > 1.0F;
        }))
        throw std::invalid_argument("PP-OCRv6 expects finite RGB pixels in [0, 1]");
    const auto [out_h, out_w] = resize_shape(height, width);
    const auto horizontal = filter_axis(width, out_w);
    const auto vertical = filter_axis(height, out_h);
    const auto plane = static_cast<std::size_t>(out_h) * out_w;
    PreparedImage result{out_h, out_w, std::vector<float>(3 * plane)};
    const auto source_row = static_cast<std::size_t>(width) * 3;
    constexpr std::array<float, 3> mean{0.485F, 0.456F, 0.406F};
    constexpr std::array<float, 3> deviation{0.229F, 0.224F, 0.225F};
    std::vector<float> filtered(static_cast<std::size_t>(out_w) * 3);
    for (int y = 0; y < out_h; ++y) {
        std::fill(filtered.begin(), filtered.end(), 0.0F);
        const auto& y_filter = vertical[y];
        for (std::size_t row = 0; row < y_filter.weights.size(); ++row) {
            const float* line = rgb + (y_filter.first + row) * source_row;
            for (int x = 0; x < out_w; ++x) {
                const auto& x_filter = horizontal[x];
                std::array<float, 3> sum{};
                for (std::size_t i = 0; i < x_filter.weights.size(); ++i) {
                    const float* pixel = line + 3 * (static_cast<std::size_t>(x_filter.first) + i);
                    for (int c = 0; c < 3; ++c)
                        sum[c] += pixel[c] * x_filter.weights[i];
                }
                for (int c = 0; c < 3; ++c)
                    filtered[3 * x + c] += sum[c] * y_filter.weights[row];
            }
        }
        for (int x = 0; x < out_w; ++x)
            for (int c = 0; c < 3; ++c) {
                // The reference normalizes PIL RGB in the configured order, then flips channels.
                const auto offset = static_cast<std::size_t>(y) * out_w + x;
                result.pixels[c * plane + offset] =
                    (filtered[3 * x + (2 - c)] - mean[c]) / deviation[c];
            }
    }
    return result;
}

internal::DetectedBoxesResult decode_map(const float* probability, int map_height, int map_width,
                                         int image_height, int image_width) {
    if (!probability || map_height <= 0 || map_width <= 0 || map_height > kMaxSide ||
        map_width > kMaxSide || image_height <= 0 || image_width <= 0)
        throw std::invalid_argument("invalid PP-OCRv6 probability map dimensions");
    const cv::Mat map(map_height, map_width, CV_32FC1, const_cast<float*>(probability));
    if (!cv::checkRange(map, true, nullptr, 0.0, 1.000001))
        throw std::runtime_error("PP-OCRv6 probability map contains invalid values");
    cv::Mat mask;
    cv::compare(map, kPixelThreshold, mask, cv::CMP_GT);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);

    internal::DetectedBoxesResult result;
    result.image_height = image_height;
    result.image_width = image_width;
    const double x_scale = static_cast<double>(image_width) / map_width;
    const double y_scale = static_cast<double>(image_height) / map_height;
    const auto limit = std::min(contours.size(), static_cast<std::size_t>(kMaxCandidates));
    for (std::size_t i = 0; i < limit; ++i) {
        auto rect = cv::minAreaRect(contours[i]);
        if (std::min(rect.size.width, rect.size.height) < 3.0F)
            continue;
        const float score = box_score(map, rect);
        if (score < kBoxThreshold)
            continue;
        // Offsetting a rectangle's four edges preserves its center and orientation.
        const float offset =
            rect.size.area() * kUnclipRatio / (2.0F * (rect.size.width + rect.size.height));
        rect.size.width += 2.0F * offset;
        rect.size.height += 2.0F * offset;
        if (std::min(rect.size.width, rect.size.height) < 5.0F)
            continue;
        float left = static_cast<float>(image_width);
        float right = 0.0F;
        float top = static_cast<float>(image_height);
        float bottom = 0.0F;
        for (const auto& point : ordered_vertices(rect)) {
            const auto x = static_cast<float>(
                round_even(std::clamp(point.x * x_scale, 0.0, double(image_width))));
            const auto y = static_cast<float>(
                round_even(std::clamp(point.y * y_scale, 0.0, double(image_height))));
            left = std::min(left, x);
            right = std::max(right, x);
            top = std::min(top, y);
            bottom = std::max(bottom, y);
        }
        if (right > left && bottom > top)
            result.boxes.push_back(DetectionBox{left, top, right, bottom, score, 0});
    }
    std::stable_sort(result.boxes.begin(), result.boxes.end(),
                     [](const auto& left, const auto& right) { return left.score > right.score; });
    return result;
}

} // namespace trtmc::pp_ocrv6_small_det
