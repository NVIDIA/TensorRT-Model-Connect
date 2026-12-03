/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "face_guard.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <string>

namespace trtmc::cosmos2_5 {
namespace {

float area(const FaceBox& box) {
    return (box[2] - box[0] + 1.0F) * (box[3] - box[1] + 1.0F);
}

float iou(const FaceBox& a, const FaceBox& b) {
    const auto width = std::max(0.0F, std::min(a[2], b[2]) - std::max(a[0], b[0]) + 1.0F);
    const auto height = std::max(0.0F, std::min(a[3], b[3]) - std::max(a[1], b[1]) + 1.0F);
    const auto intersect = width * height;
    return intersect / (area(a) + area(b) - intersect);
}

std::span<const float> output(const TensorMap& outputs, const char* name,
                              const std::vector<std::int64_t>& shape) {
    const auto selected = outputs.find(name);
    if (selected == outputs.end() || selected->second.data == nullptr ||
        selected->second.dtype != DType::kFloat32 || selected->second.shape != shape) {
        throw std::runtime_error(std::string("Unexpected RetinaFace output: ") + name);
    }
    return {static_cast<const float*>(selected->second.data), selected->second.numel()};
}

bool dimension_valid(int value) {
    return value >= 16 && value <= 1920;
}

} // namespace

std::vector<FaceBox> face_priors(int height, int width) {
    if (!dimension_valid(height) || !dimension_valid(width)) {
        throw std::invalid_argument("Invalid Cosmos RetinaFace frame geometry");
    }
    constexpr std::array strides{8, 16, 32};
    constexpr std::array sizes{std::array{16, 32}, std::array{64, 128}, std::array{256, 512}};
    std::vector<FaceBox> priors;
    for (std::size_t level = 0; level < strides.size(); ++level) {
        const auto stride = strides[level];
        for (int y = 0; y < (height + stride - 1) / stride; ++y) {
            for (int x = 0; x < (width + stride - 1) / stride; ++x) {
                for (const auto size : sizes[level]) {
                    priors.push_back({(x + 0.5F) * stride / width, (y + 0.5F) * stride / height,
                                      static_cast<float>(size) / width,
                                      static_cast<float>(size) / height});
                }
            }
        }
    }
    return priors;
}

std::vector<FaceBox> face_detections(std::span<const FaceBox> priors,
                                     std::span<const float> locations,
                                     std::span<const float> confidence, int height, int width) {
    if (!dimension_valid(height) || !dimension_valid(width) ||
        locations.size() != priors.size() * 4 || confidence.size() != priors.size() * 2) {
        throw std::invalid_argument("RetinaFace outputs do not match the prior geometry");
    }
    struct Candidate {
        FaceBox box;
        float score;
    };
    std::vector<Candidate> candidates;
    for (std::size_t i = 0; i < priors.size(); ++i) {
        const auto score = confidence[i * 2 + 1];
        const auto loc = locations.subspan(i * 4, 4);
        if (!std::isfinite(score) ||
            std::ranges::any_of(loc, [](float value) { return !std::isfinite(value); })) {
            throw std::runtime_error("RetinaFace produced a non-finite detection");
        }
        if (score <= 0.7F) {
            continue;
        }
        const auto& p = priors[i];
        const auto x =
            (static_cast<double>(p[0]) + static_cast<double>(loc[0]) * 0.1 * p[2]) * width;
        const auto y =
            (static_cast<double>(p[1]) + static_cast<double>(loc[1]) * 0.1 * p[3]) * height;
        const auto w =
            static_cast<double>(p[2]) * std::exp(static_cast<double>(loc[2]) * 0.2) * width;
        const auto h =
            static_cast<double>(p[3]) * std::exp(static_cast<double>(loc[3]) * 0.2) * height;
        const FaceBox box{static_cast<float>(x - 0.5 * w), static_cast<float>(y - 0.5 * h),
                          static_cast<float>(x + 0.5 * w), static_cast<float>(y + 0.5 * h)};
        if (std::ranges::any_of(box, [](float value) {
                return !std::isfinite(value) || std::abs(value) >= 1e9F;
            })) {
            throw std::runtime_error("RetinaFace box exceeds supported coordinates");
        }
        candidates.push_back({box, score});
    }
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const auto& a, const auto& b) { return a.score > b.score; });
    if (candidates.size() > 5000) {
        candidates.resize(5000);
    }
    std::vector<FaceBox> result;
    for (const auto& candidate : candidates) {
        if (std::ranges::none_of(
                result, [&](const auto& prior) { return iou(candidate.box, prior) > 0.4F; })) {
            result.push_back(candidate.box);
            if (result.size() == 750) {
                break;
            }
        }
    }
    return result;
}

void check_guard_video(ITrtModule& module, ImageResult& video) {
    const auto priors = face_priors(video.height, video.width);
    const auto area = static_cast<std::size_t>(video.height) * video.width;
    if (video.channels != 3 || video.num_frames < 1 ||
        video.pixels.size() != static_cast<std::size_t>(video.num_frames) * area * 3) {
        throw std::invalid_argument("Invalid RGB video supplied to the Cosmos checker");
    }
    constexpr std::array mean{104.0F, 117.0F, 123.0F};
    std::vector<float> planar(area * 3);
    cv::Mat frame(video.height, video.width, CV_8UC3);
    const auto count = static_cast<std::int64_t>(priors.size());
    for (int time = 0; time < video.num_frames; ++time) {
        auto* bytes = frame.ptr<std::uint8_t>();
        const auto start = static_cast<std::size_t>(time) * area * 3;
        for (std::size_t pixel = 0; pixel < area; ++pixel) {
            for (std::size_t channel = 0; channel < 3; ++channel) {
                const auto index = pixel * 3 + channel;
                const auto value = video.pixels[start + index];
                if (!std::isfinite(value) || value < 0.0F || value > 1.0F) {
                    throw std::invalid_argument(
                        "Non-unit RGB value supplied to the Cosmos checker");
                }
                bytes[index] = static_cast<std::uint8_t>(std::round(255.0F * value));
                const auto bgr = 2 - channel;
                planar[bgr * area + pixel] = bytes[index] - mean[bgr];
            }
        }
        const auto detected = module.forward({
            {"image", {planar.data(), {1, 3, video.height, video.width}, DType::kFloat32}},
        });
        const auto locations = output(detected, "locations", {1, count, 4});
        const auto score = output(detected, "confidence", {1, count, 2});
        for (const auto& box :
             face_detections(priors, locations, score, video.height, video.width)) {
            const auto [left, top, right, bottom] =
                std::array{static_cast<int>(box[0]), static_cast<int>(box[1]),
                           static_cast<int>(box[2]), static_cast<int>(box[3])};
            if (right - left < 20 || bottom - top < 20) {
                continue;
            }
            const auto x1 = std::clamp(left, 0, video.width);
            const auto y1 = std::clamp(top, 0, video.height);
            const auto x2 = std::clamp(right, 0, video.width);
            const auto y2 = std::clamp(bottom, 0, video.height);
            if (x1 >= x2 || y1 >= y2) {
                continue;
            }
            auto roi = frame(cv::Rect(x1, y1, x2 - x1, y2 - y1));
            cv::Mat reduced;
            cv::resize(roi, reduced, cv::Size(5, 5), 0, 0, cv::INTER_LINEAR);
            cv::resize(reduced, roi, roi.size(), 0, 0, cv::INTER_NEAREST);
        }
        for (std::size_t index = 0; index < area * 3; ++index) {
            video.pixels[start + index] = bytes[index] / 255.0F;
        }
    }
}

} // namespace trtmc::cosmos2_5
