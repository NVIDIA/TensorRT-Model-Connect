/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llava_next_video/runtime/preprocess.h"

#include <cmath>
#include <limits>
#include <stdexcept>
namespace trtmc::llava_next_video {
std::vector<float> preprocess(Span<const VideoFrameView> frames, const std::vector<float>& mean,
                              const std::vector<float>& deviation) {
    if (frames.size() != 2 || mean.size() != 3 || deviation.size() != 3)
        throw std::invalid_argument("llava_next_video requires two ordered frames");
    constexpr int plane = 336 * 336;
    std::vector<float> result(2 * 3 * plane);
    for (int f = 0; f < 2; ++f) {
        const auto& frame = frames[f];
        if (!frame.pixels || frame.height != 336 || frame.width != 336 ||
            frame.element_count != 3 * plane ||
            (frame.format != VideoFrameFormat::kRgb8 &&
             frame.format != VideoFrameFormat::kRgbFloat32))
            throw std::invalid_argument(
                "llava_next_video requires 336x336 RGB byte or float frames");
        for (int i = 0; i < plane; ++i)
            for (int c = 0; c < 3; ++c) {
                float raw;
                if (frame.format == VideoFrameFormat::kRgb8)
                    raw = static_cast<const std::uint8_t*>(frame.pixels)[3 * i + c];
                else {
                    const float value = static_cast<const float*>(frame.pixels)[3 * i + c];
                    if (!std::isfinite(value) || value < 0 || value > 1)
                        throw std::invalid_argument(
                            "llava_next_video requires finite RGB floats in [0,1]");
                    raw = value * 255.F;
                }
                if (!std::isfinite(deviation[c]) || deviation[c] <= 0 || !std::isfinite(mean[c]))
                    throw std::invalid_argument("llava_next_video invalid normalization");
                const double normalized =
                    (static_cast<double>(raw) / 255.0 - mean[c]) / deviation[c];
                if (std::abs(normalized) > std::numeric_limits<float>::max())
                    throw std::invalid_argument(
                        "llava_next_video normalization exceeds FP32 range");
                result[(f * 3 + c) * plane + i] = static_cast<float>(normalized);
            }
    }
    return result;
}
} // namespace trtmc::llava_next_video
