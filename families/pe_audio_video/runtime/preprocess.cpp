/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/pe_audio_video/runtime/preprocess.h"

#include <cmath>
#include <stdexcept>
namespace trtmc::pe_audio_video {
std::vector<float> preprocess(Span<const VideoFrameView> frames) {
    if (frames.size() != 2 || !frames.data())
        throw std::invalid_argument("pe_audio_video requires two ordered RGB frames");
    constexpr int plane = 336 * 336;
    std::vector<float> pixels(2 * 3 * plane);
    for (int f = 0; f < 2; ++f) {
        const auto& frame = frames[f];
        if (!frame.pixels || frame.height != 336 || frame.width != 336 ||
            frame.element_count != 3 * plane ||
            (frame.format != VideoFrameFormat::kRgb8 &&
             frame.format != VideoFrameFormat::kRgbFloat32))
            throw std::invalid_argument("pe_audio_video requires 336x336 byte or float RGB frames");
        for (int i = 0; i < plane; ++i)
            for (int c = 0; c < 3; ++c) {
                float value;
                if (frame.format == VideoFrameFormat::kRgb8)
                    value = static_cast<const std::uint8_t*>(frame.pixels)[i * 3 + c] / 255.F;
                else
                    value = static_cast<const float*>(frame.pixels)[i * 3 + c];
                if (!std::isfinite(value) || value < 0 || value > 1)
                    throw std::invalid_argument(
                        "pe_audio_video requires finite RGB values in [0,1]");
                pixels[(f * 3 + c) * plane + i] = (value - 0.5F) / 0.5F;
            }
    }
    return pixels;
}
} // namespace trtmc::pe_audio_video
