/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/videoprism/runtime/frontend.h"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace trtmc::videoprism {

void prepare_frame(const internal::ImageView& frame, float* destination) {
    if (!frame.data || frame.height != kSide || frame.width != kSide || frame.channels != 3)
        throw std::invalid_argument("VideoPrism requires 288 by 288 RGB frames");

    const bool bytes = frame.format == internal::ImageFormat::UInt8;
    const bool floats = frame.format == internal::ImageFormat::Float32;
    if ((!bytes && !floats) || frame.byte_size != kFrameElements * (bytes ? 1 : sizeof(float)))
        throw std::invalid_argument("VideoPrism frame encoding or size is invalid");

    const auto* data = static_cast<const std::uint8_t*>(frame.data);
    constexpr std::size_t plane = kSide * kSide;
    for (std::size_t i = 0; i < kFrameElements; ++i) {
        float sample;
        if (bytes) {
            sample = static_cast<float>(data[i]) / 255.0F;
        } else {
            std::memcpy(&sample, data + i * sizeof(float), sizeof(float));
            if (!std::isfinite(sample) || sample < 0 || sample > 1)
                throw std::invalid_argument(
                    "VideoPrism float RGB values must be finite and in [0, 1]");
        }
        destination[i % 3 * plane + i / 3] = sample;
    }
}

} // namespace trtmc::videoprism
