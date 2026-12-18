/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/clef/runtime/decision_inputs.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::clef {
namespace {
std::size_t rgb_size(std::uint32_t h, std::uint32_t w, std::uint32_t channels) {
    if (!h || !w || channels != 3 || h > INT32_MAX || w > INT32_MAX ||
        std::max(h, w) > 200ULL * std::min(h, w) || std::uint64_t{h} * w * 3 > INT32_MAX)
        throw std::invalid_argument(
            "Clef requires RGB frames within the native size and aspect-ratio limits");
    return static_cast<size_t>(h) * w * 3;
}
} // namespace
MediaFrames::MediaFrames(const ImageResult& native, bool video)
    : height_(native.height), width_(native.width), count_(video ? native.num_frames : 1),
      stride_(rgb_size(native.height, native.width, native.channels)),
      native_pixels_(native.pixels.data()) {
    if (count_ <= 0 || !native_pixels_ ||
        native.pixels.size() / stride_ != static_cast<size_t>(count_) ||
        native.pixels.size() % stride_)
        throw std::invalid_argument("invalid native Clef RGB media storage");
    if (std::any_of(native.pixels.begin(), native.pixels.end(), [](float x) {
            return !std::isfinite(x) || x < 0 || x > 255 || x != std::floor(x);
        }))
        throw std::invalid_argument("Clef native pixels must be integer RGB values in [0,255]");
}
MediaFrames::MediaFrames(trtmc::Span<const internal::ImageView> frames) : frames_(frames) {
    if (frames.empty() || !frames.data() || frames.size() > INT32_MAX ||
        reinterpret_cast<std::uintptr_t>(frames.data()) % alignof(internal::ImageView))
        throw std::invalid_argument("Clef requires a nonempty ordered frame sequence");
    const auto& first = frames[0];
    stride_ = rgb_size(first.height, first.width, first.channels);
    height_ = static_cast<int>(first.height);
    width_ = static_cast<int>(first.width);
    count_ = static_cast<int>(frames.size());
    for (const auto& f : frames) {
        if (f.height != first.height || f.width != first.width || f.channels != 3 || !f.data)
            throw std::invalid_argument("Clef requires equally sized RGB frames");
        if (f.format == internal::ImageFormat::UInt8 && f.byte_size == stride_)
            continue;
        if (f.format == internal::ImageFormat::Float32 && f.byte_size == stride_ * sizeof(float) &&
            reinterpret_cast<std::uintptr_t>(f.data) % alignof(float) == 0)
            continue;
        throw std::invalid_argument("Clef requires contiguous UInt8 or Float32 RGB storage");
    }
}
const std::uint8_t* MediaFrames::rgb_bytes(int index, std::vector<std::uint8_t>& scratch) const {
    if (index < 0 || index >= count_)
        throw std::out_of_range("Clef video frame index");
    const float* data;
    if (native_pixels_) {
        data = native_pixels_ + static_cast<size_t>(index) * stride_;
    } else {
        const auto& f = frames_[index];
        if (f.format == internal::ImageFormat::UInt8)
            return static_cast<const uint8_t*>(f.data);
        data = static_cast<const float*>(f.data);
    }
    scratch.resize(stride_);
    if (native_pixels_) {
        std::transform(data, data + stride_, scratch.begin(),
                       [](float x) { return static_cast<uint8_t>(x); });
    } else {
        std::transform(data, data + stride_, scratch.begin(), [](float x) {
            if (!std::isfinite(x) || x < 0.F || x > 1.F)
                throw std::invalid_argument(
                    "Clef normalized RGB values must be finite and in [0,1]");
            return static_cast<uint8_t>(std::round(x * 255.F));
        });
    }
    return scratch.data();
}
} // namespace trtmc::clef
