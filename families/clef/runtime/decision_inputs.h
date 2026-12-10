/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/internal/decision.h"

namespace trtmc::clef {
// A clip borrows decoded input through the synchronous family call. Only sampled
// floating-point frames need byte conversion; an SDK UInt8 frame is already RGB.
class MediaFrames {
  public:
    MediaFrames(const ImageResult& native, bool video);
    explicit MediaFrames(trtmc::Span<const internal::ImageView> frames);
    int height() const noexcept { return height_; }
    int width() const noexcept { return width_; }
    int size() const noexcept { return count_; }
    const std::uint8_t* rgb_bytes(int index, std::vector<std::uint8_t>& scratch) const;

  private:
    int height_{}, width_{}, count_{};
    std::size_t stride_{};
    const float* native_pixels_{};
    trtmc::Span<const internal::ImageView> frames_;
};
} // namespace trtmc::clef
