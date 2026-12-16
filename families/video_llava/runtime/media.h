/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/image.h"

#include <array>
#include <vector>

namespace trtmc::video_llava {

struct Size {
    int height{0};
    int width{0};
    bool operator==(const Size& other) const {
        return height == other.height && width == other.width;
    }
};

Size shortest_edge_resize_size(Size original, int shortest_edge);

bool video_uses_float_resize(Span<const internal::ImageView> frames);

// Matches VideoLlavaImageProcessor: Pillow bicubic shortest-edge resize -> center crop -> CLIP
// norm.
std::vector<float> image_pixels(const internal::ImageView& view, int image_size,
                                const std::array<float, 3>& mean, const std::array<float, 3>& std);

// Matches VideoLlavaVideoProcessor: Torchvision antialias bicubic shortest-edge resize -> center
// crop -> CLIP norm.
std::vector<float> video_frame_pixels(const internal::ImageView& frame, int image_size,
                                      const std::array<float, 3>& mean,
                                      const std::array<float, 3>& std, bool float_resize);

} // namespace trtmc::video_llava
