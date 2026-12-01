/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/image.h"

#include <vector>

namespace trtmc::llava_onevision {

struct Size {
    int height;
    int width;
    constexpr bool operator==(const Size& other) const {
        return height == other.height && width == other.width;
    }
};

struct ImageLayout {
    Size canvas{};
    Size fit{};
    Size tile_grid{};
    Size unpadded{};
    Size output{};
    int top{};
    int left{};
    int patch_side{};
    int tiles() const;
    int tokens() const;
};

ImageLayout layout_image(Size original, Span<const Size> grids, int tile, int patch_side);
std::vector<float> image_pixels(const internal::ImageView& view, int tile,
                                const ImageLayout& layout);
bool video_uses_float_resize(Span<const internal::ImageView> frames);
std::vector<float> video_pixels(const internal::ImageView& frame, int tile, bool float_resize);
std::vector<float> pack_image(Span<const float> features, Span<const float> newline,
                              const ImageLayout& layout);
std::vector<float> pool_frame(Span<const float> features, int patch_side, int width);

} // namespace trtmc::llava_onevision
