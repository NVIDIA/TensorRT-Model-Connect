/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/video_llava/runtime/media.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        std::exit(1);
    }
}

template <typename Fn>
void require_throws(Fn&& fn, const char* msg) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    std::cerr << "FAIL (expected invalid_argument): " << msg << '\n';
    std::exit(1);
}

} // namespace

int main() {
    using namespace trtmc::video_llava;
    constexpr std::array<float, 3> kMean{0.48145466F, 0.4578275F, 0.40821073F};
    constexpr std::array<float, 3> kStd{0.26862954F, 0.26130258F, 0.27577711F};

    // Shortest-edge resize geometry matches get_resize_output_image_size.
    require(shortest_edge_resize_size({382, 640}, 224) == Size{224, 375}, "landscape 640x382");
    require(shortest_edge_resize_size({640, 382}, 224) == Size{375, 224}, "portrait 382x640");
    require(shortest_edge_resize_size({224, 224}, 224) == Size{224, 224}, "square 224x224");
    require(shortest_edge_resize_size({100, 200}, 224) == Size{224, 448}, "upscale 200x100");

    // Constant uint8 image must normalize to exact constant channel values.
    std::vector<uint8_t> solid(4 * 6 * 3);
    for (std::size_t i = 0; i < 24; ++i) {
        solid[i * 3 + 0] = 255;
        solid[i * 3 + 1] = 0;
        solid[i * 3 + 2] = 128;
    }
    trtmc::internal::ImageView view{
        solid.data(), solid.size(), 4, 6, 3, trtmc::internal::ImageFormat::UInt8};
    const auto img_out = image_pixels(view, 8, kMean, kStd);
    const auto vid_out = video_frame_pixels(view, 8, kMean, kStd, false);
    require(img_out.size() == 3 * 8 * 8, "image pixel buffer size");
    require(vid_out.size() == 3 * 8 * 8, "video pixel buffer size");
    for (std::size_t i = 0; i < 64; ++i) {
        require(std::abs(img_out[i] - (1.0F - kMean[0]) / kStd[0]) < 1e-6F, "R channel exact");
        require(std::abs(img_out[64 + i] - (0.0F - kMean[1]) / kStd[1]) < 1e-6F, "G channel exact");
        require(std::abs(vid_out[i] - img_out[i]) < 1e-6F, "solid video matches image");
    }

    // Transparent RGBA triggers float resize and white compositing.
    std::vector<uint8_t> rgba(4 * 4 * 4, 0);
    for (std::size_t i = 0; i < 16; ++i)
        rgba[i * 4 + 3] = 128;
    trtmc::internal::ImageView rgba_view{
        rgba.data(), rgba.size(), 4, 4, 4, trtmc::internal::ImageFormat::UInt8};
    require(video_uses_float_resize({&rgba_view, 1}),
            "semi-transparent frame triggers float resize");
    const auto comp = video_frame_pixels(rgba_view, 4, kMean, kStd, true);
    const float expected_r = ((1.0F - 128.0F / 255.0F) - kMean[0]) / kStd[0];
    require(std::abs(comp[0] - expected_r) < 1e-5F, "white background compositing");

    // Extreme aspect ratio (1x8192 -> 224x1,835,008) must be rejected before allocating buffers.
    require_throws([&] { static_cast<void>(shortest_edge_resize_size({1, 8192}, 224)); },
                   "pathological resized area rejected");

    // Opaque Float32 video frames must preserve sub-8-bit precision (0.5F != 128/255).
    std::vector<float> half_f32(4 * 4 * 3, 0.5F);
    trtmc::internal::ImageView half_view{half_f32.data(),
                                         half_f32.size() * sizeof(float),
                                         4,
                                         4,
                                         3,
                                         trtmc::internal::ImageFormat::Float32};
    require(video_uses_float_resize({&half_view, 1}), "opaque Float32 frame uses float resize");
    const auto half_out = video_frame_pixels(half_view, 4, kMean, kStd, true);
    const float expected_half_r = (0.5F - kMean[0]) / kStd[0];
    require(std::abs(half_out[0] - expected_half_r) < 1e-6F,
            "opaque Float32 video frame avoids 8-bit quantization");

    // NaN / out-of-range float inputs rejected.
    std::vector<float> bad_f32(4 * 4 * 3, 0.5F);
    bad_f32[0] = std::numeric_limits<float>::quiet_NaN();
    trtmc::internal::ImageView bad_view{bad_f32.data(),
                                        bad_f32.size() * sizeof(float),
                                        4,
                                        4,
                                        3,
                                        trtmc::internal::ImageFormat::Float32};
    require_throws([&] { static_cast<void>(image_pixels(bad_view, 4, kMean, kStd)); },
                   "NaN float image rejected");
    bad_f32[0] = 1.5F;
    require_throws([&] { static_cast<void>(image_pixels(bad_view, 4, kMean, kStd)); },
                   "out-of-range float image rejected");
    require_throws([&] { static_cast<void>(image_pixels(view, 8, kMean, {0.0F, 1.0F, 1.0F})); },
                   "zero std rejected");
    return 0;
}
