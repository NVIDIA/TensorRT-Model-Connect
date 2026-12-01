/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llava_onevision/runtime/media.h"

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}

} // namespace

int main() {
    using namespace trtmc::llava_onevision;
    const std::array grids{Size{384, 384}, Size{384, 768}, Size{768, 384}};
    const auto wide = layout_image({381, 760}, {grids.data(), grids.size()}, 384, 27);
    require(wide.tiles() == 3 && wide.canvas == Size{384, 768}, "Wrong wide-image grid");
    require(wide.fit == Size{384, 766}, "Wrong ceiling on fit width");
    require(wide.unpadded == Size{27, 54} && wide.tokens() == 2214, "Wrong unpadded feature count");

    const std::array square_canvas{Size{384, 384}};
    const auto floating_fit =
        layout_image({170, 272}, {square_canvas.data(), square_canvas.size()}, 384, 27);
    require(floating_fit.fit == Size{241, 384}, "Wrong floating-point resize ceiling");

    const std::array large_canvas{Size{768, 2304}};
    const auto capped =
        layout_image({768, 2134}, {large_canvas.data(), large_canvas.size()}, 384, 27);
    require(capped.unpadded == Size{54, 150}, "Unexpected AnyRes test feature shape");
    require(capped.output == Size{48, 134}, "Wrong Python floor division in AnyRes cap");

    const auto multi = layout_image({384, 768}, {}, 384, 27);
    require(multi.tiles() == 1 && multi.tokens() == 730, "Wrong multi-image base/newline layout");
    const std::array packed_source{10.F, 20.F, 30.F, 40.F, 1.F, 2.F, 3.F, 4.F, 5.F, 6.F, 7.F, 8.F};
    const std::array newline{-1.F};
    const std::array tiles{Size{4, 8}};
    const auto layout = layout_image({4, 8}, {tiles.data(), tiles.size()}, 4, 2);
    const auto packed = pack_image({packed_source.data(), packed_source.size()},
                                   {newline.data(), newline.size()}, layout);
    require(packed == std::vector<float>{10, 20, 30, 40, 1, 2, 5, 6, -1, 3, 4, 7, 8, -1},
            "Wrong global/tile/newline ordering");

    // Half-precision subtraction would overflow on adjacent opposing maxima.
    const std::array maximums{65504.F, -65504.F, -65504.F, 65504.F};
    const auto pooled = pool_frame({maximums.data(), maximums.size()}, 2, 1);
    require(pooled.size() == 1 && std::isfinite(pooled.front()) && pooled.front() == 0,
            "Feature interpolation needs widened intermediates");
    const std::array odd_grid{0.F, 1.F, 2.F, 3.F, 4.F, 5.F, 6.F, 7.F, 8.F};
    require(pool_frame({odd_grid.data(), odd_grid.size()}, 3, 1) ==
                std::vector<float>{1, 2.5F, 5.5F, 7},
            "Wrong odd video grid pooling coordinates");

    const std::array<uint8_t, 3> rgb{255, 0, 128};
    const trtmc::internal::ImageView color{
        rgb.data(), rgb.size(), 1, 1, 3, trtmc::internal::ImageFormat::UInt8};
    const auto normalized = video_pixels(color, 4, false);
    require(normalized.size() == 48 && normalized[0] == 1.0F && normalized[16] == -1.0F &&
                std::abs(normalized[32] - 1.0F / 255.0F) < 1e-7F,
            "Video normalization differs from the checkpoint processor");

    std::array<uint8_t, 13 * 5 * 3> portrait{};
    for (size_t i = 0; i < portrait.size(); ++i)
        portrait[i] = uint8_t((i * 37 + i * i * 3) % 256);
    const trtmc::internal::ImageView tall{
        portrait.data(), portrait.size(), 13, 5, 3, trtmc::internal::ImageFormat::UInt8};
    const std::array portrait_grid{Size{4, 4}};
    const auto portrait_pixels = image_pixels(
        tall, 4, layout_image({13, 5}, {portrait_grid.data(), portrait_grid.size()}, 4, 4));
    // Red channel of Pillow 13's bicubic 4x4 global view. The large height
    // reduction selects vertical-first resampling, which rounds between passes.
    const std::array expected{141, 121, 97,  123, 189, 177, 184, 105,
                              79,  86,  144, 120, 132, 93,  160, 197};
    for (size_t i = 0; i < expected.size(); ++i)
        require(std::lround((portrait_pixels[i] + 1.0F) * 127.5F) == expected[i],
                "Bicubic global view differs from Pillow 13");

    const auto video_portrait = video_pixels(tall, 4, false);
    // The video's torchvision CPU path quantizes taps and resizes width first.
    const std::array expected_video{141, 121, 97,  123, 189, 177, 184, 105,
                                    78,  86,  144, 120, 132, 94,  160, 196};
    for (size_t i = 0; i < expected_video.size(); ++i)
        require(std::lround((video_portrait[i] + 1.0F) * 127.5F) == expected_video[i],
                "Video bicubic resize differs from torchvision");

    const std::array<uint8_t, 8> rgba{0, 64, 255, 128, 10, 15, 20, 0};
    const trtmc::internal::ImageView transparent{
        rgba.data(), rgba.size(), 1, 2, 4, trtmc::internal::ImageFormat::UInt8};
    const auto blended = video_pixels(transparent, 1, true);
    const float alpha = 128.0F / 255.0F;
    require(blended.size() == 3 && std::abs(blended[0] - (1 - alpha)) < 1e-6F &&
                std::abs(blended[1] - (1 - alpha + alpha * (64.0F / 255.0F))) < 1e-6F &&
                blended[2] == 1.0F,
            "Transparent video needs fractional white compositing before resize");

    const std::array<uint8_t, 4> opaque_rgba{9, 74, 195, 255};
    const trtmc::internal::ImageView opaque{
        opaque_rgba.data(), opaque_rgba.size(), 1, 1, 4, trtmc::internal::ImageFormat::UInt8};
    const trtmc::internal::ImageView rgb_only{
        opaque_rgba.data(), 3, 1, 1, 3, trtmc::internal::ImageFormat::UInt8};
    require(video_pixels(opaque, 4, false) == video_pixels(rgb_only, 4, false),
            "Opaque video must preserve RGB");

    const std::array<uint8_t, 8> almost_black{0, 0, 0, 255, 1, 1, 1, 255};
    const trtmc::internal::ImageView opaque_pair{
        almost_black.data(), almost_black.size(), 1, 2, 4, trtmc::internal::ImageFormat::UInt8};
    const std::array frames{transparent, opaque_pair};
    const bool float_video = video_uses_float_resize({frames.data(), frames.size()});
    require(float_video, "A translucent frame must promote the whole video");
    require(!video_uses_float_resize({frames.data() + 1, 1}),
            "An opaque-only video stays in bytes");
    const auto opaque_float = video_pixels(opaque_pair, 1, float_video);
    require(std::abs(opaque_float[0] - (1.0F / 255.0F - 1.0F)) < 1e-6F,
            "An opaque frame in a translucent video must keep fractions");

    const auto image_rgba = image_pixels(transparent, 2, layout_image({1, 2}, {}, 2, 1));
    require(image_rgba[0] == -1.0F,
            "PIL image conversion must preserve the color under transparent pixels");
    const std::array invalid_alpha{0.F, 0.F, 0.F, std::numeric_limits<float>::quiet_NaN()};
    const trtmc::internal::ImageView with_invalid_alpha{invalid_alpha.data(),
                                                        sizeof(invalid_alpha),
                                                        1,
                                                        1,
                                                        4,
                                                        trtmc::internal::ImageFormat::Float32};
    bool rejected_alpha = false;
    try {
        static_cast<void>(image_pixels(with_invalid_alpha, 1, layout_image({1, 1}, {}, 1, 1)));
    } catch (const std::invalid_argument&) {
        rejected_alpha = true;
    }
    require(rejected_alpha, "Invalid alpha passed input validation");

    const std::vector<uint8_t> narrow_pixels(8192 * 3, 127);
    const trtmc::internal::ImageView narrow{narrow_pixels.data(),
                                            narrow_pixels.size(),
                                            8192,
                                            1,
                                            3,
                                            trtmc::internal::ImageFormat::UInt8};
    const auto padded = image_pixels(narrow, 4, layout_image({8192, 1}, {}, 4, 2));
    require(padded.size() == 48, "Narrow image produced a wrong padded tile shape");
    for (float value : padded)
        require(std::abs(value + 1.0F / 255.0F) < 1e-7F, "Padding introduced a pixel seam");

    const std::array invalid{0.F, std::numeric_limits<float>::quiet_NaN(), 1.F};
    const trtmc::internal::ImageView view{
        invalid.data(), sizeof(invalid), 1, 1, 3, trtmc::internal::ImageFormat::Float32};
    bool rejected = false;
    try {
        static_cast<void>(video_pixels(view, 4, false));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "A nonfinite video frame passed preprocessing");
}
