/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mirage/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace trtmc::mirage {
namespace {

std::size_t checked_pixels(std::uint32_t height, std::uint32_t width) {
    constexpr auto kLimit = static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max());
    if (height == 0 || width == 0 || height > kLimit || width > kLimit ||
        static_cast<std::uint64_t>(height) >
            std::numeric_limits<std::size_t>::max() / width / 4 / sizeof(float))
        throw std::invalid_argument("mirage image dimensions are empty or too large");
    return static_cast<std::size_t>(height) * width;
}

std::int32_t fit_side(std::int32_t value, double ratio, std::int32_t canvas) {
    const double scaled = std::max(1.0, std::floor(static_cast<double>(value) * ratio + 0.5));
    const auto rounded = static_cast<std::int32_t>(std::ceil(scaled / 32.0)) * 32;
    return std::min(canvas, std::max<std::int32_t>(32, rounded));
}

std::vector<float> resize_bilinear_half_pixel(const std::uint8_t* rgb, std::int32_t src_w,
                                              std::int32_t src_h, std::int32_t dst_w,
                                              std::int32_t dst_h) {
    std::vector<float> out(static_cast<std::size_t>(dst_h) * dst_w * 3);
    const double sx = static_cast<double>(src_w) / dst_w;
    const double sy = static_cast<double>(src_h) / dst_h;
    for (std::int32_t y = 0; y < dst_h; ++y) {
        double fy = (static_cast<double>(y) + 0.5) * sy - 0.5;
        fy = std::clamp(fy, 0.0, static_cast<double>(src_h - 1));
        const auto iy = static_cast<std::int32_t>(std::floor(fy));
        const double ty = fy - iy;
        const auto iy1 = std::min(iy + 1, src_h - 1);
        for (std::int32_t x = 0; x < dst_w; ++x) {
            double fx = (static_cast<double>(x) + 0.5) * sx - 0.5;
            fx = std::clamp(fx, 0.0, static_cast<double>(src_w - 1));
            const auto ix = static_cast<std::int32_t>(std::floor(fx));
            const double tx = fx - ix;
            const auto ix1 = std::min(ix + 1, src_w - 1);
            const auto a = (static_cast<std::size_t>(iy) * src_w + ix) * 3;
            const auto b = (static_cast<std::size_t>(iy) * src_w + ix1) * 3;
            const auto c = (static_cast<std::size_t>(iy1) * src_w + ix) * 3;
            const auto d = (static_cast<std::size_t>(iy1) * src_w + ix1) * 3;
            const auto o = (static_cast<std::size_t>(y) * dst_w + x) * 3;
            for (std::size_t k = 0; k < 3; ++k) {
                const double top = rgb[a + k] * (1.0 - tx) + rgb[b + k] * tx;
                const double bot = rgb[c + k] * (1.0 - tx) + rgb[d + k] * tx;
                out[o + k] = static_cast<float>(top * (1.0 - ty) + bot * ty);
            }
        }
    }
    return out;
}

std::vector<float> resize_area(const std::uint8_t* rgb, std::int32_t src_w, std::int32_t src_h,
                               std::int32_t dst_w, std::int32_t dst_h) {
    if (dst_w >= src_w || dst_h >= src_h)
        return resize_bilinear_half_pixel(rgb, src_w, src_h, dst_w, dst_h);
    std::vector<float> out(static_cast<std::size_t>(dst_h) * dst_w * 3);
    const double sx = static_cast<double>(src_w) / dst_w;
    const double sy = static_cast<double>(src_h) / dst_h;
    for (std::int32_t y = 0; y < dst_h; ++y) {
        const double ya = y * sy;
        const double yb = ya + sy;
        const auto y0 = static_cast<std::int32_t>(std::floor(ya));
        const auto y1 = std::min(src_h, static_cast<std::int32_t>(std::ceil(yb)));
        for (std::int32_t x = 0; x < dst_w; ++x) {
            const double xa = x * sx;
            const double xb = xa + sx;
            const auto x0 = static_cast<std::int32_t>(std::floor(xa));
            const auto x1 = std::min(src_w, static_cast<std::int32_t>(std::ceil(xb)));
            double r = 0.0, g = 0.0, b = 0.0, wt = 0.0;
            for (std::int32_t yy = y0; yy < y1; ++yy) {
                const double wy = std::min(yb, static_cast<double>(yy + 1)) -
                                  std::max(ya, static_cast<double>(yy));
                for (std::int32_t xx = x0; xx < x1; ++xx) {
                    const double wx = std::min(xb, static_cast<double>(xx + 1)) -
                                      std::max(xa, static_cast<double>(xx));
                    const double ww = wx * wy;
                    const auto p = (static_cast<std::size_t>(yy) * src_w + xx) * 3;
                    r += rgb[p] * ww;
                    g += rgb[p + 1] * ww;
                    b += rgb[p + 2] * ww;
                    wt += ww;
                }
            }
            const auto o = (static_cast<std::size_t>(y) * dst_w + x) * 3;
            out[o] = static_cast<float>(r / wt);
            out[o + 1] = static_cast<float>(g / wt);
            out[o + 2] = static_cast<float>(b / wt);
        }
    }
    return out;
}

} // namespace

std::vector<std::uint8_t> to_rgb8(const internal::ImageView& image) {
    const auto pixels = checked_pixels(image.height, image.width);
    const auto channels = static_cast<std::size_t>(image.channels);
    if (channels != 1 && channels != 3 && channels != 4)
        throw std::invalid_argument("mirage reads grayscale, RGB or RGBA images");
    const bool is_float = image.format == internal::ImageFormat::Float32;
    if (!is_float && image.format != internal::ImageFormat::UInt8)
        throw std::invalid_argument("mirage reads uint8 or float32 images");
    const auto element = is_float ? sizeof(float) : sizeof(std::uint8_t);
    if (image.data == nullptr || image.byte_size != pixels * channels * element)
        throw std::invalid_argument("mirage image data does not match its dimensions");

    const auto level = [&](std::size_t index) -> std::uint8_t {
        if (!is_float)
            return static_cast<const std::uint8_t*>(image.data)[index];
        const float value = static_cast<const float*>(image.data)[index];
        if (!std::isfinite(value) || value < 0.0F || value > 1.0F)
            throw std::invalid_argument("mirage float32 pixels must be finite and in [0, 1]");
        return static_cast<std::uint8_t>(std::lround(value * 255.0F));
    };
    std::vector<std::uint8_t> rgb(pixels * 3);
    for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
        if (is_float && channels == 4)
            (void)level(pixel * channels + 3);
        for (std::size_t c = 0; c < 3; ++c)
            rgb[pixel * 3 + c] = level(pixel * channels + (channels == 1 ? 0 : c));
    }
    return rgb;
}

LetterboxResult letterbox_nchw(const internal::ImageView& image, std::int32_t canvas) {
    if (canvas <= 0 || canvas % 32 != 0)
        throw std::invalid_argument("mirage canvas must be a positive multiple of 32");
    const auto rgb = to_rgb8(image);
    const auto src_w = static_cast<std::int32_t>(image.width);
    const auto src_h = static_cast<std::int32_t>(image.height);
    const double ratio = static_cast<double>(canvas) / std::max(src_w, src_h);
    const std::int32_t dst_w = fit_side(src_w, ratio, canvas);
    const std::int32_t dst_h = fit_side(src_h, ratio, canvas);
    const auto resized = resize_area(rgb.data(), src_w, src_h, dst_w, dst_h);

    const auto plane = static_cast<std::size_t>(canvas) * canvas;
    LetterboxResult result;
    result.canvas_nchw.assign(3 * plane, 0.0F);
    result.orig_width = src_w;
    result.orig_height = src_h;
    result.lb_width = dst_w;
    result.lb_height = dst_h;
    result.grid_h = dst_h / 32;
    result.grid_w = dst_w / 32;
    result.scale_x = static_cast<double>(dst_w) / src_w;
    result.scale_y = static_cast<double>(dst_h) / src_h;

    for (std::int32_t y = 0; y < dst_h; ++y) {
        for (std::int32_t x = 0; x < dst_w; ++x) {
            const auto src = (static_cast<std::size_t>(y) * dst_w + x) * 3;
            const auto dst = static_cast<std::size_t>(y) * canvas + x;
            for (std::size_t c = 0; c < 3; ++c)
                result.canvas_nchw[c * plane + dst] = resized[src + c] / 127.5F - 1.0F;
        }
    }
    return result;
}

} // namespace trtmc::mirage
