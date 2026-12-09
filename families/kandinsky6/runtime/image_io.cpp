/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky6/runtime/image_io.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#ifdef TRTMC_KANDINSKY6_ENABLE_PNG_IO
#include <zlib.h>
#endif

namespace trtmc::kandinsky6 {
namespace {

constexpr std::uint64_t kMaxImageWorkingBytes = 256ULL * 1024ULL * 1024ULL;
#ifdef TRTMC_KANDINSKY6_ENABLE_PNG_IO
constexpr std::size_t kMaxImageFileBytes = 64U * 1024U * 1024U;
#endif
constexpr double kPi = 3.14159265358979323846;

double sinc_normalized(double x) noexcept {
    if (x == 0.0)
        return 1.0;
    const double px = x * kPi;
    return std::sin(px) / px;
}

double lanczos3_filter(double x) noexcept {
    if (x <= -3.0 || x >= 3.0)
        return 0.0;
    return sinc_normalized(x) * sinc_normalized(x / 3.0);
}

struct PillowCoeffs {
    std::int32_t ksize{0};
    std::vector<std::int32_t> bounds;      // [dst * 2]: (xmin, count)
    std::vector<std::int32_t> fixed_w_i32; // [dst * ksize] Pillow 22-bit fixed-point weights
};

PillowCoeffs compute_pillow_lanczos_coeffs(std::int32_t src_size, std::int64_t full_dst_size,
                                           std::int64_t out_offset, std::int32_t out_count) {
    const double scale = static_cast<double>(src_size) / static_cast<double>(full_dst_size);
    const double filter_scale = std::max(1.0, scale);
    const double support = 3.0 * filter_scale;
    const double ceil_sup = std::ceil(support);
    if (!std::isfinite(ceil_sup) || ceil_sup > 32768.0)
        throw std::invalid_argument("kandinsky6 Lanczos kernel support out of bounds");
    const std::int32_t ksize = static_cast<std::int32_t>(ceil_sup) * 2 + 1;

    PillowCoeffs res;
    res.ksize = ksize;
    res.bounds.resize(static_cast<std::size_t>(out_count) * 2U);
    res.fixed_w_i32.assign(static_cast<std::size_t>(out_count) * static_cast<std::size_t>(ksize),
                           0);

    std::vector<double> row_w(static_cast<std::size_t>(ksize));
    constexpr int kPrecisionBits = 32 - 8 - 2; // 22 bits in Pillow ImagingResampleHorizontal_8u
    const double fixed_scale = static_cast<double>(1U << kPrecisionBits);

    for (std::int32_t i = 0; i < out_count; ++i) {
        const std::int64_t xx = out_offset + static_cast<std::int64_t>(i);
        const double center = (static_cast<double>(xx) + 0.5) * scale;
        const std::int32_t xmin = std::max<std::int32_t>(
            0, static_cast<std::int32_t>(std::floor(center - support + 0.5)));
        const std::int32_t xmax = std::min<std::int32_t>(
            src_size, static_cast<std::int32_t>(std::floor(center + support + 0.5)));
        const std::int32_t count = xmax - xmin;
        double ww = 0.0;
        for (std::int32_t x = 0; x < count; ++x) {
            const double w =
                lanczos3_filter((static_cast<double>(x + xmin) - center + 0.5) / filter_scale);
            row_w[static_cast<std::size_t>(x)] = w;
            ww += w;
        }
        std::int32_t* dst_row =
            res.fixed_w_i32.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(ksize);
        for (std::int32_t x = 0; x < count; ++x) {
            const double norm_w = (ww != 0.0) ? (row_w[static_cast<std::size_t>(x)] / ww) : 0.0;
            if (norm_w < 0.0)
                dst_row[x] = static_cast<std::int32_t>(-0.5 + norm_w * fixed_scale);
            else
                dst_row[x] = static_cast<std::int32_t>(0.5 + norm_w * fixed_scale);
        }
        res.bounds[static_cast<std::size_t>(i) * 2U] = xmin;
        res.bounds[static_cast<std::size_t>(i) * 2U + 1U] = count;
    }
    return res;
}

inline std::uint8_t clip8_pillow(std::int32_t ss) noexcept {
    constexpr int kPrecisionBits = 22;
    const std::int32_t v = ss >> kPrecisionBits;
    if (v <= 0)
        return 0;
    if (v >= 255)
        return 255;
    return static_cast<std::uint8_t>(v);
}

// Evaluates Pillow's separable Lanczos resize ONLY over the center-cropped output window
// `[off_y, off_y + crop_h) x [off_x, off_x + crop_w)` of a virtual `full_h x full_w` resize,
// keeping intermediate memory bounded by `O(max(src_h * crop_w, crop_h * src_w))`.
std::vector<std::uint8_t>
resize_rgb_u8_pillow_lanczos_crop(const std::uint8_t* src, std::int32_t src_h, std::int32_t src_w,
                                  std::int64_t full_h, std::int64_t full_w, std::int64_t off_y,
                                  std::int64_t off_x, std::int32_t crop_h, std::int32_t crop_w) {
    const bool need_h = (static_cast<std::int64_t>(src_w) != full_w);
    const bool need_v = (static_cast<std::int64_t>(src_h) != full_h);
    if (!need_h && !need_v) {
        std::vector<std::uint8_t> out(static_cast<std::size_t>(crop_h) *
                                      static_cast<std::size_t>(crop_w) * 3U);
        for (std::int32_t y = 0; y < crop_h; ++y) {
            const std::uint8_t* srow =
                src + (static_cast<std::size_t>(off_y + y) * static_cast<std::size_t>(src_w) +
                       static_cast<std::size_t>(off_x)) *
                          3U;
            std::copy(srow, srow + static_cast<std::size_t>(crop_w) * 3U,
                      out.data() +
                          static_cast<std::size_t>(y) * static_cast<std::size_t>(crop_w) * 3U);
        }
        return out;
    }

    // Match Pillow 13 `ImagingResampleInner` pass order using pixels removed per axis on the
    // full resize dimensions (`src_h - full_h > max(0, src_w - full_w) * 2`).
    const std::int64_t dh_removed = static_cast<std::int64_t>(src_h) - full_h;
    const std::int64_t dw_removed =
        std::max<std::int64_t>(0, static_cast<std::int64_t>(src_w) - full_w);
    const bool vert_first = need_v && (!need_h || (dh_removed > 0 && dh_removed > 2 * dw_removed));

    auto run_horiz_win = [](const std::uint8_t* in, std::int32_t h, std::int32_t in_w,
                            std::int64_t total_out_w, std::int64_t x0, std::int32_t win_w) {
        if (static_cast<std::int64_t>(in_w) == total_out_w) {
            std::vector<std::uint8_t> out(static_cast<std::size_t>(h) *
                                          static_cast<std::size_t>(win_w) * 3U);
            for (std::int32_t y = 0; y < h; ++y) {
                const std::uint8_t* srow =
                    in + (static_cast<std::size_t>(y) * static_cast<std::size_t>(in_w) +
                          static_cast<std::size_t>(x0)) *
                             3U;
                std::copy(srow, srow + static_cast<std::size_t>(win_w) * 3U,
                          out.data() +
                              static_cast<std::size_t>(y) * static_cast<std::size_t>(win_w) * 3U);
            }
            return out;
        }
        const auto coeffs = compute_pillow_lanczos_coeffs(in_w, total_out_w, x0, win_w);
        std::vector<std::uint8_t> out(static_cast<std::size_t>(h) *
                                      static_cast<std::size_t>(win_w) * 3U);
        constexpr std::int32_t kHalf = 1 << 21;
        for (std::int32_t y = 0; y < h; ++y) {
            const std::uint8_t* srow =
                in + static_cast<std::size_t>(y) * static_cast<std::size_t>(in_w) * 3U;
            std::uint8_t* drow =
                out.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(win_w) * 3U;
            for (std::int32_t xx = 0; xx < win_w; ++xx) {
                const std::int32_t xmin = coeffs.bounds[static_cast<std::size_t>(xx) * 2U];
                const std::int32_t count = coeffs.bounds[static_cast<std::size_t>(xx) * 2U + 1U];
                const std::int32_t* k =
                    coeffs.fixed_w_i32.data() +
                    static_cast<std::size_t>(xx) * static_cast<std::size_t>(coeffs.ksize);
                std::int32_t ss0 = kHalf, ss1 = kHalf, ss2 = kHalf;
                for (std::int32_t i = 0; i < count; ++i) {
                    const std::uint8_t* px = srow + static_cast<std::size_t>(xmin + i) * 3U;
                    ss0 += static_cast<std::int32_t>(px[0]) * k[i];
                    ss1 += static_cast<std::int32_t>(px[1]) * k[i];
                    ss2 += static_cast<std::int32_t>(px[2]) * k[i];
                }
                drow[static_cast<std::size_t>(xx) * 3U + 0U] = clip8_pillow(ss0);
                drow[static_cast<std::size_t>(xx) * 3U + 1U] = clip8_pillow(ss1);
                drow[static_cast<std::size_t>(xx) * 3U + 2U] = clip8_pillow(ss2);
            }
        }
        return out;
    };

    auto run_vert_win = [](const std::uint8_t* in, std::int32_t in_h, std::int32_t w,
                           std::int64_t total_out_h, std::int64_t y0, std::int32_t win_h) {
        if (static_cast<std::int64_t>(in_h) == total_out_h) {
            const std::size_t stride = static_cast<std::size_t>(w) * 3U;
            const std::uint8_t* start = in + static_cast<std::size_t>(y0) * stride;
            return std::vector<std::uint8_t>(start,
                                             start + static_cast<std::size_t>(win_h) * stride);
        }
        const auto coeffs = compute_pillow_lanczos_coeffs(in_h, total_out_h, y0, win_h);
        std::vector<std::uint8_t> out(static_cast<std::size_t>(win_h) *
                                      static_cast<std::size_t>(w) * 3U);
        constexpr std::int32_t kHalf = 1 << 21;
        const std::size_t stride = static_cast<std::size_t>(w) * 3U;
        for (std::int32_t yy = 0; yy < win_h; ++yy) {
            const std::int32_t ymin = coeffs.bounds[static_cast<std::size_t>(yy) * 2U];
            const std::int32_t count = coeffs.bounds[static_cast<std::size_t>(yy) * 2U + 1U];
            const std::int32_t* k =
                coeffs.fixed_w_i32.data() +
                static_cast<std::size_t>(yy) * static_cast<std::size_t>(coeffs.ksize);
            std::uint8_t* drow = out.data() + static_cast<std::size_t>(yy) * stride;
            for (std::size_t c = 0; c < stride; ++c) {
                std::int32_t ss = kHalf;
                for (std::int32_t i = 0; i < count; ++i) {
                    ss += static_cast<std::int32_t>(
                              in[static_cast<std::size_t>(ymin + i) * stride + c]) *
                          k[i];
                }
                drow[c] = clip8_pillow(ss);
            }
        }
        return out;
    };

    if (vert_first) {
        auto mid = run_vert_win(src, src_h, src_w, full_h, off_y, crop_h);
        return run_horiz_win(mid.data(), crop_h, src_w, full_w, off_x, crop_w);
    }
    auto mid = run_horiz_win(src, src_h, src_w, full_w, off_x, crop_w);
    return run_vert_win(mid.data(), src_h, crop_w, full_h, off_y, crop_h);
}

#ifdef TRTMC_KANDINSKY6_ENABLE_PNG_IO
std::uint32_t read_be32(const std::uint8_t* p) noexcept {
    return (static_cast<std::uint32_t>(p[0]) << 24) | (static_cast<std::uint32_t>(p[1]) << 16) |
           (static_cast<std::uint32_t>(p[2]) << 8) | static_cast<std::uint32_t>(p[3]);
}

void write_be32(std::vector<std::uint8_t>& buf, std::uint32_t v) {
    buf.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFU));
    buf.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFU));
    buf.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFU));
    buf.push_back(static_cast<std::uint8_t>(v & 0xFFU));
}

void write_png_chunk(std::vector<std::uint8_t>& out, const char type[4],
                     const std::uint8_t* payload, std::size_t len) {
    write_be32(out, static_cast<std::uint32_t>(len));
    const std::size_t type_pos = out.size();
    out.insert(out.end(), reinterpret_cast<const std::uint8_t*>(type),
               reinterpret_cast<const std::uint8_t*>(type) + 4);
    if (len > 0)
        out.insert(out.end(), payload, payload + len);
    const uLong crc = crc32(0L, out.data() + type_pos, static_cast<uInt>(4 + len));
    write_be32(out, static_cast<std::uint32_t>(crc));
}

std::uint8_t paeth_predictor(int a, int b, int c) noexcept {
    const int p = a + b - c;
    const int pa = std::abs(p - a);
    const int pb = std::abs(p - b);
    const int pc = std::abs(p - c);
    if (pa <= pb && pa <= pc)
        return static_cast<std::uint8_t>(a);
    if (pb <= pc)
        return static_cast<std::uint8_t>(b);
    return static_cast<std::uint8_t>(c);
}

RgbImageU8 decode_png(const std::vector<std::uint8_t>& bytes) {
    static constexpr std::array<std::uint8_t, 8> kSig{137, 80, 78, 71, 13, 10, 26, 10};
    if (bytes.size() < 33 || !std::equal(kSig.begin(), kSig.end(), bytes.begin()))
        throw std::invalid_argument("Invalid PNG signature");

    std::uint32_t width = 0, height = 0;
    std::uint8_t bit_depth = 0, color_type = 0, interlace = 0;
    bool seen_ihdr = false, seen_iend = false;
    std::vector<std::uint8_t> idat;

    std::size_t pos = 8;
    while (pos + 12 <= bytes.size()) {
        const std::uint32_t len = read_be32(bytes.data() + pos);
        if (len > bytes.size() - pos - 12)
            throw std::invalid_argument("Truncated PNG chunk");
        const char* type = reinterpret_cast<const char*>(bytes.data() + pos + 4);
        const std::uint8_t* data = bytes.data() + pos + 8;
        const std::uint32_t expected_crc = read_be32(bytes.data() + pos + 8 + len);
        const auto actual_crc = static_cast<std::uint32_t>(
            crc32(0L, bytes.data() + pos + 4, static_cast<uInt>(4 + len)));
        if (expected_crc != actual_crc)
            throw std::invalid_argument("Corrupted PNG chunk CRC");

        if (std::memcmp(type, "IHDR", 4) == 0) {
            if (seen_ihdr || len != 13)
                throw std::invalid_argument("Invalid PNG IHDR");
            width = read_be32(data);
            height = read_be32(data + 4);
            bit_depth = data[8];
            color_type = data[9];
            interlace = data[12];
            if (width == 0 || height == 0 || width > 8192 || height > 8192 || bit_depth != 8 ||
                (color_type != 2 && color_type != 6) || data[10] != 0 || data[11] != 0 ||
                interlace != 0) {
                throw std::invalid_argument(
                    "Unsupported PNG format (requires non-interlaced 8-bit RGB/RGBA <= 8192x8192)");
            }
            seen_ihdr = true;
        } else if (std::memcmp(type, "IDAT", 4) == 0) {
            if (!seen_ihdr)
                throw std::invalid_argument("PNG IDAT before IHDR");
            idat.insert(idat.end(), data, data + len);
        } else if (std::memcmp(type, "IEND", 4) == 0) {
            seen_iend = true;
            pos += 12 + len;
            break;
        }
        pos += 12 + len;
    }
    if (!seen_ihdr || !seen_iend || idat.empty())
        throw std::invalid_argument("Incomplete PNG stream");

    const std::size_t bpp = (color_type == 6) ? 4U : 3U;
    const std::size_t row_bytes = static_cast<std::size_t>(width) * bpp;
    const std::size_t raw_size = static_cast<std::size_t>(height) * (1U + row_bytes);
    if (raw_size > kMaxImageWorkingBytes)
        throw std::invalid_argument("Decoded PNG exceeds working memory limit");

    std::vector<std::uint8_t> raw(raw_size);
    uLongf dest_len = static_cast<uLongf>(raw_size);
    if (uncompress(raw.data(), &dest_len, idat.data(), static_cast<uLong>(idat.size())) != Z_OK ||
        dest_len != raw_size) {
        throw std::invalid_argument("PNG zlib decompression failed or length mismatch");
    }

    std::vector<std::uint8_t> cur_row(row_bytes, 0), prev_row(row_bytes, 0);
    RgbImageU8 out;
    out.height = height;
    out.width = width;
    out.pixels.resize(static_cast<std::size_t>(height) * static_cast<std::size_t>(width) * 3U);

    for (std::uint32_t y = 0; y < height; ++y) {
        const std::uint8_t* src = raw.data() + static_cast<std::size_t>(y) * (1U + row_bytes);
        const std::uint8_t filter = src[0];
        const std::uint8_t* fdata = src + 1;
        for (std::size_t i = 0; i < row_bytes; ++i) {
            const int a = (i >= bpp) ? cur_row[i - bpp] : 0;
            const int b = prev_row[i];
            const int c = (i >= bpp) ? prev_row[i - bpp] : 0;
            switch (filter) {
            case 0:
                cur_row[i] = fdata[i];
                break;
            case 1:
                cur_row[i] = static_cast<std::uint8_t>(fdata[i] + a);
                break;
            case 2:
                cur_row[i] = static_cast<std::uint8_t>(fdata[i] + b);
                break;
            case 3:
                cur_row[i] = static_cast<std::uint8_t>(fdata[i] + ((a + b) >> 1));
                break;
            case 4:
                cur_row[i] = static_cast<std::uint8_t>(fdata[i] + paeth_predictor(a, b, c));
                break;
            default:
                throw std::invalid_argument("Invalid PNG scanline filter type");
            }
        }
        std::uint8_t* dst =
            out.pixels.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(width) * 3U;
        for (std::uint32_t x = 0; x < width; ++x) {
            dst[x * 3U + 0U] = cur_row[x * bpp + 0U];
            dst[x * 3U + 1U] = cur_row[x * bpp + 1U];
            dst[x * 3U + 2U] = cur_row[x * bpp + 2U];
        }
        prev_row.swap(cur_row);
    }
    return out;
}
#endif

} // namespace

std::vector<float> preprocess_reference_image(const internal::ImageView& image,
                                              std::int32_t dst_height, std::int32_t dst_width) {
    if (image.data == nullptr || image.height == 0 || image.width == 0)
        throw std::invalid_argument("kandinsky6 initial_image is empty");
    if (image.channels != 3)
        throw std::invalid_argument("kandinsky6 initial_image must have 3 RGB channels");
    if (image.height > 8192 || image.width > 8192 || dst_height <= 0 || dst_height > 1024 ||
        dst_width <= 0 || dst_width > 1024) {
        throw std::invalid_argument("kandinsky6 image dimensions out of supported bounds");
    }

    const std::size_t elem_count =
        static_cast<std::size_t>(image.height) * static_cast<std::size_t>(image.width) * 3U;
    const std::size_t elem_bytes = (image.format == internal::ImageFormat::UInt8) ? 1U : 4U;
    if (image.byte_size != elem_count * elem_bytes)
        throw std::invalid_argument("kandinsky6 initial_image byte_size does not match H*W*3");

    const auto src_h = static_cast<std::int32_t>(image.height);
    const auto src_w = static_cast<std::int32_t>(image.width);
    const std::size_t plane =
        static_cast<std::size_t>(dst_height) * static_cast<std::size_t>(dst_width);
    std::vector<float> nchw(3U * plane);

    if (image.format == internal::ImageFormat::UInt8) {
        // Matches `Kandinsky6TI2VAPipeline.encode_image` on PIL images (`_resize_and_crop`
        // LANCZOS), evaluating only the cropped window so extreme aspect ratios never allocate
        // unbounded intermediates.
        const double target_ratio =
            static_cast<double>(dst_width) / static_cast<double>(dst_height);
        const double src_ratio = static_cast<double>(src_w) / static_cast<double>(src_h);
        const std::int64_t r_w =
            (target_ratio > src_ratio)
                ? static_cast<std::int64_t>(dst_width)
                : (static_cast<std::int64_t>(src_w) * static_cast<std::int64_t>(dst_height)) /
                      static_cast<std::int64_t>(src_h);
        const std::int64_t r_h =
            (target_ratio <= src_ratio)
                ? static_cast<std::int64_t>(dst_height)
                : (static_cast<std::int64_t>(src_h) * static_cast<std::int64_t>(dst_width)) /
                      static_cast<std::int64_t>(src_w);
        if (r_w < dst_width || r_h < dst_height)
            throw std::invalid_argument(
                "kandinsky6 center-crop resize dimensions underflow target");

        const std::int64_t off_x = (r_w / 2) - (static_cast<std::int64_t>(dst_width) / 2);
        const std::int64_t off_y = (r_h / 2) - (static_cast<std::int64_t>(dst_height) / 2);
        const auto cropped =
            resize_rgb_u8_pillow_lanczos_crop(static_cast<const std::uint8_t*>(image.data), src_h,
                                              src_w, r_h, r_w, off_y, off_x, dst_height, dst_width);

        for (std::int32_t y = 0; y < dst_height; ++y) {
            for (std::int32_t x = 0; x < dst_width; ++x) {
                const std::size_t d_px =
                    static_cast<std::size_t>(y) * static_cast<std::size_t>(dst_width) +
                    static_cast<std::size_t>(x);
                const std::size_t s_idx = d_px * 3U;
                for (std::size_t c = 0; c < 3U; ++c) {
                    const float unit = static_cast<float>(cropped[s_idx + c]) * (1.0F / 255.0F);
                    nchw[c * plane + d_px] = 2.0F * unit - 1.0F;
                }
            }
        }
        return nchw;
    }

    if (image.format != internal::ImageFormat::Float32)
        throw std::invalid_argument("Unsupported kandinsky6 ImageFormat");

    const auto* src_f = static_cast<const float*>(image.data);
    for (std::size_t i = 0; i < elem_count; ++i) {
        if (!std::isfinite(src_f[i]) || src_f[i] < 0.0F || src_f[i] > 1.0F)
            throw std::invalid_argument("kandinsky6 Float32 image pixels must be finite in [0, 1]");
    }

    // Matches `VideoProcessor.preprocess` on float32 arrays (`F.interpolate(..., mode='nearest')`
    // evaluates `floor(d * (float(src) / float(dst)))` in FP32, followed by `2*v - 1`).
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_height);
    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_width);
    for (std::int32_t y = 0; y < dst_height; ++y) {
        const auto sy = std::clamp(
            static_cast<std::int32_t>(std::floor(static_cast<float>(y) * scale_y)), 0, src_h - 1);
        for (std::int32_t x = 0; x < dst_width; ++x) {
            const auto sx =
                std::clamp(static_cast<std::int32_t>(std::floor(static_cast<float>(x) * scale_x)),
                           0, src_w - 1);
            const std::size_t s_idx =
                (static_cast<std::size_t>(sy) * static_cast<std::size_t>(src_w) +
                 static_cast<std::size_t>(sx)) *
                3U;
            const std::size_t d_px =
                static_cast<std::size_t>(y) * static_cast<std::size_t>(dst_width) +
                static_cast<std::size_t>(x);
            for (std::size_t c = 0; c < 3U; ++c)
                nchw[c * plane + d_px] = 2.0F * src_f[s_idx + c] - 1.0F;
        }
    }
    return nchw;
}

VaeTemporalTileAssembler::VaeTemporalTileAssembler(std::int32_t num_frames, std::int32_t height,
                                                   std::int32_t width, bool multi_tile)
    : num_frames_(num_frames),
      hw_(static_cast<std::size_t>(height) * static_cast<std::size_t>(width)),
      multi_tile_(multi_tile) {
    if (num_frames <= 0 || height <= 0 || width <= 0)
        throw std::invalid_argument("Invalid video dimensions");
    thwc_.assign(static_cast<std::size_t>(num_frames_) * hw_ * 3U, 0.0F);
}

void VaeTemporalTileAssembler::add_tile(const float* tile_ncthw, std::size_t elem_count,
                                        std::int32_t raw_tile_frames) {
    if (tile_ncthw == nullptr || raw_tile_frames <= 0)
        throw std::invalid_argument("Invalid VAE tile buffer");
    const std::size_t expected = 3U * static_cast<std::size_t>(raw_tile_frames) * hw_;
    if (elem_count != expected)
        throw std::runtime_error("Decoded VAE tile size mismatch");
    for (std::size_t i = 0; i < elem_count; ++i) {
        if (!std::isfinite(tile_ncthw[i]))
            throw std::runtime_error("Non-finite value in decoded VAE tile");
    }

    auto write_frame_chw_to_thwc = [&](const float* chw, std::int32_t dst_frame) {
        float* dst = thwc_.data() + static_cast<std::size_t>(dst_frame) * hw_ * 3U;
        for (std::size_t px = 0; px < hw_; ++px) {
            for (std::size_t c = 0; c < 3U; ++c) {
                dst[px * 3U + c] = std::clamp(chw[c * hw_ + px] * 0.5F + 0.5F, 0.0F, 1.0F);
            }
        }
    };

    if (!multi_tile_) {
        if (tile_idx_ > 0U || raw_tile_frames < num_frames_)
            throw std::runtime_error("Single VAE tile produced fewer than num_frames");
        std::vector<float> frame_chw(3U * hw_);
        for (std::int32_t f = 0; f < num_frames_; ++f) {
            for (std::size_t c = 0; c < 3U; ++c) {
                const float* src_plane =
                    tile_ncthw +
                    (c * static_cast<std::size_t>(raw_tile_frames) + static_cast<std::size_t>(f)) *
                        hw_;
                std::copy(src_plane, src_plane + hw_, frame_chw.data() + c * hw_);
            }
            write_frame_chw_to_thwc(frame_chw.data(), f);
        }
        emitted_ = num_frames_;
        ++tile_idx_;
        return;
    }

    // Multi-tile: drop frame 0 for tiles `tile_idx_ > 0` (`decoded = decoded[:, :, 1:]`),
    // blend the 4-frame overlap against the previous blended tile's tail, and emit stride frames.
    constexpr std::int32_t kBlendFrames = 4;
    constexpr std::int32_t kStrideFrames = 12;
    const std::int32_t t_start = (tile_idx_ > 0U) ? 1 : 0;
    const std::int32_t t_eff = std::max<std::int32_t>(0, raw_tile_frames - t_start);
    const std::size_t frame_f32 = 3U * hw_;
    std::vector<float> cur_tchw(static_cast<std::size_t>(t_eff) * frame_f32);
    for (std::int32_t f = 0; f < t_eff; ++f) {
        const auto src_f = static_cast<std::size_t>(f + t_start);
        for (std::size_t c = 0; c < 3U; ++c) {
            const float* src_plane =
                tile_ncthw + (c * static_cast<std::size_t>(raw_tile_frames) + src_f) * hw_;
            float* dst_plane = cur_tchw.data() + (static_cast<std::size_t>(f) * 3U + c) * hw_;
            std::copy(src_plane, src_plane + hw_, dst_plane);
        }
    }

    if (tile_idx_ > 0U) {
        const std::int32_t extent = std::min({prev_eff_frames_, t_eff, kBlendFrames});
        for (std::int32_t x = 0; x < extent; ++x) {
            const float wa = 1.0F - static_cast<float>(x) / static_cast<float>(extent);
            const float wb = static_cast<float>(x) / static_cast<float>(extent);
            const float* a_f = prev_tail_.data() +
                               static_cast<std::size_t>(prev_eff_frames_ - extent + x) * frame_f32;
            float* b_f = cur_tchw.data() + static_cast<std::size_t>(x) * frame_f32;
            for (std::size_t k = 0; k < frame_f32; ++k)
                b_f[k] = a_f[k] * wa + b_f[k] * wb;
        }
    }

    const std::int32_t keep =
        std::min(t_eff, (tile_idx_ == 0U) ? (kStrideFrames + 1) : kStrideFrames);
    for (std::int32_t f = 0; f < keep && emitted_ < num_frames_; ++f, ++emitted_)
        write_frame_chw_to_thwc(cur_tchw.data() + static_cast<std::size_t>(f) * frame_f32,
                                emitted_);

    prev_eff_frames_ = std::min(t_eff, kBlendFrames);
    prev_tail_.assign(cur_tchw.data() +
                          static_cast<std::size_t>(t_eff - prev_eff_frames_) * frame_f32,
                      cur_tchw.data() + static_cast<std::size_t>(t_eff) * frame_f32);
    ++tile_idx_;
}

std::vector<float> VaeTemporalTileAssembler::finish() {
    if (emitted_ != num_frames_)
        throw std::runtime_error("Assembled VAE tiles did not cover all requested frames");
    prev_tail_.clear();
    prev_tail_.shrink_to_fit();
    return std::move(thwc_);
}

std::vector<float> assemble_decoded_video_tiles(const std::vector<std::vector<float>>& tiles_ncthw,
                                                const std::vector<std::int32_t>& tile_out_frames,
                                                std::int32_t num_frames, std::int32_t height,
                                                std::int32_t width) {
    if (tiles_ncthw.empty() || tiles_ncthw.size() != tile_out_frames.size())
        throw std::invalid_argument("Invalid VAE tile vectors");
    VaeTemporalTileAssembler assembler(num_frames, height, width, tiles_ncthw.size() > 1U);
    for (std::size_t i = 0; i < tiles_ncthw.size(); ++i)
        assembler.add_tile(tiles_ncthw[i].data(), tiles_ncthw[i].size(), tile_out_frames[i]);
    return assembler.finish();
}

#ifdef TRTMC_KANDINSKY6_ENABLE_PNG_IO
RgbImageU8 read_rgb_image_file(const std::string& path) {
    int flags = O_RDONLY | O_NONBLOCK;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    const int fd = ::open(path.c_str(), flags);
    if (fd < 0)
        throw std::runtime_error("Failed to open regular image file: " + path);
    struct FdGuard {
        int fd;
        ~FdGuard() noexcept {
            if (fd >= 0)
                (void)::close(fd);
        }
    } guard{fd};
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode))
        throw std::invalid_argument("Image path is not a regular file: " + path);
    if (st.st_size <= 0 || static_cast<std::uint64_t>(st.st_size) > kMaxImageFileBytes)
        throw std::invalid_argument("Image file is empty or exceeds 64 MiB: " + path);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(st.st_size));
    std::size_t done = 0;
    while (done < bytes.size()) {
        const ssize_t n = ::read(fd, bytes.data() + done, bytes.size() - done);
        if (n <= 0)
            throw std::runtime_error("Failed to read image file: " + path);
        done += static_cast<std::size_t>(n);
    }
    std::uint8_t extra = 0;
    if (::read(fd, &extra, 1) != 0)
        throw std::runtime_error("Image file grew during read: " + path);

    if (bytes.size() >= 8 && bytes[0] == 137 && bytes[1] == 80 && bytes[2] == 78 && bytes[3] == 71)
        return decode_png(bytes);

    // Binary P6 PPM fallback (`P6 <width> <height> 255\n<RGB>`).
    if (bytes.size() >= 11 && bytes[0] == 'P' && bytes[1] == '6') {
        std::size_t p = 2;
        auto skip_ws_comments = [&]() {
            while (p < bytes.size()) {
                if (bytes[p] == '#') {
                    while (p < bytes.size() && bytes[p] != '\n')
                        ++p;
                } else if (bytes[p] == ' ' || bytes[p] == '\t' || bytes[p] == '\r' ||
                           bytes[p] == '\n') {
                    ++p;
                } else {
                    break;
                }
            }
        };
        auto next_u32 = [&]() -> std::uint32_t {
            skip_ws_comments();
            if (p >= bytes.size() || bytes[p] < '0' || bytes[p] > '9')
                throw std::invalid_argument("Malformed PPM header");
            std::uint64_t val = 0;
            while (p < bytes.size() && bytes[p] >= '0' && bytes[p] <= '9') {
                val = val * 10ULL + static_cast<std::uint64_t>(bytes[p++] - '0');
                if (val > 8192ULL)
                    throw std::invalid_argument("PPM dimension exceeds 8192");
            }
            return static_cast<std::uint32_t>(val);
        };
        const std::uint32_t w = next_u32();
        const std::uint32_t h = next_u32();
        const std::uint32_t maxv = next_u32();
        if (w == 0 || h == 0 || maxv != 255 || p >= bytes.size() ||
            !(bytes[p] == ' ' || bytes[p] == '\n' || bytes[p] == '\r' || bytes[p] == '\t')) {
            throw std::invalid_argument("Invalid P6 PPM header");
        }
        ++p;
        const std::size_t need = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3U;
        if (bytes.size() - p < need)
            throw std::invalid_argument("Truncated P6 PPM pixel payload");
        RgbImageU8 img;
        img.width = w;
        img.height = h;
        img.pixels.assign(bytes.begin() + static_cast<std::ptrdiff_t>(p),
                          bytes.begin() + static_cast<std::ptrdiff_t>(p + need));
        return img;
    }

    throw std::invalid_argument("Unsupported image file format (expected 8-bit PNG or P6 PPM): " +
                                path);
}

RgbImageU8 decode_rgb_png_bytes(const std::vector<std::uint8_t>& bytes) {
    return decode_png(bytes);
}

std::vector<std::uint8_t> encode_rgb_png_bytes(const float* rgb_f32, std::uint32_t height,
                                               std::uint32_t width) {
    if (rgb_f32 == nullptr || height == 0 || width == 0)
        throw std::invalid_argument("encode_rgb_png_bytes received empty image");
    const std::size_t row_bytes = static_cast<std::size_t>(width) * 3U;
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(height) * (1U + row_bytes), 0);
    for (std::uint32_t y = 0; y < height; ++y) {
        std::uint8_t* dst = raw.data() + static_cast<std::size_t>(y) * (1U + row_bytes);
        dst[0] = 0; // Filter None
        const float* src = rgb_f32 + static_cast<std::size_t>(y) * row_bytes;
        for (std::size_t i = 0; i < row_bytes; ++i) {
            const float clamped = std::clamp(src[i], 0.0F, 1.0F);
            dst[1U + i] = static_cast<std::uint8_t>(std::rint(clamped * 255.0F));
        }
    }

    uLongf comp_bound = compressBound(static_cast<uLong>(raw.size()));
    std::vector<std::uint8_t> comp(comp_bound);
    if (compress2(comp.data(), &comp_bound, raw.data(), static_cast<uLong>(raw.size()),
                  Z_DEFAULT_COMPRESSION) != Z_OK) {
        throw std::runtime_error("PNG zlib compression failed");
    }

    std::vector<std::uint8_t> png{137, 80, 78, 71, 13, 10, 26, 10};
    std::vector<std::uint8_t> ihdr;
    write_be32(ihdr, width);
    write_be32(ihdr, height);
    ihdr.insert(ihdr.end(), {8, 2, 0, 0, 0});
    write_png_chunk(png, "IHDR", ihdr.data(), ihdr.size());
    write_png_chunk(png, "IDAT", comp.data(), static_cast<std::size_t>(comp_bound));
    write_png_chunk(png, "IEND", nullptr, 0);
    return png;
}
#endif

} // namespace trtmc::kandinsky6
