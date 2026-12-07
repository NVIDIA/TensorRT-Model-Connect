/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/fuyu/runtime/input.h"

#include "families/fuyu/runtime/tokenizer.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace trtmc::fuyu {
namespace {

constexpr std::int32_t kPrecisionBits = 22;
constexpr std::int64_t kScale = std::int64_t{1} << kPrecisionBits;
constexpr std::int64_t kRounding = std::int64_t{1} << (kPrecisionBits - 1);

struct Span {
    std::int32_t first{0};
    std::vector<std::int32_t> weights;
};

std::vector<Span> plan(std::int32_t input_size, std::int32_t output_size) {
    const double scale = static_cast<double>(input_size) / output_size;
    const double filter_scale = std::max(scale, 1.0);
    const double support = filter_scale;
    const double inverse_filter_scale = 1.0 / filter_scale;
    std::vector<Span> spans(static_cast<std::size_t>(output_size));
    for (std::int32_t index = 0; index < output_size; ++index) {
        const double center = (static_cast<double>(index) + 0.5) * scale;
        const auto first =
            std::max<std::int32_t>(0, static_cast<std::int32_t>(center - support + 0.5));
        const auto end =
            std::min<std::int32_t>(input_size, static_cast<std::int32_t>(center + support + 0.5));
        if (end <= first)
            throw std::runtime_error("Fuyu resize produced an empty filter support");
        std::vector<double> floating(static_cast<std::size_t>(end - first));
        double total = 0.0;
        for (std::int32_t source = first; source < end; ++source) {
            const double weight =
                std::max(0.0, 1.0 - std::abs((source - center + 0.5) * inverse_filter_scale));
            floating[static_cast<std::size_t>(source - first)] = weight;
            total += weight;
        }
        if (!std::isfinite(total) || total == 0.0)
            throw std::runtime_error("Fuyu resize has invalid filter coefficients");
        auto& span = spans[static_cast<std::size_t>(index)];
        span.first = first;
        for (const double weight : floating) {
            const double scaled = weight / total * static_cast<double>(kScale);
            if (!std::isfinite(scaled) ||
                std::fabs(scaled) > static_cast<double>(std::numeric_limits<std::int32_t>::max()))
                throw std::runtime_error("Fuyu resize coefficient overflowed");
            span.weights.push_back(
                static_cast<std::int32_t>(scaled < 0.0 ? scaled - 0.5 : scaled + 0.5));
        }
    }
    return spans;
}

std::uint8_t apply(const std::uint8_t* source, std::int32_t stride, const Span& span) {
    std::int64_t sum = kRounding;
    for (std::size_t i = 0; i < span.weights.size(); ++i)
        sum += static_cast<std::int64_t>(
                   source[static_cast<std::ptrdiff_t>(span.first + static_cast<std::int32_t>(i)) *
                          stride]) *
               span.weights[i];
    if (sum <= 0)
        return 0;
    return static_cast<std::uint8_t>(std::min<std::int64_t>(sum >> kPrecisionBits, 255));
}

// One 8-bit pass along the width: height x width -> height x output_width.
std::vector<std::uint8_t> resize_rows(const std::uint8_t* rgb, std::int32_t height,
                                      std::int32_t width, std::int32_t output_width) {
    const auto spans = plan(width, output_width);
    std::vector<std::uint8_t> output(static_cast<std::size_t>(height) * output_width * 3U);
    for (std::int32_t y = 0; y < height; ++y)
        for (std::int32_t x = 0; x < output_width; ++x)
            for (std::int32_t c = 0; c < 3; ++c)
                output[(static_cast<std::size_t>(y) * output_width + x) * 3U + c] =
                    apply(rgb + static_cast<std::size_t>(y) * width * 3U + c, 3,
                          spans[static_cast<std::size_t>(x)]);
    return output;
}

// One 8-bit pass along the height: height x width -> output_height x width.
std::vector<std::uint8_t> resize_columns(const std::uint8_t* rgb, std::int32_t height,
                                         std::int32_t width, std::int32_t output_height) {
    const auto spans = plan(height, output_height);
    std::vector<std::uint8_t> output(static_cast<std::size_t>(output_height) * width * 3U);
    for (std::int32_t y = 0; y < output_height; ++y)
        for (std::int32_t x = 0; x < width; ++x)
            for (std::int32_t c = 0; c < 3; ++c)
                output[(static_cast<std::size_t>(y) * width + x) * 3U + c] =
                    apply(rgb + static_cast<std::size_t>(x) * 3U + c, width * 3,
                          spans[static_cast<std::size_t>(y)]);
    return output;
}

} // namespace

std::vector<std::uint8_t> resize_bilinear(const std::uint8_t* rgb, std::int32_t height,
                                          std::int32_t width, std::int32_t output_height,
                                          std::int32_t output_width) {
    if (rgb == nullptr || height <= 0 || width <= 0 || output_height <= 0 || output_width <= 0)
        throw std::invalid_argument("Fuyu resize requires non-empty images");
    // Pillow skips a pass whose size does not change, and runs the height pass
    // first when the height shrinks by more than twice as much as the width.
    // Each pass rounds to 8 bits, so the order changes the result.
    const bool need_rows = output_width != width;
    const bool need_columns = output_height != height;
    const std::int64_t shrink_height = std::int64_t{height} - output_height;
    const std::int64_t shrink_width = std::int64_t{width} - output_width;
    const bool rows_first = !(shrink_height > 0 && shrink_height > shrink_width * 2);
    if (!need_rows && !need_columns)
        return std::vector<std::uint8_t>(rgb, rgb + static_cast<std::size_t>(height) * width * 3U);
    if (!need_columns)
        return resize_rows(rgb, height, width, output_width);
    if (!need_rows)
        return resize_columns(rgb, height, width, output_height);
    if (rows_first) {
        const auto rows = resize_rows(rgb, height, width, output_width);
        return resize_columns(rows.data(), height, output_width, output_height);
    }
    const auto columns = resize_columns(rgb, height, width, output_height);
    return resize_rows(columns.data(), output_height, width, output_width);
}

ImagePatches patchify(const internal::ImageView& image, int target_height, int target_width,
                      int patch_size) {
    constexpr uint32_t kMaxInputDimension = 16384;
    if (image.data == nullptr || image.channels != 3 || image.width == 0 || image.height == 0 ||
        image.width > kMaxInputDimension || image.height > kMaxInputDimension)
        throw std::invalid_argument(
            "Fuyu requires a nonempty RGB image at most 16384 pixels per side");
    if (patch_size < 1 || target_height < patch_size || target_width < patch_size ||
        target_height > 1080 || target_width > 1920 || target_height % patch_size ||
        target_width % patch_size)
        throw std::invalid_argument("Fuyu image target is invalid");

    const auto count = size_t(image.width) * image.height * 3;
    const uint8_t* bytes = nullptr;
    std::vector<uint8_t> converted;
    if (image.format == internal::ImageFormat::UInt8 && image.byte_size == count) {
        bytes = static_cast<const uint8_t*>(image.data);
    } else if (image.format == internal::ImageFormat::Float32 &&
               image.byte_size == count * sizeof(float)) {
        const auto* pixels = static_cast<const float*>(image.data);
        converted.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const float value = pixels[i];
            if (!std::isfinite(value) || value < 0.0F || value > 1.0F)
                throw std::invalid_argument("Fuyu float pixels must be finite and in [0, 1]");
            converted[i] = uint8_t(std::lround(double(value) * 255.0));
        }
        bytes = converted.data();
    } else {
        throw std::invalid_argument("Fuyu image type or byte count does not match its shape");
    }

    auto height = int(image.height);
    auto width = int(image.width);
    std::vector<uint8_t> resized;
    if (height > target_height || width > target_width) {
        const double scale = std::min(double(target_height) / height, double(target_width) / width);
        const int new_height = int(height * scale);
        const int new_width = int(width * scale);
        if (new_height < 1 || new_width < 1)
            throw std::invalid_argument(
                "Fuyu image aspect ratio leaves an empty resized dimension");
        resized = resize_bilinear(bytes, height, width, new_height, new_width);
        height = new_height;
        width = new_width;
        bytes = resized.data();
    }

    ImagePatches result{
        (height + patch_size - 1) / patch_size, (width + patch_size - 1) / patch_size, {}};
    result.values.reserve(size_t(result.rows) * result.columns * patch_size * patch_size * 3);
    for (int row = 0; row < result.rows; ++row) {
        for (int column = 0; column < result.columns; ++column) {
            for (int y = row * patch_size; y < (row + 1) * patch_size; ++y) {
                for (int x = column * patch_size; x < (column + 1) * patch_size; ++x) {
                    for (int channel = 0; channel < 3; ++channel) {
                        const uint8_t pixel = y < height && x < width
                                                  ? bytes[(size_t(y) * width + x) * 3 + channel]
                                                  : 1;
                        const float unit = static_cast<float>(double(pixel) * (1.0 / 255.0));
                        result.values.push_back((unit - 0.5F) / 0.5F);
                    }
                }
            }
        }
    }
    return result;
}

std::vector<int32_t> prompt_ids(const Tokenizer& tokenizer, std::string_view text,
                                const ImagePatches& patches, int32_t image, int32_t newline,
                                int32_t bos, int32_t answer, size_t budget) {
    const auto image_tokens = size_t(patches.rows) * (patches.columns + 1);
    if (image_tokens + 2 > budget)
        throw std::invalid_argument("Fuyu image and generation exceed the built sequence capacity");
    const auto tokens = tokenizer.encode(text, budget - image_tokens - 2);
    std::vector<int32_t> ids;
    ids.reserve(image_tokens + tokens.size() + 2);
    for (int row = 0; row < patches.rows; ++row) {
        ids.insert(ids.end(), patches.columns, image);
        ids.push_back(newline);
    }
    ids.push_back(bos);
    ids.insert(ids.end(), tokens.begin(), tokens.end());
    ids.push_back(answer);
    return ids;
}

} // namespace trtmc::fuyu
