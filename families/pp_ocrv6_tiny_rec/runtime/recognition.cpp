/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/pp_ocrv6_tiny_rec/runtime/recognition.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <utility>

namespace trtmc::pp_ocrv6_tiny_rec {
namespace {

struct Sample {
    std::size_t low;
    std::size_t high;
    int remainder;
};

Sample sample(int out, std::uint32_t source_size, int target_size) {
    // Half-pixel sampling with an exact rational coordinate.
    const int denominator = 2 * target_size;
    const auto position =
        std::clamp((2 * out + 1) * static_cast<std::int64_t>(source_size) - target_size,
                   std::int64_t{0}, static_cast<std::int64_t>(source_size - 1) * denominator);
    const auto low = static_cast<std::size_t>(position / denominator);
    return {low, std::min(low + 1, static_cast<std::size_t>(source_size - 1)),
            static_cast<int>(position % denominator)};
}

int blend(int first, int second, int remainder, int denominator) {
    return (denominator - remainder) * first + remainder * second;
}

int round_interpolated_byte(int numerator, int denominator) {
    const int quotient = numerator / denominator;
    const int twice_remainder = 2 * (numerator % denominator);
    return quotient +
           (twice_remainder > denominator || (twice_remainder == denominator && quotient % 2 != 0)
                ? 1
                : 0);
}

int round_byte(double value) {
    const auto floor = static_cast<int>(value);
    const double fraction = value - floor;
    return floor + (fraction > 0.5 || (fraction == 0.5 && floor % 2 != 0) ? 1 : 0);
}

std::vector<std::uint8_t> quantize(const internal::ImageView& image) {
    const auto count = image.byte_size / sizeof(float);
    std::vector<std::uint8_t> result(count);
    const auto* source = static_cast<const unsigned char*>(image.data);
    for (std::size_t i = 0; i < count; ++i) {
        float value;
        std::memcpy(&value, source + i * sizeof(float), sizeof(value));
        if (!std::isfinite(value) || value < 0 || value > 1)
            throw std::invalid_argument("FP32 RGB pixels must be finite and in [0, 1]");
        result[i] = static_cast<std::uint8_t>(round_byte(static_cast<double>(value) * 255));
    }
    return result;
}

} // namespace

int resized_width(std::uint32_t height, std::uint32_t width) {
    if (height == 0 || width == 0)
        throw std::invalid_argument("PP-OCRv6 requires nonzero image dimensions");
    const auto scaled = static_cast<std::uint64_t>(width) * kHeight;
    // The published processor rounds up below the pad width and truncates
    // wider images to an integer width, capped at its maximum input width.
    if (scaled <= static_cast<std::uint64_t>(kMinWidth) * height)
        return static_cast<int>((scaled + height - 1) / height);
    return static_cast<int>(std::min(scaled / height, static_cast<std::uint64_t>(kMaxWidth)));
}

PreparedImage prepare_image(const internal::ImageView& image) {
    const int content_width = resized_width(image.height, image.width);
    const bool is_float = image.format == internal::ImageFormat::Float32;
    const std::size_t element_bytes = is_float ? sizeof(float) : sizeof(std::uint8_t);
    if ((image.format != internal::ImageFormat::UInt8 && !is_float) || image.channels != 3 ||
        image.data == nullptr ||
        image.height > std::numeric_limits<std::size_t>::max() / image.width / 3 / element_bytes ||
        image.byte_size != static_cast<std::size_t>(image.height) * image.width * 3 * element_bytes)
        throw std::invalid_argument("PP-OCRv6 requires a contiguous uint8 or FP32 RGB image");

    const auto quantized = is_float ? quantize(image) : std::vector<std::uint8_t>{};
    const auto* rgb = is_float ? quantized.data() : static_cast<const std::uint8_t*>(image.data);
    const int width = std::max(kMinWidth, content_width);
    const auto plane = static_cast<std::size_t>(width) * kHeight;
    PreparedImage prepared{width, std::vector<float>(3 * plane, 0)};
    std::vector<Sample> columns;
    columns.reserve(content_width);
    for (int x = 0; x < content_width; ++x)
        columns.push_back(sample(x, image.width, content_width));
    // At the maximum input width the final weighted sum is at most
    // 255 * (2 * 3200) * (2 * 48), which fits in a signed int.
    const int x_denominator = 2 * content_width;
    constexpr int y_denominator = 2 * kHeight;
    for (int y = 0; y < kHeight; ++y) {
        const auto row = sample(y, image.height, kHeight);
        for (int x = 0; x < content_width; ++x) {
            const auto column = columns[x];
            for (std::size_t channel = 0; channel < 3; ++channel) {
                const auto pixel = [&](std::size_t sy, std::size_t sx) {
                    return rgb[(sy * image.width + sx) * 3 + (2 - channel)];
                };
                const int top = blend(pixel(row.low, column.low), pixel(row.low, column.high),
                                      column.remainder, x_denominator);
                const int bottom = blend(pixel(row.high, column.low), pixel(row.high, column.high),
                                         column.remainder, x_denominator);
                const int value =
                    round_interpolated_byte(blend(top, bottom, row.remainder, y_denominator),
                                            x_denominator * y_denominator);
                // Center the byte before division so host FMA contraction
                // cannot move the [0, 255] endpoints outside [-1, 1].
                prepared.pixels[channel * plane + static_cast<std::size_t>(y) * width + x] =
                    static_cast<float>(2 * value - 255) / 255.0F;
            }
        }
    }
    return prepared;
}

std::vector<std::string> parse_characters(std::string_view serialized) {
    if (serialized.find('\0') != std::string_view::npos)
        throw std::invalid_argument("PP-OCRv6 character list contains a raw NUL");
    std::vector<std::string> alphabet;
    try {
        alphabet = nlohmann::json::parse(serialized).get<std::vector<std::string>>();
    } catch (const nlohmann::json::exception&) {
        throw std::invalid_argument("PP-OCRv6 bundle has an invalid CTC character list");
    }
    if (alphabet.size() != kVocabulary || alphabet.front() != "blank" ||
        std::any_of(alphabet.begin(), alphabet.end(), [](const auto& value) {
            return value.empty() || value.find('\0') != std::string::npos;
        }))
        throw std::invalid_argument("PP-OCRv6 bundle has an invalid CTC character list");
    return alphabet;
}

TextResult decode_ctc(const float* logits, int timesteps,
                      const std::vector<std::string>& alphabet) {
    if (logits == nullptr || timesteps <= 0 || alphabet.empty() || alphabet.size() > kVocabulary)
        throw std::invalid_argument("invalid PP-OCRv6 CTC tensor");
    std::vector<std::int32_t> tokens;
    std::string text;
    std::int32_t previous = 0;
    for (int time = 0; time < timesteps; ++time) {
        std::int32_t best = 0;
        float score = -std::numeric_limits<float>::infinity();
        for (std::size_t label = 0; label < alphabet.size(); ++label) {
            const float candidate = logits[label * timesteps + time];
            if (!std::isfinite(candidate))
                throw std::runtime_error("PP-OCRv6 produced nonfinite CTC logits");
            if (candidate > score) {
                best = static_cast<std::int32_t>(label);
                score = candidate;
            }
        }
        if (best != 0 && best != previous) {
            tokens.push_back(best);
            text += alphabet[best];
        }
        previous = best;
    }
    return {std::move(text), std::move(tokens)};
}

} // namespace trtmc::pp_ocrv6_tiny_rec
