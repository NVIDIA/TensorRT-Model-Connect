/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pp_ocrv5_mobile_rec/runtime/recognizer.h"

#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>
#include <numeric>
#include <stdexcept>

namespace trtmc::pp_ocrv5_mobile_rec {
namespace {

struct Filter {
    std::size_t start;
    std::vector<float> weights;
};

std::vector<Filter> triangular_filters(int input, int output) {
    const float scale = static_cast<float>(input) / static_cast<float>(output);
    const float support = std::max(1.0F, scale);
    std::vector<Filter> result;
    result.reserve(output);
    for (int i = 0; i < output; ++i) {
        const float center = (i + 0.5F) * scale;
        const int first = static_cast<int>(std::max(0.0, center - support + 0.5));
        const int end = static_cast<int>(std::min(double(input), center + support + 0.5));
        Filter filter{static_cast<std::size_t>(first), {}};
        for (int j = first; j < end; ++j) {
            const float distance = static_cast<float>((j - center + 0.5) / support);
            filter.weights.push_back(std::max(0.0F, 1.0F - std::abs(distance)));
        }
        const float sum = std::accumulate(filter.weights.begin(), filter.weights.end(), 0.0F);
        for (float& weight : filter.weights)
            weight /= sum;
        result.push_back(std::move(filter));
    }
    return result;
}

std::vector<float> normalized_rgb(const internal::ImageView& image) {
    const auto count = static_cast<std::size_t>(image.height) * image.width * 3;
    std::vector<float> pixels(count);
    if (image.format == internal::ImageFormat::UInt8 && image.byte_size == count) {
        const auto* source = static_cast<const std::uint8_t*>(image.data);
        std::transform(source, source + count, pixels.begin(),
                       [](std::uint8_t pixel) { return pixel / 255.0F; });
        return pixels;
    }
    if (image.format != internal::ImageFormat::Float32 || image.byte_size != count * sizeof(float))
        throw std::invalid_argument("PP-OCRv5 mobile requires contiguous RGB input");
    const auto* source = static_cast<const float*>(image.data);
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(source[i]) || source[i] < 0 || source[i] > 1)
            throw std::invalid_argument("PP-OCRv5 mobile requires finite RGB pixels in [0, 1]");
        pixels[i] = source[i];
    }
    return pixels;
}

void resize(const std::vector<float>& rgb, std::size_t stride, const std::vector<Filter>& rows,
            const std::vector<Filter>& columns, Pixels& output) {
    const auto plane = static_cast<std::size_t>(output.width) * rows.size();
    std::vector<float> horizontal(columns.size() * 3);
    std::size_t first_row = 0;
    // Accumulate vertical taps in source order, reusing each horizontal row.
    for (std::size_t source = 0; source < rgb.size() / stride; ++source) {
        while (first_row < rows.size() &&
               source >= rows[first_row].start + rows[first_row].weights.size())
            ++first_row;
        if (first_row == rows.size())
            break;
        if (source < rows[first_row].start)
            continue;

        for (std::size_t x = 0; x < columns.size(); ++x) {
            const auto& filter = columns[x];
            const auto* line = rgb.data() + source * stride + 3 * filter.start;
            for (std::size_t c = 0; c < 3; ++c) {
                float value = 0;
                for (std::size_t tap = 0; tap < filter.weights.size(); ++tap)
                    value += line[3 * tap + c] * filter.weights[tap];
                horizontal[3 * x + c] = value;
            }
        }
        for (std::size_t y = first_row; y < rows.size() && rows[y].start <= source; ++y) {
            const auto tap = source - rows[y].start;
            const float weight = rows[y].weights[tap];
            for (std::size_t c = 0; c < 3; ++c) {
                auto* line = output.values.data() + c * plane + y * output.width;
                for (std::size_t x = 0; x < columns.size(); ++x)
                    line[x] += horizontal[3 * x + c] * weight;
            }
        }
    }
    for (std::size_t line = 0; line < 3 * rows.size(); ++line)
        for (std::size_t x = 0; x < columns.size(); ++x) {
            auto& value = output.values[line * output.width + x];
            value = 2 * value - 1;
        }
}

} // namespace

std::vector<std::string> parse_characters(Span<const char> bytes) {
    if (bytes.empty() || std::find(bytes.begin(), bytes.end(), '\0') != bytes.end())
        throw std::invalid_argument("invalid PP-OCRv5 mobile CTC vocabulary bytes");
    const auto json = nlohmann::json::parse(bytes.begin(), bytes.end());
    auto result = json.get<std::vector<std::string>>();
    if (result.size() != kClasses || result.front() != "blank" ||
        std::any_of(result.begin(), result.end(),
                    [](const std::string& character) { return character.empty(); }))
        throw std::invalid_argument("invalid PP-OCRv5 mobile CTC vocabulary");
    return result;
}

Pixels preprocess(const internal::ImageView& image) {
    const auto area = static_cast<std::uint64_t>(image.width) * image.height;
    if (image.data == nullptr || image.channels != 3 || area == 0 || area > (16U << 20))
        throw std::invalid_argument("PP-OCRv5 mobile requires a nonempty RGB image up to 16 MP");
    const auto rgb = normalized_rgb(image);
    const auto numerator = static_cast<std::int64_t>(image.width) * kHeight;
    const int resized = static_cast<int>(
        std::min<std::int64_t>(kMaxWidth, (numerator + image.height - 1) / image.height));
    const int width = std::max(resized, kPadWidth);
    const auto plane = static_cast<std::size_t>(width) * kHeight;
    Pixels result{width, resized, std::vector<float>(3 * plane)};
    const auto columns = triangular_filters(static_cast<int>(image.width), resized);
    const auto rows = triangular_filters(static_cast<int>(image.height), kHeight);
    const auto stride = static_cast<std::size_t>(image.width) * 3;
    resize(rgb, stride, rows, columns, result);
    return result;
}

TextResult collapse_ctc(Span<const float> scores, const std::vector<std::string>& characters) {
    const auto stride = characters.size();
    if (stride < 2 || scores.empty() || scores.size() % stride != 0)
        throw std::runtime_error("invalid PP-OCRv5 mobile CTC score shape");
    TextResult output;
    std::size_t previous = 0;
    for (std::size_t row = 0; row < scores.size(); row += stride) {
        std::size_t best = 0;
        for (std::size_t index = 0; index < stride; ++index) {
            const float value = scores[row + index];
            if (!std::isfinite(value))
                throw std::runtime_error("PP-OCRv5 mobile CTC score is non-finite");
            if (value > scores[row + best])
                best = index;
        }
        if (best != 0 && best != previous) {
            output.text += characters[best];
            output.token_ids.push_back(static_cast<std::int32_t>(best));
        }
        previous = best;
    }
    return output;
}

} // namespace trtmc::pp_ocrv5_mobile_rec
