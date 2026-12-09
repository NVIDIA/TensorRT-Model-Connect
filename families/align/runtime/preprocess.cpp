/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/align/runtime/preprocess.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unicode/locid.h>
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>

namespace trtmc::align {
namespace {

constexpr std::int32_t kResize = 346;
constexpr std::int64_t kScale = std::int64_t{1} << 22;
constexpr std::array<std::string_view, 5> kSpecial{"[UNK]", "[SEP]", "[PAD]", "[CLS]", "[MASK]"};

bool cjk(UChar32 cp) {
    return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
           (cp >= 0x20000 && cp <= 0x2A6DF) || (cp >= 0x2A700 && cp <= 0x2B73F) ||
           (cp >= 0x2B740 && cp <= 0x2B81F) || (cp >= 0x2B820 && cp <= 0x2CEAF) ||
           (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x2F800 && cp <= 0x2FA1F);
}

bool punctuation(UChar32 cp) {
    return (cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) || (cp >= 91 && cp <= 96) ||
           (cp >= 123 && cp <= 126) || u_ispunct(cp);
}

icu::UnicodeString normalize(std::string_view text) {
    const auto input = icu::UnicodeString::fromUTF8(
        icu::StringPiece(text.data(), static_cast<std::int32_t>(text.size())));
    icu::UnicodeString clean;
    for (std::int32_t i = 0; i < input.length();) {
        const UChar32 cp = input.char32At(i);
        i += U16_LENGTH(cp);
        const auto category = u_charType(cp);
        if (cp == '\t' || cp == '\n' || cp == '\r' || category == U_SPACE_SEPARATOR) {
            clean.append(static_cast<UChar32>(' '));
        } else if (cp != 0xFFFD && category != U_CONTROL_CHAR && category != U_FORMAT_CHAR &&
                   category != U_PRIVATE_USE_CHAR && category != U_SURROGATE &&
                   category != U_UNASSIGNED) {
            clean.append(cp);
        }
    }

    UErrorCode status = U_ZERO_ERROR;
    const auto* nfd = icu::Normalizer2::getNFDInstance(status);
    if (U_FAILURE(status))
        throw std::runtime_error("Cannot initialize ALIGN tokenizer normalization");
    icu::UnicodeString decomposed;
    nfd->normalize(clean, decomposed, status);
    if (U_FAILURE(status))
        throw std::runtime_error("Cannot normalize ALIGN input text");
    icu::UnicodeString normalized;
    for (std::int32_t i = 0; i < decomposed.length();) {
        const UChar32 cp = decomposed.char32At(i);
        i += U16_LENGTH(cp);
        if (u_charType(cp) != U_NON_SPACING_MARK) {
            normalized.append(icu::UnicodeString(cp).toLower(icu::Locale::getRoot()));
        }
    }
    return normalized;
}

struct Filter {
    std::int32_t start;
    std::vector<std::int64_t> weights;
};

// Pillow-style bilinear antialiasing with a widened triangle when shrinking.
std::array<Filter, kImageSize> filters(std::int32_t size) {
    const double scale = static_cast<double>(size) / kResize;
    const double support = std::max(1.0, scale);
    constexpr auto crop = (kResize - kImageSize) / 2;
    std::array<Filter, kImageSize> result;
    for (std::int32_t index = 0; index < kImageSize; ++index) {
        const double center = (index + crop + 0.5) * scale;
        const auto first = static_cast<std::int32_t>(std::max(0.0, center - support + 0.5));
        const auto end = static_cast<std::int32_t>(std::min<double>(size, center + support + 0.5));
        std::vector<double> weights;
        double total = 0;
        for (auto i = first; i < end; ++i) {
            const double weight = std::max(0.0, 1.0 - std::abs((i + 0.5 - center) / support));
            weights.push_back(weight);
            total += weight;
        }
        auto& filter = result[static_cast<std::size_t>(index)];
        filter.start = first;
        for (double weight : weights)
            filter.weights.push_back(std::lround(weight / total * kScale));
    }
    return result;
}

std::uint8_t resample(const std::uint8_t* input, const Filter& filter, std::size_t stride) {
    std::int64_t total = kScale / 2;
    for (std::size_t i = 0; i < filter.weights.size(); ++i)
        total += input[(static_cast<std::size_t>(filter.start) + i) * stride] * filter.weights[i];
    return static_cast<std::uint8_t>(std::min<std::int64_t>(total / kScale, 255));
}

} // namespace

WordPiece::WordPiece(std::string_view vocabulary) {
    std::int32_t next = 0;
    while (!vocabulary.empty()) {
        const auto end = vocabulary.find('\n');
        const auto token = vocabulary.substr(0, end);
        if (next == std::numeric_limits<std::int32_t>::max() || token.empty() ||
            !vocab_.emplace(std::string(token), next).second)
            throw std::invalid_argument("Invalid ALIGN vocabulary");
        ++next;
        vocabulary.remove_prefix(end == std::string_view::npos ? vocabulary.size() : end + 1);
    }
    for (auto token : kSpecial) {
        if (!vocab_.contains(std::string(token)))
            throw std::invalid_argument("ALIGN vocabulary is missing a special token");
    }
}

TextInputs WordPiece::encode(std::string_view text) const {
    if (text.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
        throw std::invalid_argument("ALIGN text is too large to normalize");
    std::vector<std::int32_t> tokens{vocab_.at("[CLS]")};

    const auto encode_piece = [&](const icu::UnicodeString& word) {
        const auto unknown = vocab_.at("[UNK]");
        if (word.countChar32() > 100) {
            tokens.push_back(unknown);
            return;
        }
        const auto start_size = tokens.size();
        for (std::int32_t start = 0; start < word.length();) {
            auto end = word.length();
            for (; end > start; end = word.moveIndex32(end, -1)) {
                std::string key = start == 0 ? "" : "##";
                word.tempSubStringBetween(start, end).toUTF8String(key);
                const auto match = vocab_.find(key);
                if (match != vocab_.end()) {
                    tokens.push_back(match->second);
                    break;
                }
            }
            if (end == start) {
                tokens.resize(start_size);
                tokens.push_back(unknown);
                break;
            }
            start = end;
        }
    };

    const auto encode_segment = [&](std::string_view segment) {
        const auto normalized = normalize(segment);
        std::int32_t begin = 0;
        for (std::int32_t i = 0; i < normalized.length() && tokens.size() < kTextLength - 1;) {
            const auto cp = normalized.char32At(i);
            const auto end = i + U16_LENGTH(cp);
            const bool delimiter = u_isUWhiteSpace(cp);
            if (delimiter || punctuation(cp) || cjk(cp)) {
                if (i > begin)
                    encode_piece(normalized.tempSubStringBetween(begin, i));
                if (!delimiter && tokens.size() < kTextLength - 1)
                    encode_piece(normalized.tempSubStringBetween(i, end));
                begin = end;
            }
            i = end;
        }
        if (begin < normalized.length() && tokens.size() < kTextLength - 1)
            encode_piece(normalized.tempSubString(begin));
    };

    while (!text.empty() && tokens.size() < kTextLength - 1) {
        auto position = std::string_view::npos;
        std::string_view marker;
        for (auto candidate : kSpecial) {
            const auto found = text.find(candidate);
            if (found < position) {
                position = found;
                marker = candidate;
            }
        }
        encode_segment(text.substr(0, position));
        if (marker.empty())
            break;
        if (tokens.size() < kTextLength - 1)
            tokens.push_back(vocab_.at(std::string(marker)));
        text.remove_prefix(position + marker.size());
    }

    if (tokens.size() > kTextLength - 1)
        tokens.resize(kTextLength - 1);
    tokens.push_back(vocab_.at("[SEP]"));
    TextInputs output;
    output.ids.fill(vocab_.at("[PAD]"));
    output.attention_bias.fill(-std::numeric_limits<float>::max());
    std::copy(tokens.begin(), tokens.end(), output.ids.begin());
    std::fill_n(output.attention_bias.begin(), tokens.size(), 0.0F);
    return output;
}

std::vector<float> prepare_pixels(std::span<const float> rgb, std::int32_t height,
                                  std::int32_t width) {
    if (height <= 0 || width <= 0 ||
        static_cast<std::size_t>(height) > std::numeric_limits<std::size_t>::max() / 3U / width ||
        rgb.size() != static_cast<std::size_t>(height) * width * 3U)
        throw std::invalid_argument("ALIGN requires a contiguous nonempty RGB image");

    const auto horizontal = filters(width);
    const auto vertical = filters(height);
    constexpr std::size_t row_width = kImageSize * 3U;
    constexpr std::size_t plane = kImageSize * kImageSize;
    if (static_cast<std::size_t>(height) > std::numeric_limits<std::size_t>::max() / row_width)
        throw std::invalid_argument("ALIGN image is too tall to resize");
    std::vector<std::uint8_t> intermediate(static_cast<std::size_t>(height) * row_width);
    std::vector<std::uint8_t> row(static_cast<std::size_t>(width) * 3U);
    for (std::int32_t y = 0; y < height; ++y) {
        const auto pixels = rgb.subspan(static_cast<std::size_t>(y) * row.size(), row.size());
        std::transform(pixels.begin(), pixels.end(), row.begin(), [](float value) {
            if (!std::isfinite(value) || value < 0 || value > 1)
                throw std::invalid_argument(
                    "ALIGN requires finite RGB values between zero and one");
            return static_cast<std::uint8_t>(std::lround(static_cast<double>(value) * 255.0));
        });
        for (std::size_t x = 0; x < horizontal.size(); ++x)
            for (std::size_t c = 0; c < 3; ++c)
                intermediate[static_cast<std::size_t>(y) * row_width + 3 * x + c] =
                    resample(row.data() + c, horizontal[x], 3);
    }

    std::vector<float> output(3 * plane);
    for (std::size_t y = 0; y < vertical.size(); ++y) {
        for (std::size_t x = 0; x < horizontal.size(); ++x) {
            for (std::size_t c = 0; c < 3; ++c) {
                const auto pixel =
                    resample(intermediate.data() + 3 * x + c, vertical[y], row_width);
                const float scaled = static_cast<float>(pixel * (2.0 / 255.0));
                output[c * plane + y * kImageSize + x] = scaled - 1.0F;
            }
        }
    }
    return output;
}

float relevance(std::span<const float> image, std::span<const float> text, float temperature) {
    if (image.size() != text.size() || !std::isfinite(temperature) || temperature <= 0)
        throw std::invalid_argument("Invalid ALIGN relevance dimensions or temperature");

    double dot = 0;
    double image_square = 0;
    double text_square = 0;
    for (std::size_t i = 0; i < image.size(); ++i) {
        const double left = image[i];
        const double right = text[i];
        dot += left * right;
        image_square += left * left;
        text_square += right * right;
    }
    if (!std::isfinite(image_square) || !std::isfinite(text_square) || image_square == 0 ||
        text_square == 0)
        throw std::runtime_error("ALIGN features have a non-finite or zero norm");
    const double score = dot / (std::sqrt(image_square) * std::sqrt(text_square)) / temperature;
    if (std::abs(score) > std::numeric_limits<float>::max())
        throw std::runtime_error("ALIGN score cannot be represented as a float");
    return static_cast<float>(score);
}

} // namespace trtmc::align
