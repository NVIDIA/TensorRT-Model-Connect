/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/longcat_image/runtime/conditioning.h"

#include "families/longcat_image/runtime/resample.h"

#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unicode/utf8.h>

namespace trtmc::longcat_image {
namespace {

constexpr int kMaxSourceSide = 8192;
constexpr int kVisionEnd = 151653;
constexpr int kImagePad = 151655;
constexpr int kTextPad = 151643;
constexpr std::array<float, 3> kMean{0.48145466F, 0.4578275F, 0.40821073F};
constexpr std::array<float, 3> kStd{0.26862954F, 0.26130258F, 0.27577711F};

int vision_side(int size) {
    const int whole = size / 56;
    const int fraction = size % 56;
    return 28 * (whole + (fraction > 28 || (fraction == 28 && whole % 2 != 0)));
}

std::vector<std::uint8_t> rgb_pixels(const internal::ImageView& source, const Geometry& geometry) {
    if (source.data == nullptr || source.height == 0 || source.width == 0 ||
        source.height > kMaxSourceSide || source.width > kMaxSourceSide || source.channels != 3)
        throw std::invalid_argument("LongCat needs one RGB image with each side in [1, 8192]");
    const auto ratio = static_cast<double>(source.width) / source.height;
    const auto reference_width = std::sqrt(1024.0 * 1024.0 * ratio);
    const auto reference_height = reference_width / ratio;
    if (std::ceil(reference_width / 16.0) * 16.0 != geometry.width ||
        std::ceil(reference_height / 16.0) * 16.0 != geometry.height)
        throw std::invalid_argument(
            "LongCat source aspect ratio does not match the bundle's image profile");
    const auto count = static_cast<std::size_t>(source.height) * source.width * 3;
    const auto* data = static_cast<const std::uint8_t*>(source.data);
    if (source.format == internal::ImageFormat::UInt8 && source.byte_size == count)
        return {data, data + count};
    if (source.format != internal::ImageFormat::Float32 ||
        source.byte_size != count * sizeof(float))
        throw std::invalid_argument("LongCat requires contiguous uint8 or float32 RGB pixels");
    std::vector<std::uint8_t> pixels(count);
    for (std::size_t i = 0; i < count; ++i) {
        float value;
        std::memcpy(&value, data + i * sizeof(float), sizeof(value));
        if (!std::isfinite(value) || value < 0.0F || value > 1.0F)
            throw std::invalid_argument("LongCat float image values must be finite and in [0, 1]");
        pixels[i] = static_cast<std::uint8_t>(std::lround(255.0F * value));
    }
    return pixels;
}

bool ascii_letter(UChar32 ch) {
    return ('a' <= ch && ch <= 'z') || ('A' <= ch && ch <= 'Z');
}

UChar32 closing_quote(UChar32 codepoint) {
    switch (codepoint) {
    case '\'':
        return '\'';
    case '"':
        return '"';
    case 0x2018:
        return 0x2019;
    case 0x201c:
        return 0x201d;
    default:
        return 0;
    }
}

struct Glyph {
    UChar32 cp;
    std::size_t offset;
};

std::vector<Glyph> glyphs(std::string_view text) {
    std::vector<Glyph> result;
    if (text.size() > 16384)
        throw std::invalid_argument("LongCat instructions must be at most 16384 UTF-8 bytes");
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    const int length = static_cast<int>(text.size());
    for (int cursor = 0; cursor < length;) {
        const int start = cursor;
        UChar32 cp;
        U8_NEXT(bytes, cursor, length, cp);
        if (cp < 0)
            throw std::invalid_argument("LongCat instruction is not valid UTF-8");
        result.push_back({cp, static_cast<std::size_t>(start)});
    }
    return result;
}

} // namespace

Geometry checked_geometry(int height, int width) {
    if (height < 512 || height > 2048 || width < 512 || width > 2048 || height % 16 != 0 ||
        width % 16 != 0 || height * width / 256 < 4096 || height * width / 256 > 4224)
        throw std::invalid_argument(
            "LongCat bundle dimensions must describe a near-megapixel profile");
    return {height, width, vision_side(height), vision_side(width)};
}

void validate_vision_dimensions(const Geometry& geometry, int height, int width) {
    if (height != geometry.vision_height || width != geometry.vision_width)
        throw std::invalid_argument("LongCat vision size disagrees with the image profile");
}

PreparedImage prepare_image(const internal::ImageView& source, const Geometry& geometry) {
    const auto rgb = rgb_pixels(source, geometry);
    const auto h = geometry.height;
    const auto w = geometry.width;
    const auto vh = geometry.vision_height;
    const auto vw = geometry.vision_width;
    const auto output = pillow_lanczos_resize_rgb(rgb, source.height, source.width, h, w);
    const auto half = pillow_lanczos_resize_rgb(output, h, w, h / 2, w / 2);
    const auto visual = torch_aa_bicubic_resize_rgb(half, h / 2, w / 2, vh, vw);

    PreparedImage result;
    const auto plane = static_cast<std::size_t>(h) * w;
    result.vae_pixels.resize(3 * plane);
    for (int c = 0; c < 3; ++c)
        for (std::size_t i = 0; i < plane; ++i)
            result.vae_pixels[c * plane + i] =
                (static_cast<float>(output[3 * i + c]) / 255.0F) * 2.0F - 1.0F;

    result.vision_patches.reserve(static_cast<std::size_t>(vh) * vw * 6);
    for (int tile_y = 0; tile_y < vh; tile_y += 28)
        for (int tile_x = 0; tile_x < vw; tile_x += 28)
            for (int patch_y : {0, 14})
                for (int patch_x : {0, 14})
                    for (int c = 0; c < 3; ++c)
                        for (int time = 0; time < 2; ++time)
                            for (int y = tile_y + patch_y; y < tile_y + patch_y + 14; ++y)
                                for (int x = tile_x + patch_x; x < tile_x + patch_x + 14; ++x) {
                                    const float pixel =
                                        static_cast<float>(visual[(y * vw + x) * 3 + c]);
                                    result.vision_patches.push_back(
                                        (pixel * (1.0F / 255.0F) - kMean[c]) / kStd[c]);
                                }
    return result;
}

void validate_instruction(std::string_view prompt) {
    (void)glyphs(prompt);
}

std::vector<std::int32_t> instruction_ids(const ITokenizer& tokenizer, std::string_view prompt) {
    const auto spans = glyphs(prompt);
    std::vector<std::int32_t> ids;
    auto append = [&](std::size_t begin, std::size_t end) {
        const auto first = begin < spans.size() ? spans[begin].offset : prompt.size();
        const auto last = end < spans.size() ? spans[end].offset : prompt.size();
        if (first == last || ids.size() == kInstructionLength)
            return;
        const auto remaining = kInstructionLength - ids.size();
        const auto chunk =
            tokenizer.encode(std::string(prompt.substr(first, last - first)), remaining);
        ids.insert(ids.end(), chunk.begin(), chunk.end());
    };
    std::vector<bool> contraction(spans.size(), false);
    for (std::size_t i = 0; i < spans.size();) {
        if (!ascii_letter(spans[i].cp)) {
            ++i;
            continue;
        }
        while (i < spans.size() && ascii_letter(spans[i].cp))
            ++i;
        if (i + 1 < spans.size() && spans[i].cp == '\'' && ascii_letter(spans[i + 1].cp)) {
            contraction[i] = true;
            i += 2;
            while (i < spans.size() && ascii_letter(spans[i].cp))
                ++i;
        }
    }

    std::size_t previous = 0;
    for (std::size_t i = 0; i < spans.size() && ids.size() < kInstructionLength; ++i) {
        const auto open = spans[i].cp;
        const auto close = closing_quote(open);
        if (close == 0 || contraction[i])
            continue;
        auto j = i + 1;
        for (; j < spans.size(); ++j)
            if ((spans[j].cp == open || spans[j].cp == close) && !contraction[j])
                break;
        if (j == spans.size() || spans[j].cp != close)
            continue;
        append(previous, i);
        for (std::size_t glyph = i; glyph <= j && ids.size() < kInstructionLength; ++glyph)
            append(glyph, glyph + 1);
        previous = j + 1;
        i = j;
    }
    append(previous, spans.size());
    return ids;
}

PromptInputs prepare_prompt(const ITokenizer& tokenizer, const Geometry& geometry,
                            const PromptTemplate& format, std::string_view prompt) {
    PromptInputs result;
    const auto instruction = instruction_ids(tokenizer, prompt);
    const int image_start = static_cast<int>(format.prefix.size());
    const int image_end = image_start + geometry.vision_tokens();
    const int valid_end = image_end + 1 + static_cast<int>(instruction.size());
    const int suffix_start = image_end + 1 + kInstructionLength;
    const int length = format.length(geometry);
    result.ids = format.prefix;
    result.ids.resize(static_cast<std::size_t>(image_end), kImagePad);
    result.ids.push_back(kVisionEnd);
    result.ids.insert(result.ids.end(), instruction.begin(), instruction.end());
    result.ids.resize(static_cast<std::size_t>(suffix_start), kTextPad);
    result.ids.insert(result.ids.end(), format.suffix.begin(), format.suffix.end());

    result.mask.assign(static_cast<std::size_t>(length) * length,
                       -std::numeric_limits<float>::infinity());
    result.cosine.resize(static_cast<std::size_t>(length) * 128);
    result.sine.resize(result.cosine.size());
    std::array<float, 64> frequency{};
    for (std::size_t i = 0; i < frequency.size(); ++i)
        frequency[i] = std::pow(1e6F, -static_cast<float>(i) / 64.0F);
    const int grid_w = geometry.vision_width / 28;
    const int grid_h = geometry.vision_height / 28;
    const int image_position_end = image_start + std::max(grid_w, grid_h);

    for (int row = 0; row < length; ++row) {
        for (int key = 0; key <= row; ++key)
            if (key < valid_end || key >= suffix_start)
                result.mask[static_cast<std::size_t>(row) * length + key] = 0.0F;

        std::array<int, 3> position{};
        if (row < image_start)
            position.fill(row);
        else if (row < image_end) {
            const int index = row - image_start;
            position = {image_start, image_start + index / grid_w, image_start + index % grid_w};
        } else if (row < valid_end)
            position.fill(image_position_end + row - image_end);
        else if (row >= suffix_start)
            position.fill(image_position_end + valid_end - image_end + row - suffix_start);
        // Qwen2.5-VL keeps masked query rows at position zero. LongCat
        // retains those rows in the sequence consumed by the denoiser.

        for (std::size_t i = 0; i < frequency.size(); ++i) {
            const auto axis = i < 16 ? 0 : i < 40 ? 1 : 2;
            const float phase = static_cast<float>(position[axis]) * frequency[i];
            const auto offset = static_cast<std::size_t>(row) * 128 + i;
            result.cosine[offset + 64] = result.cosine[offset] = std::cos(phase);
            result.sine[offset + 64] = result.sine[offset] = std::sin(phase);
        }
    }
    return result;
}

} // namespace trtmc::longcat_image
