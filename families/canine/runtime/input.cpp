/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/canine/runtime/input.h"

#include <algorithm>
#include <stdexcept>

namespace trtmc::canine {
namespace {

constexpr std::int32_t kCls = 0xe000;
constexpr std::int32_t kSep = 0xe001;
constexpr std::int32_t kUnicodeMax = 0x10ffff;

std::int32_t next_codepoint(std::string_view text, std::size_t& cursor) {
    const auto first = static_cast<unsigned char>(text[cursor++]);
    if (first < 0x80)
        return first;

    std::int32_t value;
    std::int32_t minimum;
    std::size_t continuation;
    if (first >= 0xc2 && first <= 0xdf) {
        value = first & 0x1f;
        minimum = 0x80;
        continuation = 1;
    } else if (first >= 0xe0 && first <= 0xef) {
        value = first & 0x0f;
        minimum = 0x800;
        continuation = 2;
    } else if (first >= 0xf0 && first <= 0xf4) {
        value = first & 0x07;
        minimum = 0x10000;
        continuation = 3;
    } else {
        throw std::invalid_argument("CANINE text must be valid UTF-8");
    }
    if (continuation > text.size() - cursor)
        throw std::invalid_argument("CANINE text has an incomplete UTF-8 character");
    for (std::size_t i = 0; i < continuation; ++i) {
        const auto byte = static_cast<unsigned char>(text[cursor++]);
        if ((byte & 0xc0) != 0x80)
            throw std::invalid_argument("CANINE text must be valid UTF-8");
        value = (value << 6) | (byte & 0x3f);
    }
    if (value < minimum || value > kUnicodeMax || (value >= 0xd800 && value <= 0xdfff))
        throw std::invalid_argument("CANINE text has an invalid Unicode scalar");
    return value;
}

} // namespace

std::vector<std::int32_t> encode_text(std::string_view text, std::size_t capacity) {
    if (capacity < kDownsamplingRate || capacity > kMaxLength)
        throw std::invalid_argument("CANINE input capacity is invalid");
    std::vector<std::int32_t> ids{kCls};
    std::size_t cursor = 0;
    while (cursor < text.size()) {
        if (ids.size() >= capacity - 1)
            throw std::invalid_argument("CANINE text exceeds engine capacity");
        ids.push_back(next_codepoint(text, cursor));
    }
    ids.push_back(kSep);
    return ids;
}

EngineInput prepare_input(const std::vector<std::int32_t>& ids, std::size_t capacity) {
    if (capacity < kDownsamplingRate || capacity > kMaxLength || ids.empty() ||
        ids.size() > capacity)
        throw std::invalid_argument("CANINE codepoint count is outside engine capacity");
    for (const auto id : ids) {
        if (id < 0 || id > kUnicodeMax)
            throw std::invalid_argument("CANINE codepoint is out of range");
    }
    const auto length = std::max(ids.size(), kDownsamplingRate);
    EngineInput result;
    result.ids = ids;
    result.ids.resize(length, 0);
    result.mask.resize(length, 0);
    std::fill_n(result.mask.begin(), ids.size(), 1);
    const auto last = length / kDownsamplingRate - 1;
    result.molecules.reserve(length);
    for (std::size_t i = 0; i < length; ++i)
        result.molecules.push_back(
            static_cast<std::int32_t>(std::min(i / kDownsamplingRate + 1, last)));
    return result;
}

} // namespace trtmc::canine
