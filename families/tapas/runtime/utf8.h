/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace trtmc::tapas {

inline char32_t utf8_to_char32(const std::string& text, std::size_t& pos) {
    const auto lead = static_cast<unsigned char>(text[pos++]);
    if (lead < 0x80)
        return lead;
    const auto invalid = [] { throw std::invalid_argument("TAPAS input must be UTF-8"); };
    const auto width = lead < 0xE0 ? 2U : (lead < 0xF0 ? 3U : 4U);
    if (lead < 0xC2 || lead > 0xF4 || text.size() - pos < width - 1)
        invalid();
    char32_t codepoint = lead & (0x7F >> width);
    for (unsigned index = 1; index < width; ++index) {
        const auto continuation = static_cast<unsigned char>(text[pos++]);
        if ((continuation & 0xC0) != 0x80)
            invalid();
        codepoint = (codepoint << 6) | (continuation & 0x3F);
    }
    constexpr std::array<char32_t, 5> min{{0, 0, 0x80, 0x800, 0x10000}};
    if (codepoint < min[width] || codepoint > 0x10FFFF ||
        (codepoint >= 0xD800 && codepoint <= 0xDFFF))
        invalid();
    return codepoint;
}

} // namespace trtmc::tapas
