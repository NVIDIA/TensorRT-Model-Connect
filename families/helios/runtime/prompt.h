/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <unicode/utf8.h>
#include <vector>

namespace trtmc::helios {

inline bool has_entity(std::string_view text, const std::vector<std::string>& names) {
    for (auto amp = text.find('&'); amp != text.npos; amp = text.find('&', amp + 1)) {
        const auto tail = text.substr(amp + 1);
        if (tail.size() >= 2 && tail.front() == '#') {
            const auto decimal = [](char value) { return value >= '0' && value <= '9'; };
            if (decimal(tail[1]))
                return true;
            if (tail.size() >= 3 && (tail[1] == 'x' || tail[1] == 'X')) {
                const char digit = tail[2];
                if (decimal(digit) || (digit >= 'a' && digit <= 'f') ||
                    (digit >= 'A' && digit <= 'F'))
                    return true;
            }
        }
        auto first = names.begin();
        for (std::size_t size = 1; size <= tail.size(); ++size) {
            const auto prefix = tail.substr(0, size);
            first = std::lower_bound(first, names.end(), prefix);
            if (first == names.end() || std::string_view(*first).substr(0, size) != prefix)
                break;
            if (first->size() == size)
                return true;
        }
    }
    return false;
}

inline int32_t skip_terminal_sequence(std::string_view text, int32_t offset) {
    const auto length = static_cast<int32_t>(text.size());
    if (offset == length || text[offset] != '[')
        return offset;
    auto end = offset + 1;
    while (end < length && ((text[end] >= '0' && text[end] <= '9') || text[end] == ';'))
        ++end;
    if (end < length &&
        ((text[end] >= 'A' && text[end] <= 'Z') || (text[end] >= 'a' && text[end] <= 'z')))
        return end + 1;
    return offset;
}

inline std::string prepare_prompt(std::string_view prompt, const std::vector<std::string>& added,
                                  const std::vector<std::string>& html_entities) {
    if (prompt.size() > static_cast<std::size_t>(std::numeric_limits<int32_t>::max()))
        throw std::invalid_argument("Helios prompt is too long");
    const auto len = static_cast<int32_t>(prompt.size());
    std::string result;
    bool space = false;
    UErrorCode status = U_ZERO_ERROR;
    const auto* width_normalizer = icu::Normalizer2::getNFKCInstance(status);
    const auto* canonical_normalizer = icu::Normalizer2::getNFCInstance(status);
    if (U_FAILURE(status))
        throw std::runtime_error("Helios Unicode normalization is unavailable");
    for (int32_t offset = 0; offset < len;) {
        const auto begin = offset;
        UChar32 character;
        U8_NEXT(prompt.data(), offset, len, character);
        if (character < 0)
            throw std::invalid_argument("Helios prompt must be valid UTF-8");
        if (character == 0x1B) {
            offset = skip_terminal_sequence(prompt, offset);
            continue;
        }
        if (character <= 0x08 || character == 0x0B || (character >= 0x0E && character <= 0x1F) ||
            character == 0x7F || (character >= 0x206A && character <= 0x206F) ||
            (character >= 0xFFF9 && character <= 0xFFFC) || character == 0xFEFF)
            continue;
        if (u_isUWhiteSpace(character)) {
            space = !result.empty();
        } else {
            if (space)
                result += ' ';
            space = false;
            if (character == 0x02BC || (character >= 0x2018 && character <= 0x201B))
                result += '\'';
            else if (character >= 0x201C && character <= 0x201F)
                result += '"';
            else if (character == 0x0149)
                result += "'n";
            else if (character == 0xFB05)
                result += "ſt";
            else if ((character >= 0xFF01 && character <= 0xFFEF) ||
                     (character >= 0xFB00 && character <= 0xFB06) ||
                     (character >= 0x0132 && character <= 0x0133) ||
                     (character >= 0x01C4 && character <= 0x01CC) ||
                     (character >= 0x01F1 && character <= 0x01F3)) {
                icu::UnicodeString normalized;
                width_normalizer->normalize(icu::UnicodeString(character), normalized, status);
                normalized.toUTF8String(result);
            } else
                result.append(prompt.substr(begin, offset - begin));
        }
    }
    icu::UnicodeString normalized;
    canonical_normalizer->normalize(icu::UnicodeString::fromUTF8(result), normalized, status);
    if (U_FAILURE(status))
        throw std::invalid_argument("Helios prompt could not be normalized");
    result.clear();
    normalized.toUTF8String(result);
    if (has_entity(result, html_entities))
        throw std::invalid_argument("Helios prompts require decoded text instead of HTML entities");
    for (const auto& special : added)
        if (result.find(special) != result.npos)
            throw std::invalid_argument("Helios prompts cannot contain tokenizer control literals");
    return result;
}
} // namespace trtmc::helios
