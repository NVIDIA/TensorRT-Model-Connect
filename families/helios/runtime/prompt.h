/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unicode/uchar.h>
#include <unicode/utf8.h>
#include <vector>

namespace trtmc::helios {

inline bool has_entity(std::string_view text) {
    constexpr std::string_view names[] = {"amp", "lt", "gt", "quot", "nbsp", "apos"};
    for (auto amp = text.find('&'); amp != text.npos; amp = text.find('&', amp + 1)) {
        const auto tail = text.substr(amp + 1);
        if (!tail.empty() && tail.front() == '#')
            return true;
        for (const auto name : names)
            if (tail.substr(0, name.size()) == name)
                return true;
        const auto limit = text.find_first_not_of(
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789", amp + 1);
        if (limit != text.npos && limit != amp + 1 && text[limit] == ';')
            return true;
    }
    return false;
}

inline std::string prepare_prompt(std::string_view prompt, const std::vector<std::string>& added) {
    if (prompt.size() > static_cast<std::size_t>(std::numeric_limits<int32_t>::max()))
        throw std::invalid_argument("Helios prompt is too long");
    if (has_entity(prompt))
        throw std::invalid_argument("Helios prompts require decoded text instead of HTML entities");
    for (const auto& special : added)
        if (prompt.find(special) != prompt.npos)
            throw std::invalid_argument("Helios prompts cannot contain tokenizer control literals");

    const auto len = static_cast<int32_t>(prompt.size());
    std::string result;
    bool space = false;
    UChar32 previous = 0;
    for (int32_t offset = 0; offset < len;) {
        const auto begin = offset;
        UChar32 character;
        U8_NEXT(prompt.data(), offset, len, character);
        if (character < 0)
            throw std::invalid_argument("Helios prompt must be valid UTF-8");
        if ((previous == 0x00C2 || previous == 0x00C3) && character >= 0x80 && character <= 0xBF)
            throw std::invalid_argument("Helios prompt has a misdecoded UTF-8 sequence");
        previous = character;
        if (u_isUWhiteSpace(character) || (character >= 0x1C && character <= 0x1F)) {
            space = !result.empty();
        } else {
            if (space)
                result += ' ';
            space = false;
            result.append(prompt.substr(begin, offset - begin));
        }
    }
    return result;
}
} // namespace trtmc::helios
