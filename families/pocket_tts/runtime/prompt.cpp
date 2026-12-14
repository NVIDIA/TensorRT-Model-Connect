/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pocket_tts/runtime/prompt.h"

#include <algorithm>
#include <stdexcept>
#include <unicode/uchar.h>
#include <unicode/unistr.h>
#include <unicode/utf8.h>
#include <utility>

namespace trtmc::pocket_tts {
namespace {

bool is_closer(UChar32 value) {
    return value == '"' || value == '\'' || value == ')' || value == ']' || value == '}' ||
           value == 0x201D || value == 0x00BB;
}

bool is_weak_punctuation(UChar32 value) {
    return value == ',' || value == ':' || value == ';' || value == '-' || value == 0x2013 ||
           value == 0x2014;
}

} // namespace

Prompt prepare_prompt(std::string_view input) {
    if (input.empty() || input.size() > 16384)
        throw std::invalid_argument("Pocket TTS requires a nonempty prompt of at most 16384 bytes");
    icu::UnicodeString normalized;
    bool start_word = true;
    const auto length = static_cast<std::int32_t>(input.size());
    for (std::int32_t offset = 0; offset < length;) {
        UChar32 value;
        U8_NEXT(input.data(), offset, length, value);
        if (value < 0 || (u_iscntrl(value) && !u_isUWhiteSpace(value)))
            throw std::invalid_argument("Pocket TTS requires valid UTF-8 text");
        if (u_isUWhiteSpace(value)) {
            start_word = true;
            continue;
        }
        if (start_word) {
            if (!normalized.isEmpty())
                normalized.append(static_cast<UChar32>(' '));
            start_word = false;
        }
        if (value == 0x2018 || value == 0x2019)
            value = '\'';
        normalized.append(normalized.isEmpty() ? u_toupper(value) : value);
    }
    if (normalized.isEmpty())
        throw std::invalid_argument("Pocket TTS requires nonempty spoken text");
    auto end = normalized.length();
    while (end > 0 && (is_closer(normalized.charAt(end - 1)) || normalized.charAt(end - 1) == ' '))
        --end;
    if (end > 0) {
        const auto last = normalized.charAt(end - 1);
        if (is_weak_punctuation(last)) {
            auto suffix_start = end;
            while (suffix_start < normalized.length() && normalized.charAt(suffix_start) == ' ')
                ++suffix_start;
            const auto suffix = normalized.tempSubString(suffix_start);
            while (end > 0 && (is_weak_punctuation(normalized.charAt(end - 1)) ||
                               normalized.charAt(end - 1) == ' '))
                --end;
            icu::UnicodeString result = normalized.tempSubStringBetween(0, end);
            result.append(static_cast<UChar32>('.')).append(suffix);
            normalized = result;
        } else if (last != '.' && last != '?' && last != '!') {
            normalized.append(static_cast<UChar32>('.'));
        }
    }
    std::string text;
    normalized.toUTF8String(text);
    const auto word_count = 1 + std::count(text.begin(), text.end(), ' ');
    return {std::move(text), word_count};
}

} // namespace trtmc::pocket_tts
