/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/anyflow/runtime/prompt_cleaner.h"

#include "families/anyflow/runtime/json.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/stringpiece.h>
#include <unicode/unistr.h>
#include <unordered_map>
#include <utility>

namespace trtmc::anyflow {
namespace {

bool is_continuation(unsigned char value) {
    return (value & 0xC0U) == 0x80U;
}

struct Utf8Lead {
    int continuation_count;
    uint32_t codepoint;
    uint32_t minimum;
};

Utf8Lead decode_utf8_lead(unsigned char first) {
    if ((first & 0xE0U) == 0xC0U)
        return {1, first & 0x1FU, 0x80U};
    if ((first & 0xF0U) == 0xE0U)
        return {2, first & 0x0FU, 0x800U};
    if ((first & 0xF8U) == 0xF0U)
        return {3, first & 0x07U, 0x10000U};
    throw std::invalid_argument("AnyFlow prompt contains invalid UTF-8");
}

uint32_t consume_utf8_continuations(std::string_view text, std::size_t& offset, Utf8Lead lead) {
    if (offset + static_cast<std::size_t>(lead.continuation_count) > text.size())
        throw std::invalid_argument("AnyFlow prompt contains truncated UTF-8");
    for (int index = 0; index < lead.continuation_count; ++index) {
        const auto next = static_cast<unsigned char>(text[offset++]);
        if (!is_continuation(next))
            throw std::invalid_argument("AnyFlow prompt contains invalid UTF-8 continuation");
        lead.codepoint = (lead.codepoint << 6U) | (next & 0x3FU);
    }
    return lead.codepoint;
}

void require_valid_unicode_scalar(uint32_t codepoint, uint32_t minimum) {
    if (codepoint < minimum || codepoint > 0x10FFFFU ||
        (codepoint >= 0xD800U && codepoint <= 0xDFFFU)) {
        throw std::invalid_argument("AnyFlow prompt contains invalid UTF-8 code point");
    }
}

uint32_t decode_utf8(std::string_view text, std::size_t& offset) {
    const auto first = static_cast<unsigned char>(text[offset++]);
    if (first < 0x80U)
        return first;

    const auto lead = decode_utf8_lead(first);
    const auto codepoint = consume_utf8_continuations(text, offset, lead);
    require_valid_unicode_scalar(codepoint, lead.minimum);
    return codepoint;
}

void append_utf8(std::string& output, uint32_t codepoint) {
    if (codepoint <= 0x7FU) {
        output.push_back(static_cast<char>(codepoint));
    } else if (codepoint <= 0x7FFU) {
        output.push_back(static_cast<char>(0xC0U | (codepoint >> 6U)));
        output.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
    } else if (codepoint <= 0xFFFFU) {
        output.push_back(static_cast<char>(0xE0U | (codepoint >> 12U)));
        output.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3FU)));
        output.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
    } else {
        output.push_back(static_cast<char>(0xF0U | (codepoint >> 18U)));
        output.push_back(static_cast<char>(0x80U | ((codepoint >> 12U) & 0x3FU)));
        output.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3FU)));
        output.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
    }
}

inline constexpr std::array<uint32_t, 29> kUnicodeWhitespace = {
    0x0009U, 0x000AU, 0x000BU, 0x000CU, 0x000DU, 0x001CU, 0x001DU, 0x001EU, 0x001FU, 0x0020U,
    0x0085U, 0x00A0U, 0x1680U, 0x2000U, 0x2001U, 0x2002U, 0x2003U, 0x2004U, 0x2005U, 0x2006U,
    0x2007U, 0x2008U, 0x2009U, 0x200AU, 0x2028U, 0x2029U, 0x202FU, 0x205FU, 0x3000U,
};

bool is_unicode_whitespace(uint32_t codepoint) {
    return std::binary_search(kUnicodeWhitespace.begin(), kUnicodeWhitespace.end(), codepoint);
}

std::string collapse_whitespace(std::string_view text) {
    std::string output;
    output.reserve(text.size());
    bool pending_space = false;
    bool has_output = false;
    for (std::size_t offset = 0; offset < text.size();) {
        const uint32_t codepoint = decode_utf8(text, offset);
        if (is_unicode_whitespace(codepoint)) {
            pending_space = has_output;
            continue;
        }
        if (pending_space)
            output.push_back(' ');
        append_utf8(output, codepoint);
        pending_space = false;
        has_output = true;
    }
    return output;
}

} // namespace

using EntityMap = std::unordered_map<std::string, std::string>;
namespace {

bool ascii_alnum(char value) {
    return (value >= '0' && value <= '9') || (value >= 'a' && value <= 'z') ||
           (value >= 'A' && value <= 'Z');
}

bool digit(char value, int base) {
    return (value >= '0' && value <= '9') ||
           (base == 16 && ((value >= 'a' && value <= 'f') || (value >= 'A' && value <= 'F')));
}

std::string numeric_entity(uint32_t codepoint, const std::array<std::string, 160>& controls) {
    if (codepoint < controls.size())
        return controls[codepoint];
    if (codepoint > 0x10FFFFU || (codepoint >= 0xD800U && codepoint <= 0xDFFFU))
        return "\xEF\xBF\xBD";
    if ((codepoint >= 0xFDD0U && codepoint <= 0xFDEFU) || (codepoint & 0xFFFFU) >= 0xFFFEU)
        return {};
    std::string output;
    append_utf8(output, codepoint);
    return output;
}

std::string unescape(std::string_view text, const EntityMap& entities,
                     const std::array<std::string, 160>& controls, bool ftfy) {
    std::string output;
    output.reserve(text.size());
    for (std::size_t i = 0; i < text.size();) {
        if (text[i] != '&' || i + 1 == text.size()) {
            output.push_back(text[i++]);
            continue;
        }
        std::size_t end = i + 1;
        if (text[end] == '#') {
            ++end;
            int base = 10;
            if (end < text.size() && (text[end] == 'x' || text[end] == 'X')) {
                base = 16;
                ++end;
            }
            const auto start = end;
            while (end < text.size() && digit(text[end], base))
                ++end;
            const bool semicolon = end < text.size() && text[end] == ';';
            if (end > start && (!ftfy || (semicolon && end - i - 2 <= 24))) {
                uint32_t codepoint = 0x110000U;
                const auto result =
                    std::from_chars(text.data() + start, text.data() + end, codepoint, base);
                if (result.ec == std::errc::result_out_of_range)
                    codepoint = 0x110000U;
                output += numeric_entity(codepoint, controls);
                i = end + static_cast<std::size_t>(semicolon);
                continue;
            }
        } else {
            const std::size_t limit = ftfy ? 24 : 32;
            while (end < text.size() && end - i - 1 < limit && ascii_alnum(text[end]))
                ++end;
            const bool semicolon = end < text.size() && text[end] == ';';
            end += static_cast<std::size_t>(semicolon);
            if (ftfy && semicolon) {
                if (auto entry = entities.find(std::string(text.substr(i, end - i)));
                    entry != entities.end()) {
                    output += entry->second;
                    i = end;
                    continue;
                }
            } else if (!ftfy) {
                while (end > i + 1) {
                    if (auto entry = entities.find(std::string(text.substr(i + 1, end - i - 1)));
                        entry != entities.end()) {
                        output += entry->second;
                        i = end;
                        break;
                    }
                    --end;
                }
                if (i == end)
                    continue;
            }
        }
        output.push_back(text[i++]);
    }
    return output;
}

icu::UnicodeString unicode(std::string_view text) {
    return icu::UnicodeString::fromUTF8(
        icu::StringPiece(text.data(), static_cast<int32_t>(text.size())));
}

void validate_utf8(std::string_view text) {
    for (std::size_t offset = 0; offset < text.size();)
        static_cast<void>(decode_utf8(text, offset));
}

} // namespace

struct PromptCleaner::Tables {
    EntityMap ftfy_entities;
    EntityMap html_entities;
    std::unordered_map<uint32_t, std::string> characters;
    std::array<std::string, 160> controls;
    std::unique_ptr<icu::RegexPattern> bad_text;
    std::unique_ptr<icu::RegexPattern> terminal;
};

PromptCleaner::PromptCleaner(std::string_view serialized) : tables_(std::make_unique<Tables>()) {
    if (serialized.empty() || serialized.size() > 256 * 1024 ||
        serialized.find('\0') != std::string_view::npos)
        throw std::runtime_error("Invalid AnyFlow prompt character data");
    auto json = parse_unique_json(serialized);
    tables_->ftfy_entities = json.at("ftfy_entities").get<EntityMap>();
    tables_->html_entities = json.at("html_entities").get<EntityMap>();
    const auto& controls = json.at("numeric_controls");
    if (!controls.is_array() || controls.size() != tables_->controls.size())
        throw std::runtime_error("Invalid AnyFlow numeric entity data");
    tables_->controls = controls.get<decltype(tables_->controls)>();
    const auto& characters = json.at("characters");
    if (!characters.is_object() || characters.size() > 1024)
        throw std::runtime_error("Invalid AnyFlow prompt character map");
    for (const auto& [key, value] : characters.items()) {
        uint32_t codepoint = 0;
        const auto result = std::from_chars(key.data(), key.data() + key.size(), codepoint);
        if (result.ec != std::errc{} || result.ptr != key.data() + key.size() ||
            codepoint > 0x10FFFFU || key != std::to_string(codepoint))
            throw std::runtime_error("Invalid AnyFlow prompt code point");
        tables_->characters.emplace(codepoint, value.get<std::string>());
    }
    const auto compile = [](const icu::UnicodeString& regex, uint32_t flags) {
        UErrorCode error = U_ZERO_ERROR;
        UParseError location{};
        std::unique_ptr<icu::RegexPattern> result(
            icu::RegexPattern::compile(regex, flags, location, error));
        if (U_FAILURE(error) || !result)
            throw std::runtime_error(std::string("Invalid AnyFlow prompt pattern: ") +
                                     u_errorName(error) + " at " + std::to_string(location.offset));
        return result;
    };
    tables_->bad_text = compile(unicode(json.at("encoding_badness").get<std::string>()), 0);
    tables_->terminal = compile(unicode("\x1b\\[(?:[0-9;]*)[a-zA-Z]"), 0);
}

PromptCleaner::~PromptCleaner() = default;

std::string PromptCleaner::clean(std::string_view prompt) const {
    if (prompt.size() > 16384 || prompt.find('\0') != std::string_view::npos)
        throw std::invalid_argument("AnyFlow prompt contains a NUL or exceeds 16384 bytes");
    validate_utf8(prompt);
    std::string cleaned;
    bool fix_entities = true;
    while (!prompt.empty()) {
        const auto newline = prompt.find('\n');
        const auto size = newline == std::string_view::npos ? prompt.size() : newline + 1;
        const auto segment = prompt.substr(0, size);
        // ftfy disables automatic entity decoding from the first HTML segment onward.
        fix_entities = fix_entities && segment.find('<') == std::string_view::npos;
        cleaned += clean_segment(segment, fix_entities);
        if (cleaned.size() > 65536)
            throw std::invalid_argument("AnyFlow normalized prompt exceeds 65536 bytes");
        prompt.remove_prefix(size);
    }
    const auto unescaped = unescape(cleaned, tables_->html_entities, tables_->controls, false);
    return collapse_whitespace(
        unescape(unescaped, tables_->html_entities, tables_->controls, false));
}

std::string PromptCleaner::clean_segment(std::string_view prompt, bool fix_entities) const {
    std::string text(prompt);
    UErrorCode error = U_ZERO_ERROR;
    const auto* nfc = icu::Normalizer2::getNFCInstance(error);
    if (U_FAILURE(error))
        throw std::runtime_error("Could not initialize AnyFlow Unicode normalization");
    // Each pass handles nested entities and any new Unicode boundary introduced by a fix.
    for (std::size_t pass = 0; pass <= prompt.size(); ++pass) {
        if (fix_entities)
            text = unescape(text, tables_->ftfy_entities, tables_->controls, true);
        auto value = unicode(text);
        std::unique_ptr<icu::RegexMatcher> garbage(tables_->bad_text->matcher(value, error));
        if (U_FAILURE(error) || !garbage)
            throw std::runtime_error("Could not inspect AnyFlow prompt encoding");
        garbage->setTimeLimit(100, error);
        garbage->setStackLimit(1024 * 1024, error);
        if (garbage->find(error))
            throw std::invalid_argument("AnyFlow requires text with a consistent UTF-8 encoding");
        if (U_FAILURE(error))
            throw std::invalid_argument("AnyFlow prompt encoding check exceeded its work limit");
        std::unique_ptr<icu::RegexMatcher> terminal(tables_->terminal->matcher(value, error));
        if (U_FAILURE(error) || !terminal)
            throw std::runtime_error("Could not inspect AnyFlow terminal escapes");
        value = terminal->replaceAll(icu::UnicodeString(), error);
        if (U_FAILURE(error))
            throw std::runtime_error("Could not remove AnyFlow terminal escapes");
        std::string chars;
        value.toUTF8String(chars);
        std::string fixed;
        for (std::size_t i = 0; i < chars.size();) {
            const uint32_t codepoint = decode_utf8(chars, i);
            if (auto mapped = tables_->characters.find(codepoint);
                mapped != tables_->characters.end())
                fixed += mapped->second;
            else
                append_utf8(fixed, codepoint);
        }
        icu::UnicodeString normalized;
        nfc->normalize(unicode(fixed), normalized, error);
        if (U_FAILURE(error))
            throw std::runtime_error("Could not normalize AnyFlow Unicode");
        fixed.clear();
        normalized.toUTF8String(fixed);
        if (fixed == text) {
            if (fix_entities &&
                unescape(text, tables_->ftfy_entities, tables_->controls, true) != text)
                continue;
            return text;
        }
        text = std::move(fixed);
        if (text.size() > 65536)
            throw std::invalid_argument("AnyFlow normalized prompt exceeds 65536 bytes");
    }
    throw std::invalid_argument("AnyFlow prompt normalization did not converge");
}

} // namespace trtmc::anyflow
