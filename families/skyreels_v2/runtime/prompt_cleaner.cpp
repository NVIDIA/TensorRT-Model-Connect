/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/skyreels_v2/runtime/prompt_cleaner.h"

#include "families/skyreels_v2/runtime/html_entity_names.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace trtmc::skyreels_v2 {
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
    throw std::invalid_argument("SkyReels V2 prompt contains invalid UTF-8");
}

uint32_t consume_utf8_continuations(std::string_view text, std::size_t& offset, Utf8Lead lead) {
    if (offset + static_cast<std::size_t>(lead.continuation_count) > text.size())
        throw std::invalid_argument("SkyReels V2 prompt contains truncated UTF-8");
    for (int index = 0; index < lead.continuation_count; ++index) {
        const auto next = static_cast<unsigned char>(text[offset++]);
        if (!is_continuation(next))
            throw std::invalid_argument("SkyReels V2 prompt contains invalid UTF-8 continuation");
        lead.codepoint = (lead.codepoint << 6U) | (next & 0x3FU);
    }
    return lead.codepoint;
}

void require_valid_unicode_scalar(uint32_t codepoint, uint32_t minimum) {
    if (codepoint < minimum || codepoint > 0x10FFFFU ||
        (codepoint >= 0xD800U && codepoint <= 0xDFFFU)) {
        throw std::invalid_argument("SkyReels V2 prompt contains invalid UTF-8 code point");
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

uint32_t repair_character_width(uint32_t codepoint) {
    // ftfy.fix_text enables fix_character_width.  Unicode's full-width ASCII
    // block is a fixed offset from the corresponding ASCII characters.
    if (codepoint >= 0xFF01U && codepoint <= 0xFF5EU)
        return codepoint - 0xFEE0U;
    if (codepoint == 0x02BCU || (codepoint >= 0x2018U && codepoint <= 0x201BU))
        return 0x0027U;
    if (codepoint >= 0x201CU && codepoint <= 0x201FU)
        return 0x0022U;
    return codepoint == 0x3000U ? 0x0020U : codepoint;
}

bool is_unicode_scalar(uint32_t value) {
    return value <= 0x10FFFFU && !(value >= 0xD800U && value <= 0xDFFFU);
}

bool parse_numeric_entity(std::string_view entity, uint32_t& value) {
    if (entity.size() < 2 || entity.front() != '#')
        return false;
    int base = 10;
    std::size_t begin = 1;
    if (begin < entity.size() && (entity[begin] == 'x' || entity[begin] == 'X')) {
        base = 16;
        ++begin;
    }
    if (begin == entity.size())
        return false;
    const char* first = entity.data() + begin;
    const char* last = entity.data() + entity.size();
    const auto result = std::from_chars(first, last, value, base);
    return result.ec == std::errc{} && result.ptr == last && is_unicode_scalar(value);
}

bool named_entity(std::string_view entity, std::string_view& replacement) {
    if (entity == "amp")
        replacement = "&";
    else if (entity == "quot")
        replacement = "\"";
    else if (entity == "apos")
        replacement = "'";
    else if (entity == "lt")
        replacement = "<";
    else if (entity == "gt")
        replacement = ">";
    else if (entity == "nbsp")
        replacement = "\xC2\xA0";
    else if (entity == "copy")
        replacement = "©";
    else if (entity == "eacute")
        replacement = "é";
    else
        return false;
    return true;
}

// HTML5 names that can be expanded even without a trailing semicolon.
// The table corresponds to the unpunctuated keys in html.entities.html5.
bool has_semicolonless_entity(std::string_view text) {
    constexpr std::string_view names[] = {
        "AElig",  "AMP",    "Aacute", "Acirc",  "Agrave", "Aring",  "Atilde", "Auml",   "COPY",
        "Ccedil", "ETH",    "Eacute", "Ecirc",  "Egrave", "Euml",   "GT",     "Iacute", "Icirc",
        "Igrave", "Iuml",   "LT",     "Ntilde", "Oacute", "Ocirc",  "Ograve", "Oslash", "Otilde",
        "Ouml",   "QUOT",   "REG",    "THORN",  "Uacute", "Ucirc",  "Ugrave", "Uuml",   "Yacute",
        "aacute", "acirc",  "acute",  "aelig",  "agrave", "amp",    "aring",  "atilde", "auml",
        "brvbar", "ccedil", "cedil",  "cent",   "copy",   "curren", "deg",    "divide", "eacute",
        "ecirc",  "egrave", "eth",    "euml",   "frac12", "frac14", "frac34", "gt",     "iacute",
        "icirc",  "iexcl",  "igrave", "iquest", "iuml",   "laquo",  "lt",     "macr",   "micro",
        "middot", "nbsp",   "not",    "ntilde", "oacute", "ocirc",  "ograve", "ordf",   "ordm",
        "oslash", "otilde", "ouml",   "para",   "plusmn", "pound",  "quot",   "raquo",  "reg",
        "sect",   "shy",    "sup1",   "sup2",   "sup3",   "szlig",  "thorn",  "times",  "uacute",
        "ucirc",  "ugrave", "uml",    "uuml",   "yacute", "yen",    "yuml",
    };
    return std::any_of(std::begin(names), std::end(names), [text](std::string_view name) {
        return text.substr(0, name.size()) == name;
    });
}

bool dropped_control(uint32_t codepoint) {
    return codepoint == 0x0BU || (codepoint >= 0x1CU && codepoint <= 0x1FU);
}

std::string html_unescape_once(std::string_view text) {
    std::string output;
    output.reserve(text.size());
    for (std::size_t index = 0; index < text.size();) {
        if (text[index] != '&') {
            output.push_back(text[index++]);
            continue;
        }
        const auto begin = index + 1;
        std::size_t end = begin;
        while (end < text.size() && end - begin < 32) {
            const char ch = text[end];
            if (!((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') ||
                  (ch >= '0' && ch <= '9') || ch == '#'))
                break;
            ++end;
        }
        if (end == begin) {
            output.push_back(text[index++]);
            continue;
        }
        if (end >= text.size() || text[end] != ';') {
            if (text[begin] == '#' || has_semicolonless_entity(text.substr(begin, end - begin)))
                throw std::invalid_argument(
                    "SkyReels V2 requires a supported HTML entity with a semicolon");
            output.push_back(text[index++]);
            continue;
        }
        const auto semicolon = end;
        const auto entity = text.substr(index + 1, semicolon - index - 1);
        uint32_t numeric = 0;
        std::string_view replacement;
        if (parse_numeric_entity(entity, numeric)) {
            if (numeric < 0x20U && !is_unicode_whitespace(numeric))
                throw std::invalid_argument(
                    "SkyReels V2 does not support control-character entities");
            if (numeric >= 0x7FU && numeric <= 0x9FU)
                throw std::invalid_argument(
                    "SkyReels V2 does not support legacy control-character entities");
            if (!dropped_control(numeric))
                append_utf8(output, numeric);
        } else if (named_entity(entity, replacement)) {
            output.append(replacement);
        } else if (entity.front() == '#' || has_semicolonless_entity(entity) ||
                   std::binary_search(std::begin(kHtmlEntityNames), std::end(kHtmlEntityNames),
                                      entity)) {
            throw std::invalid_argument("SkyReels V2 received an unsupported HTML entity");
        } else {
            output.push_back(text[index++]);
            continue;
        }
        index = semicolon + 1;
    }
    return output;
}

std::string width_repair(std::string_view text) {
    std::string output;
    output.reserve(text.size());
    for (std::size_t offset = 0; offset < text.size();) {
        const auto codepoint = decode_utf8(text, offset);
        if (!dropped_control(codepoint))
            append_utf8(output, repair_character_width(codepoint));
    }
    return output;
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
        const bool printable_ascii = codepoint >= 0x21U && codepoint <= 0x7EU;
        const bool latin = codepoint >= 0xA1U && codepoint <= 0xFFU && codepoint != 0xADU &&
                           codepoint != 0xC2U && codepoint != 0xC3U && codepoint != 0xE2U &&
                           codepoint != 0xF0U;
        const bool cjk = (codepoint >= 0x4E00U && codepoint <= 0x9FFFU) ||
                         (codepoint >= 0x3001U && codepoint <= 0x301FU);
        const bool replacement = codepoint == 0xFFFDU;
        if (!(printable_ascii || latin || cjk || replacement))
            throw std::invalid_argument(
                "SkyReels V2 prompt requires unsupported Unicode normalization");
        append_utf8(output, codepoint);
        pending_space = false;
        has_output = true;
    }
    return output;
}

} // namespace

std::string clean_t5_prompt(std::string_view text) {
    // ftfy's automatic HTML repair stops at the first line containing
    // a literal angle bracket and remains off for subsequent lines.
    bool repair_html = true;
    std::string cleaned;
    for (std::size_t start = 0; start < text.size();) {
        const auto end = text.find('\n', start);
        auto line = std::string(text.substr(start, end == text.npos ? text.npos : end - start));
        repair_html = repair_html && line.find('<') == std::string::npos;
        if (repair_html) {
            bool stable = false;
            for (int pass = 0; pass < 16; ++pass) {
                auto repaired = width_repair(html_unescape_once(line));
                if (repaired == line) {
                    stable = true;
                    break;
                }
                line = std::move(repaired);
            }
            if (!stable)
                throw std::invalid_argument("SkyReels V2 prompt exceeds the HTML repair limit");
        } else {
            line = width_repair(line);
        }
        cleaned.append(line);
        if (end == text.npos)
            break;
        cleaned.push_back('\n');
        start = end + 1;
    }
    cleaned = html_unescape_once(cleaned);
    cleaned = html_unescape_once(cleaned);
    return collapse_whitespace(cleaned);
}

} // namespace trtmc::skyreels_v2
