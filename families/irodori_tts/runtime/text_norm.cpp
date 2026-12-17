/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/irodori_tts/runtime/text_norm.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>
#include <vector>

namespace trtmc::irodori_tts {
namespace {

std::vector<char32_t> utf8_to_u32(std::string_view utf8) {
    const icu::UnicodeString ustr = icu::UnicodeString::fromUTF8(
        icu::StringPiece(utf8.data(), static_cast<std::int32_t>(utf8.size())));
    std::vector<char32_t> out;
    out.reserve(static_cast<std::size_t>(ustr.countChar32()));
    for (std::int32_t i = 0; i < ustr.length();) {
        const UChar32 cp = ustr.char32At(i);
        out.push_back(static_cast<char32_t>(cp));
        i += U16_LENGTH(cp);
    }
    return out;
}

std::string u32_to_utf8(const std::vector<char32_t>& cps, std::size_t begin, std::size_t end) {
    icu::UnicodeString ustr;
    for (std::size_t i = begin; i < end; ++i)
        ustr.append(static_cast<UChar32>(cps[i]));
    std::string out;
    ustr.toUTF8String(out);
    return out;
}

void replace_all(std::string& s, std::string_view from, std::string_view to) {
    if (from.empty())
        return;
    std::size_t pos = s.find(from);
    if (pos == std::string::npos)
        return;
    std::string out;
    out.reserve(s.size());
    std::size_t last = 0;
    while (pos != std::string::npos) {
        out.append(s, last, pos - last);
        out.append(to);
        last = pos + from.size();
        pos = s.find(from, last);
    }
    out.append(s, last, s.size() - last);
    s = std::move(out);
}

std::string nfkc_normalize(std::string_view utf8) {
    UErrorCode status = U_ZERO_ERROR;
    const icu::Normalizer2* norm = icu::Normalizer2::getNFKCInstance(status);
    if (U_FAILURE(status) || norm == nullptr)
        throw std::runtime_error("Irodori-TTS could not initialize ICU NFKC normalizer");
    const icu::UnicodeString src = icu::UnicodeString::fromUTF8(
        icu::StringPiece(utf8.data(), static_cast<std::int32_t>(utf8.size())));
    const icu::UnicodeString dst = norm->normalize(src, status);
    if (U_FAILURE(status))
        throw std::runtime_error("Irodori-TTS ICU NFKC normalization failed");
    std::string out;
    dst.toUTF8String(out);
    return out;
}

bool match_tag_end(std::string_view text, std::size_t pos, std::size_t& end_out) {
    const char open = text[pos];
    if (open != '[' && open != '<')
        return false;
    const char close = (open == '[') ? ']' : '>';
    for (std::size_t i = pos + 1; i < text.size(); ++i) {
        if (text[i] == open)
            return false;
        if (text[i] == close) {
            end_out = i + 1;
            return true;
        }
    }
    return false;
}

std::string apply_regex_replacements(std::string_view utf8) {
    const auto cps = utf8_to_u32(utf8);
    std::vector<char32_t> mapped;
    mapped.reserve(cps.size());
    for (const char32_t c : cps) {
        // Drop decorative symbols: ▼♀♂《》≪≫\ue63e①②③④⑤⑥ and horizontal line chars.
        if (c == 0x25BC || c == 0x2640 || c == 0x2642 || c == 0x300A || c == 0x300B ||
            c == 0x226A || c == 0x226B || c == 0xE63E || (c >= 0x2460 && c <= 0x2465) ||
            c == 0x23AF || c == 0x23E4 || c == 0x2500 || c == 0x2501) {
            continue;
        }
        // Hyphen/minus variants -> ASCII '-'.
        if (c == 0x02D7 || (c >= 0x2010 && c <= 0x2012) || c == 0x2043 || c == 0x2212) {
            mapped.push_back(U'-');
            continue;
        }
        // Em-dash variants -> U+2014 '—'.
        if (c == 0x2015 || c == 0x2E3A || c == 0x2E3B) {
            mapped.push_back(0x2014);
            continue;
        }
        // Wave dash / fullwidth tilde -> prolonged sound mark U+30FC 'ー'.
        if (c == 0xFF5E || c == 0x301C) {
            mapped.push_back(0x30FC);
            continue;
        }
        mapped.push_back(c);
    }

    // 3 or more consecutive U+2026 '…' -> two U+2026 '……' (after decorative removals).
    std::vector<char32_t> out;
    out.reserve(mapped.size());
    std::size_t i = 0;
    while (i < mapped.size()) {
        if (mapped[i] == 0x2026) {
            std::size_t j = i;
            while (j < mapped.size() && mapped[j] == 0x2026)
                ++j;
            const std::size_t count = (j - i >= 3) ? 2 : (j - i);
            for (std::size_t k = 0; k < count; ++k)
                out.push_back(0x2026);
            i = j;
            continue;
        }
        out.push_back(mapped[i]);
        ++i;
    }
    return u32_to_utf8(out, 0, out.size());
}

constexpr std::size_t kNumBracketTypes = 5;

int open_bracket_type(char32_t ch) {
    switch (ch) {
    case 0x300C: // 「
        return 0;
    case 0x300E: // 『
        return 1;
    case 0xFF08: // （
        return 2;
    case 0x3010: // 【
        return 3;
    case U'(':
        return 4;
    default:
        return -1;
    }
}

int close_bracket_type(char32_t ch) {
    switch (ch) {
    case 0x300D: // 」
        return 0;
    case 0x300F: // 』
        return 1;
    case 0xFF09: // ）
        return 2;
    case 0x3011: // 】
        return 3;
    case U')':
        return 4;
    default:
        return -1;
    }
}

} // namespace

std::string strip_annotation_tags(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    std::size_t i = 0;
    while (i < text.size()) {
        std::size_t end = 0;
        if (match_tag_end(text, i, end)) {
            i = end;
        } else {
            out.push_back(text[i]);
            ++i;
        }
    }
    return out;
}

std::string trim_whitespace(std::string_view text) {
    const auto cps = utf8_to_u32(text);
    std::size_t start = 0;
    while (start < cps.size() && u_isUWhiteSpace(static_cast<UChar32>(cps[start])))
        ++start;
    std::size_t end = cps.size();
    while (end > start && u_isUWhiteSpace(static_cast<UChar32>(cps[end - 1])))
        --end;
    return u32_to_utf8(cps, start, end);
}

std::optional<std::string> tag_dropout_text(std::string_view text) {
    std::string stripped = strip_annotation_tags(text);
    if (stripped == text || trim_whitespace(stripped).empty())
        return std::nullopt;
    return stripped;
}

namespace {

std::size_t count_outer_bracket_pairs(const std::vector<char32_t>& cps) {
    const std::size_t n = cps.size();
    std::size_t max_pairs = 0;
    while (max_pairs + 1 < n - max_pairs) {
        const int ot = open_bracket_type(cps[max_pairs]);
        const int ct = close_bracket_type(cps[n - 1 - max_pairs]);
        if (ot < 0 || ot != ct)
            break;
        ++max_pairs;
    }
    if (max_pairs == 0)
        return 0;

    // Linear-time balance check across the 5 bracket types: pair (i, n - 1 - i) encloses
    // cps[i..n - 1 - i] iff balance(t, n - i) == balance(t, i) and min_{j in [i+1..n-1-i]} bal >
    // bal[i].
    std::vector<std::array<int, kNumBracketTypes>> bal(n + 1);
    bal[0].fill(0);
    for (std::size_t j = 0; j < n; ++j) {
        bal[j + 1] = bal[j];
        if (const int ot = open_bracket_type(cps[j]); ot >= 0)
            ++bal[j + 1][static_cast<std::size_t>(ot)];
        else if (const int ct = close_bracket_type(cps[j]); ct >= 0)
            --bal[j + 1][static_cast<std::size_t>(ct)];
    }

    std::array<int, kNumBracketTypes> cur_min;
    cur_min.fill(std::numeric_limits<int>::max());
    for (std::size_t j = max_pairs; j <= n - max_pairs; ++j) {
        for (std::size_t t = 0; t < kNumBracketTypes; ++t)
            cur_min[t] = std::min(cur_min[t], bal[j][t]);
    }

    std::vector<bool> enclosing(max_pairs, false);
    for (std::size_t i = max_pairs; i-- > 0;) {
        for (std::size_t t = 0; t < kNumBracketTypes; ++t) {
            cur_min[t] = std::min(cur_min[t], bal[i + 1][t]);
            cur_min[t] = std::min(cur_min[t], bal[n - 1 - i][t]);
        }
        const auto bt = static_cast<std::size_t>(open_bracket_type(cps[i]));
        enclosing[i] = (bal[n - i][bt] == bal[i][bt]) && (cur_min[bt] > bal[i][bt]);
    }

    std::size_t stripped = 0;
    while (stripped < max_pairs && enclosing[stripped])
        ++stripped;
    return stripped;
}

std::string normalize_plain_pre_brackets(std::string work) {
    // Upstream SIMPLE_REPLACE_MAP (order preserved).
    replace_all(work, "\t", " ");
    replace_all(work, "\\[n\\]", "");
    replace_all(work, "[n]", "");
    replace_all(work, "\xE3\x80\x80", " ");            // U+3000 ideographic space
    replace_all(work, "\xEF\xBC\x9F", "?");            // U+FF1F fullwidth ?
    replace_all(work, "\xEF\xBC\x81", "!");            // U+FF01 fullwidth !
    replace_all(work, "\xE2\x99\xA5", "\xE2\x99\xA1"); // ♥ -> ♡
    replace_all(work, "\xE2\x97\x8F", "\xE2\x97\x8B"); // ● -> ○
    replace_all(work, "\xE2\x97\xAF", "\xE2\x97\x8B"); // ◯ -> ○
    replace_all(work, "\xE3\x80\x87", "\xE2\x97\x8B"); // 〇 -> ○
    return apply_regex_replacements(work);
}

std::string normalize_plain_post_brackets(std::string work) {
    work = nfkc_normalize(work);
    replace_all(work, "...", "\xE2\x80\xA6");
    replace_all(work, "..", "\xE2\x80\xA6");
    return work;
}

} // namespace

std::string strip_outer_brackets(std::string_view text) {
    const auto cps = utf8_to_u32(text);
    const std::size_t stripped = count_outer_bracket_pairs(cps);
    if (stripped == 0)
        return std::string(text);
    return u32_to_utf8(cps, stripped, cps.size() - stripped);
}

std::string normalize_text(std::string_view text, bool preserve_tags) {
    if (!preserve_tags) {
        std::string work = normalize_plain_pre_brackets(std::string(text));
        work = strip_outer_brackets(work);
        return normalize_plain_post_brackets(std::move(work));
    }

    // Split text into alternating plain-text and verbatim tag spans in a single O(N) pass.
    // Avoiding marker substitution keeps both time and temporary memory strictly O(N).
    struct Segment {
        std::string text;
        bool is_tag;
    };
    std::vector<Segment> segments;
    std::size_t i = 0;
    std::size_t plain_start = 0;
    while (i < text.size()) {
        std::size_t end = 0;
        if (match_tag_end(text, i, end)) {
            if (i > plain_start)
                segments.push_back(
                    {std::string(text.data() + plain_start, i - plain_start), false});
            segments.push_back({std::string(text.data() + i, end - i), true});
            i = end;
            plain_start = i;
        } else {
            ++i;
        }
    }
    if (plain_start < text.size())
        segments.push_back(
            {std::string(text.data() + plain_start, text.size() - plain_start), false});

    if (segments.empty())
        return {};

    for (auto& seg : segments) {
        if (!seg.is_tag)
            seg.text = normalize_plain_pre_brackets(std::move(seg.text));
    }

    // Strip matching outer brackets across the full utterance, treating each protected tag
    // as a single non-bracket sentinel codepoint so brackets cannot cross or strip tags.
    if (segments.size() == 1 && !segments[0].is_tag) {
        segments[0].text = strip_outer_brackets(segments[0].text);
    } else if (!segments.front().is_tag && !segments.back().is_tag) {
        std::vector<char32_t> front_cps = utf8_to_u32(segments.front().text);
        std::vector<char32_t> back_cps = utf8_to_u32(segments.back().text);
        if (!front_cps.empty() && !back_cps.empty() && open_bracket_type(front_cps.front()) >= 0 &&
            open_bracket_type(front_cps.front()) == close_bracket_type(back_cps.back())) {
            std::vector<char32_t> all_cps;
            all_cps.reserve(text.size());
            all_cps.insert(all_cps.end(), front_cps.begin(), front_cps.end());
            for (std::size_t s = 1; s + 1 < segments.size(); ++s) {
                if (segments[s].is_tag) {
                    all_cps.push_back(U'\0');
                } else {
                    const auto mid = utf8_to_u32(segments[s].text);
                    all_cps.insert(all_cps.end(), mid.begin(), mid.end());
                }
            }
            all_cps.insert(all_cps.end(), back_cps.begin(), back_cps.end());
            const std::size_t stripped = count_outer_bracket_pairs(all_cps);
            if (stripped > 0) {
                segments.front().text = u32_to_utf8(front_cps, stripped, front_cps.size());
                segments.back().text = u32_to_utf8(back_cps, 0, back_cps.size() - stripped);
            }
        }
    }

    std::string out;
    out.reserve(text.size());
    for (auto& seg : segments) {
        if (!seg.is_tag)
            out += normalize_plain_post_brackets(std::move(seg.text));
        else
            out += seg.text;
    }
    return out;
}

} // namespace trtmc::irodori_tts
