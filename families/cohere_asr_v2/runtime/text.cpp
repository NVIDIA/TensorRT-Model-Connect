/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/cohere_asr_v2/runtime/text.h"

#include <cctype>
#include <cstddef>
#include <stdexcept>

namespace trtmc::cohere_asr_v2 {
namespace {

bool parse_byte_piece(std::string_view piece, std::uint8_t& out) {
    if (piece.size() != 6 || piece[0] != '<' || piece[1] != '0' || piece[2] != 'x' ||
        piece[5] != '>')
        return false;
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9')
            return c - '0';
        if (c >= 'A' && c <= 'F')
            return 10 + (c - 'A');
        if (c >= 'a' && c <= 'f')
            return 10 + (c - 'a');
        return -1;
    };
    const int hi = hex(piece[3]);
    const int lo = hex(piece[4]);
    if (hi < 0 || lo < 0)
        return false;
    out = static_cast<std::uint8_t>((hi << 4) | lo);
    return true;
}

bool is_valid_utf8(const std::vector<std::uint8_t>& bytes) {
    for (std::size_t i = 0; i < bytes.size();) {
        const auto lead = bytes[i];
        if (lead < 0x80) {
            ++i;
            continue;
        }
        const std::size_t width = (lead >= 0xC2 && lead <= 0xDF)   ? 2
                                  : (lead >= 0xE0 && lead <= 0xEF) ? 3
                                  : (lead >= 0xF0 && lead <= 0xF4) ? 4
                                                                   : 0;
        if (width == 0 || i + width > bytes.size())
            return false;
        for (std::size_t j = 1; j < width; ++j) {
            const auto b = bytes[i + j];
            if (b < 0x80 || b > 0xBF ||
                (j == 1 && ((lead == 0xE0 && b < 0xA0) || (lead == 0xED && b > 0x9F) ||
                            (lead == 0xF0 && b < 0x90) || (lead == 0xF4 && b > 0x8F))))
                return false;
        }
        i += width;
    }
    return true;
}

void flush_utf8_bytes(const std::vector<std::uint8_t>& bytes, std::string& out) {
    if (is_valid_utf8(bytes)) {
        out.append(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        return;
    }
    for (std::size_t i = 0; i < bytes.size(); ++i)
        out += "\xEF\xBF\xBD";
}

std::string trim_ascii_spaces(std::string_view text) {
    std::size_t start = 0;
    while (start < text.size() && std::isspace(static_cast<unsigned char>(text[start])) != 0)
        ++start;
    std::size_t end = text.size();
    while (end > start && std::isspace(static_cast<unsigned char>(text[end - 1])) != 0)
        --end;
    return std::string(text.substr(start, end - start));
}

std::string rtrim_ascii_spaces(std::string_view text) {
    std::size_t end = text.size();
    while (end > 0 && std::isspace(static_cast<unsigned char>(text[end - 1])) != 0)
        --end;
    return std::string(text.substr(0, end));
}

bool is_cjk_or_kana(std::uint32_t cp) {
    // Match Unicode letter codepoints in CJK Unified Ideographs, Compatibility Ideographs,
    // Hiragana, and Katakana (excluding punctuation/symbol marks such as U+3099..U+309C,
    // U+30A0, and U+30FB).
    return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
           (cp >= 0x20000 && cp <= 0x2A6DF) || (cp >= 0x2A700 && cp <= 0x2B73F) ||
           (cp >= 0x2B740 && cp <= 0x2B81F) || (cp >= 0x2B820 && cp <= 0x2CEAF) ||
           (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x2F800 && cp <= 0x2FA1F) ||
           (cp >= 0x3041 && cp <= 0x3096) || (cp >= 0x309D && cp <= 0x309F) ||
           (cp >= 0x30A1 && cp <= 0x30FA) || (cp >= 0x30FC && cp <= 0x30FF) ||
           (cp >= 0x31F0 && cp <= 0x31FF) || (cp >= 0xFF66 && cp <= 0xFF9F);
}

bool is_letter_approx(std::uint32_t cp) {
    if (cp < 0x80)
        return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    if (is_cjk_or_kana(cp))
        return true;
    // Unicode letter blocks for the 14 supported languages, excluding math/punctuation codepoints
    // such as U+00D7 ('×'), U+00F7 ('÷'), and Greek punctuation/tonos marks.
    if ((cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00F6) ||
        (cp >= 0x00F8 && cp <= 0x024F))
        return true;
    if ((cp >= 0x0370 && cp <= 0x0373) || (cp >= 0x0376 && cp <= 0x0377) ||
        (cp >= 0x037B && cp <= 0x037D) || cp == 0x037F || cp == 0x0386 ||
        (cp >= 0x0388 && cp <= 0x038A) || cp == 0x038C || (cp >= 0x038E && cp <= 0x03A1) ||
        (cp >= 0x03A3 && cp <= 0x03FF))
        return true;
    if ((cp >= 0x0400 && cp <= 0x0481) || (cp >= 0x048A && cp <= 0x052F))
        return true;
    if ((cp >= 0x0620 && cp <= 0x064A) || (cp >= 0x066E && cp <= 0x066F) ||
        (cp >= 0x0671 && cp <= 0x06D3) || cp == 0x06D5 || (cp >= 0x06EE && cp <= 0x06EF) ||
        (cp >= 0x06FA && cp <= 0x06FC) || cp == 0x06FF)
        return true;
    return (cp >= 0x1E00 && cp <= 0x1EFF) || (cp >= 0x1100 && cp <= 0x11FF) ||
           (cp >= 0x3131 && cp <= 0x318E) || (cp >= 0xA960 && cp <= 0xA97F) ||
           (cp >= 0xAC00 && cp <= 0xD7A3) || (cp >= 0xD7B0 && cp <= 0xD7C6) ||
           (cp >= 0xD7CB && cp <= 0xD7FB) || (cp >= 0xFFA1 && cp <= 0xFFDC);
}

bool mostly_cjk_or_kana(std::string_view text) {
    std::size_t letters = 0;
    std::size_t cjk = 0;
    for (std::size_t i = 0; i < text.size();) {
        const auto lead = static_cast<std::uint8_t>(text[i]);
        std::uint32_t cp = 0;
        std::size_t width = 1;
        if (lead < 0x80) {
            cp = lead;
        } else if ((lead & 0xE0) == 0xC0 && i + 1 < text.size()) {
            cp = ((lead & 0x1FU) << 6) | (static_cast<std::uint8_t>(text[i + 1]) & 0x3FU);
            width = 2;
        } else if ((lead & 0xF0) == 0xE0 && i + 2 < text.size()) {
            cp = ((lead & 0x0FU) << 12) | ((static_cast<std::uint8_t>(text[i + 1]) & 0x3FU) << 6) |
                 (static_cast<std::uint8_t>(text[i + 2]) & 0x3FU);
            width = 3;
        } else if ((lead & 0xF8) == 0xF0 && i + 3 < text.size()) {
            cp = ((lead & 0x07U) << 18) | ((static_cast<std::uint8_t>(text[i + 1]) & 0x3FU) << 12) |
                 ((static_cast<std::uint8_t>(text[i + 2]) & 0x3FU) << 6) |
                 (static_cast<std::uint8_t>(text[i + 3]) & 0x3FU);
            width = 4;
        }
        i += width;
        if (is_letter_approx(cp)) {
            ++letters;
            if (is_cjk_or_kana(cp))
                ++cjk;
        }
    }
    return 2 * cjk > letters;
}

} // namespace

std::vector<std::int32_t> build_prompt_ids(const PromptIds& prompt_ids,
                                           std::optional<std::string_view> source_language,
                                           std::string_view transcript_mode) {
    std::int32_t mode_id = 0;
    if (transcript_mode == "verbatim") {
        mode_id = prompt_ids.verbatim_id;
    } else if (transcript_mode == "clean") {
        mode_id = prompt_ids.clean_id;
    } else {
        throw std::invalid_argument("cohere_asr_v2: transcript_mode must be 'verbatim' or 'clean'");
    }

    std::int32_t lang_id = prompt_ids.unklang_id;
    if (source_language.has_value()) {
        const auto it = prompt_ids.language_ids.find(std::string(*source_language));
        if (it == prompt_ids.language_ids.end())
            throw std::invalid_argument("cohere_asr_v2: unsupported source_language '" +
                                        std::string(*source_language) + "'");
        lang_id = it->second;
    }

    return {
        prompt_ids.decoder_start_id,
        prompt_ids.start_of_context_id,
        prompt_ids.start_of_transcript_id,
        prompt_ids.pnc_id,
        mode_id,
        lang_id,
    };
}

std::string decode_pieces(const std::vector<std::int32_t>& ids, const RuntimeConfig& cfg) {
    static constexpr std::string_view kSpSpace = "\xE2\x96\x81"; // U+2581
    std::string out;
    std::vector<std::uint8_t> pending_bytes;

    for (const auto id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= cfg.pieces.size())
            throw std::invalid_argument("cohere_asr_v2: invalid decoder piece id");
        if (cfg.special_ids.count(id) != 0)
            continue;

        const std::string_view piece = cfg.pieces[static_cast<std::size_t>(id)];
        std::uint8_t raw_byte = 0;
        if (parse_byte_piece(piece, raw_byte)) {
            pending_bytes.push_back(raw_byte);
            continue;
        }

        if (!pending_bytes.empty()) {
            flush_utf8_bytes(pending_bytes, out);
            pending_bytes.clear();
        }

        std::size_t pos = 0;
        while (pos < piece.size()) {
            if (pos + kSpSpace.size() <= piece.size() &&
                piece.substr(pos, kSpSpace.size()) == kSpSpace) {
                out.push_back(' ');
                pos += kSpSpace.size();
            } else {
                out.push_back(piece[pos]);
                ++pos;
            }
        }
    }
    if (!pending_bytes.empty())
        flush_utf8_bytes(pending_bytes, out);

    if (!out.empty() && out.front() == ' ')
        out.erase(out.begin());
    return trim_ascii_spaces(out);
}

std::string reassemble_chunks(const std::vector<std::string>& chunk_texts,
                              std::optional<std::string_view> source_language) {
    if (chunk_texts.empty())
        return {};
    if (chunk_texts.size() == 1)
        return chunk_texts.front();

    std::vector<std::string_view> non_empty;
    for (const auto& t : chunk_texts) {
        if (!trim_ascii_spaces(t).empty())
            non_empty.push_back(t);
    }
    if (non_empty.empty())
        return {};

    auto join_with = [&](std::string_view sep) {
        std::string result = rtrim_ascii_spaces(non_empty[0]);
        for (std::size_t i = 1; i < non_empty.size(); ++i) {
            result.append(sep);
            result.append(trim_ascii_spaces(non_empty[i]));
        }
        return result;
    };

    const bool lang_no_space =
        source_language.has_value() && (*source_language == "ja" || *source_language == "zh");
    const std::string unspaced = join_with("");
    if (lang_no_space || (!source_language.has_value() && mostly_cjk_or_kana(unspaced)))
        return unspaced;
    return join_with(" ");
}

} // namespace trtmc::cohere_asr_v2
