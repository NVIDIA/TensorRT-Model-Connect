/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/tapas/runtime/tokenizer.h"

#include <algorithm>
#include <array>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace trtmc::tapas {
namespace {

// ─── UTF-8 helpers ───

char32_t utf8_to_char32(const std::string& text, std::size_t& pos) {
    const auto lead = static_cast<unsigned char>(text[pos++]);
    if (lead < 0x80)
        return lead;
    const auto invalid = [] { throw std::invalid_argument("TAPAS WordPiece input must be UTF-8"); };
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

inline std::string char32_to_utf8(char32_t cp) {
    std::string r;
    if (cp <= 0x7F) {
        r.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        r.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
        r.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        r.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
        r.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        r.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        r.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
        r.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        r.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        r.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return r;
}

// ─── Unicode character classification (range-table lookup) ───

struct UnicodeRange {
    char32_t lo, hi;
};

inline bool in_ranges(char32_t cp, const UnicodeRange* ranges, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (cp >= ranges[i].lo && cp <= ranges[i].hi)
            return true;
    }
    return false;
}

inline bool is_control_char(char32_t cp) {
    if (cp == '\t' || cp == '\n' || cp == '\r')
        return false;
    return (cp <= 0x1F) || (cp >= 0x7F && cp <= 0x9F);
}

constexpr UnicodeRange kWhitespaceRanges[] = {
    {' ', ' '},       {'\t', '\r'}, // space, tab, LF, VT, FF, CR
    {0x00A0, 0x00A0}, {0x1680, 0x1680}, {0x2000, 0x200A}, {0x2028, 0x2029},
    {0x202F, 0x202F}, {0x205F, 0x205F}, {0x3000, 0x3000},
};

inline bool is_whitespace(char32_t cp) {
    return in_ranges(cp, kWhitespaceRanges,
                     sizeof(kWhitespaceRanges) / sizeof(kWhitespaceRanges[0]));
}

constexpr UnicodeRange kPunctuationRanges[] = {
    {33, 47},         {58, 64},         {91, 96},         {123, 126}, // ASCII punctuation
    {0x2000, 0x206F},                                                 // General Punctuation
    {0x3000, 0x303F},                                                 // CJK Symbols and Punctuation
    {0xFE30, 0xFE4F},                                                 // CJK Compatibility Forms
    {0xFE50, 0xFE6F},                                                 // Small Form Variants
    {0xFF00, 0xFF0F},                                                 // Fullwidth
    {0xFF1A, 0xFF20}, {0xFF3B, 0xFF40}, {0xFF5B, 0xFF65},
};

inline bool is_punctuation(char32_t cp) {
    return in_ranges(cp, kPunctuationRanges,
                     sizeof(kPunctuationRanges) / sizeof(kPunctuationRanges[0]));
}

constexpr UnicodeRange kCjkRanges[] = {
    {0x4E00, 0x9FFF},   {0x3400, 0x4DBF},   {0x20000, 0x2A6DF}, {0x2A700, 0x2B73F},
    {0x2B740, 0x2B81F}, {0x2B820, 0x2CEAF}, {0xF900, 0xFAFF},   {0x2F800, 0x2FA1F},
};

inline bool is_cjk_char(char32_t cp) {
    return in_ranges(cp, kCjkRanges, sizeof(kCjkRanges) / sizeof(kCjkRanges[0]));
}

constexpr UnicodeRange kMnRanges[] = {
    {0x0300, 0x036F}, // Combining Diacritical Marks
    {0x1AB0, 0x1AFF}, // Extended
    {0x1DC0, 0x1DFF}, // Supplement
    {0x20D0, 0x20FF}, // For Symbols
    {0xFE20, 0xFE2F}, // Combining Half Marks
};

inline bool is_mn_category(char32_t cp) {
    return in_ranges(cp, kMnRanges, sizeof(kMnRanges) / sizeof(kMnRanges[0]));
}

// Simple NFD decomposition for common accented Latin characters
inline void nfd_decompose(char32_t cp, std::vector<char32_t>& out) {
    // Pre-composed Latin letters → base + combining mark
    // This covers the most common accented characters
    struct Decomposition {
        char32_t composed;
        char32_t base;
        char32_t mark;
    };
    static const Decomposition kDecomps[] = {
        {0xC0, 'A', 0x0300}, {0xC1, 'A', 0x0301}, {0xC2, 'A', 0x0302}, {0xC3, 'A', 0x0303},
        {0xC4, 'A', 0x0308}, {0xC5, 'A', 0x030A}, {0xC7, 'C', 0x0327}, {0xC8, 'E', 0x0300},
        {0xC9, 'E', 0x0301}, {0xCA, 'E', 0x0302}, {0xCB, 'E', 0x0308}, {0xCC, 'I', 0x0300},
        {0xCD, 'I', 0x0301}, {0xCE, 'I', 0x0302}, {0xCF, 'I', 0x0308}, {0xD1, 'N', 0x0303},
        {0xD2, 'O', 0x0300}, {0xD3, 'O', 0x0301}, {0xD4, 'O', 0x0302}, {0xD5, 'O', 0x0303},
        {0xD6, 'O', 0x0308}, {0xD9, 'U', 0x0300}, {0xDA, 'U', 0x0301}, {0xDB, 'U', 0x0302},
        {0xDC, 'U', 0x0308}, {0xDD, 'Y', 0x0301}, {0xE0, 'a', 0x0300}, {0xE1, 'a', 0x0301},
        {0xE2, 'a', 0x0302}, {0xE3, 'a', 0x0303}, {0xE4, 'a', 0x0308}, {0xE5, 'a', 0x030A},
        {0xE7, 'c', 0x0327}, {0xE8, 'e', 0x0300}, {0xE9, 'e', 0x0301}, {0xEA, 'e', 0x0302},
        {0xEB, 'e', 0x0308}, {0xEC, 'i', 0x0300}, {0xED, 'i', 0x0301}, {0xEE, 'i', 0x0302},
        {0xEF, 'i', 0x0308}, {0xF1, 'n', 0x0303}, {0xF2, 'o', 0x0300}, {0xF3, 'o', 0x0301},
        {0xF4, 'o', 0x0302}, {0xF5, 'o', 0x0303}, {0xF6, 'o', 0x0308}, {0xF9, 'u', 0x0300},
        {0xFA, 'u', 0x0301}, {0xFB, 'u', 0x0302}, {0xFC, 'u', 0x0308}, {0xFD, 'y', 0x0301},
        {0xFF, 'y', 0x0308},
    };
    for (const auto& d : kDecomps) {
        if (cp == d.composed) {
            out.push_back(d.base);
            out.push_back(d.mark);
            return;
        }
    }
    out.push_back(cp);
}

// Simple ASCII lowercase (handles A-Z only; full Unicode tolower is complex)
inline char32_t to_lower(char32_t cp) {
    if (cp >= 'A' && cp <= 'Z')
        return cp + 32;
    // Latin-1 Supplement uppercase
    if (cp >= 0xC0 && cp <= 0xD6)
        return cp + 32;
    if (cp >= 0xD8 && cp <= 0xDE)
        return cp + 32;
    return cp;
}

// ─── BertNormalizer ───

std::string bert_clean_text(const std::string& text) {
    std::string result;
    size_t pos = 0;
    while (pos < text.size()) {
        char32_t cp = utf8_to_char32(text, pos);
        if (cp == 0 || cp == 0xFFFD || is_control_char(cp)) {
            if (cp == '\t' || cp == '\n' || cp == '\r') {
                result += ' ';
            }
            continue;
        }
        result += char32_to_utf8(cp);
    }
    return result;
}

std::string bert_handle_chinese(const std::string& text) {
    std::string result;
    size_t pos = 0;
    while (pos < text.size()) {
        char32_t cp = utf8_to_char32(text, pos);
        if (is_cjk_char(cp)) {
            result += ' ';
            result += char32_to_utf8(cp);
            result += ' ';
        } else {
            result += char32_to_utf8(cp);
        }
    }
    return result;
}

std::string bert_lowercase(const std::string& text) {
    std::string result;
    size_t pos = 0;
    while (pos < text.size()) {
        char32_t cp = utf8_to_char32(text, pos);
        result += char32_to_utf8(to_lower(cp));
    }
    return result;
}

std::string bert_strip_accents(const std::string& text) {
    // NFD decompose, then remove Mn category characters
    std::string result;
    size_t pos = 0;
    while (pos < text.size()) {
        char32_t cp = utf8_to_char32(text, pos);
        std::vector<char32_t> decomposed;
        nfd_decompose(cp, decomposed);
        for (char32_t dcp : decomposed) {
            if (!is_mn_category(dcp)) {
                result += char32_to_utf8(dcp);
            }
        }
    }
    return result;
}

std::string bert_normalize(const std::string& text) {
    return bert_strip_accents(bert_lowercase(bert_handle_chinese(bert_clean_text(text))));
}

std::vector<std::string> bert_pre_tokenize(const std::string& text) {
    std::vector<std::string> tokens;
    std::string current;
    size_t pos = 0;

    while (pos < text.size()) {
        size_t start = pos;
        char32_t cp = utf8_to_char32(text, pos);

        if (is_whitespace(cp)) {
            if (!current.empty()) {
                tokens.push_back(std::move(current));
                current.clear();
            }
            continue;
        }

        if (is_punctuation(cp)) {
            if (!current.empty()) {
                tokens.push_back(std::move(current));
                current.clear();
            }
            tokens.push_back(text.substr(start, pos - start));
            continue;
        }

        current += text.substr(start, pos - start);
    }

    if (!current.empty()) {
        tokens.push_back(std::move(current));
    }

    return tokens;
}

// ─── WordPieceTokenizer ───

class WordPieceTokenizer final : public ITokenizer {
  public:
    WordPieceTokenizer(const char* data, std::size_t size, std::size_t vocab_size) {
        if (size > 2 * 1024 * 1024)
            throw std::runtime_error("TAPAS tokenizer JSON exceeds its size bound");
        const auto json = nlohmann::json::parse(data, data + size);
        const auto& model = json.at("model");
        const auto& norm = json.at("normalizer");
        if (model.at("type") != "WordPiece" || model.at("unk_token") != "[UNK]" ||
            model.at("continuing_subword_prefix") != "##" ||
            model.at("max_input_chars_per_word") != 100 || norm.at("type") != "BertNormalizer" ||
            norm.at("clean_text") != true || norm.at("handle_chinese_chars") != true ||
            norm.at("lowercase") != true || !norm.at("strip_accents").is_null() ||
            json.at("pre_tokenizer").at("type") != "BertPreTokenizer" ||
            !json.at("added_tokens").empty() || !json.at("post_processor").is_null())
            throw std::runtime_error("Unsupported TAPAS tokenizer configuration");
        const auto& vocab = model.at("vocab");
        if (!vocab.is_object() || vocab.size() != vocab_size || vocab_size > 30522)
            throw std::runtime_error("Invalid TAPAS WordPiece vocabulary size");
        std::vector<bool> used(vocab_size);
        for (const auto& [token, id] : vocab.items()) {
            if (token.empty() || !id.is_number_unsigned() || id.get<std::uint64_t>() >= vocab_size)
                throw std::runtime_error("Invalid TAPAS WordPiece entry");
            const auto token_id = id.get<std::uint32_t>();
            if (used[token_id])
                throw std::runtime_error("Duplicate TAPAS WordPiece ID");
            used[token_id] = true;
            mTokenToId.emplace(token, static_cast<std::int32_t>(token_id));
        }
        mUnkId = id_for_token("[UNK]");
        if (mUnkId < 0)
            throw std::runtime_error("Missing TAPAS WordPiece unknown token");
    }

    std::vector<std::int32_t> encode(const std::string& text) const override {
        std::vector<std::int32_t> ids;
        // BERT's tokenizer gives literal special tokens priority over punctuation splitting.
        constexpr std::array<std::string_view, 6> specials{"[PAD]", "[UNK]",  "[CLS]",
                                                           "[SEP]", "[MASK]", "[EMPTY]"};
        const auto plain = [this, &ids](const std::string& segment) {
            for (const auto& word : bert_pre_tokenize(bert_normalize(segment)))
                tokenize_word(word, ids);
        };
        std::size_t begin = 0;
        for (auto position = text.find('['); position != std::string::npos;
             position = text.find('[', position + 1)) {
            for (const auto token : specials) {
                if (text.compare(position, token.size(), token) != 0)
                    continue;
                const auto id = id_for_token(token);
                if (id < 0)
                    break;
                plain(text.substr(begin, position - begin));
                ids.push_back(id);
                begin = position + token.size();
                break;
            }
        }
        plain(text.substr(begin));
        return ids;
    }

    std::int32_t id_for_token(std::string_view token) const override {
        const auto it = mTokenToId.find(std::string(token));
        return it == mTokenToId.end() ? -1 : it->second;
    }

  private:
    void tokenize_word(const std::string& word, std::vector<int32_t>& ids) const {
        if (word.empty())
            return;

        // Count UTF-8 codepoints for max_input_chars_per_word check
        size_t char_count = 0;
        {
            size_t p = 0;
            while (p < word.size()) {
                utf8_to_char32(word, p);
                ++char_count;
            }
        }
        if (static_cast<int32_t>(char_count) > 100) {
            ids.push_back(mUnkId);
            return;
        }

        std::vector<int32_t> sub_ids;
        size_t start = 0;

        while (start < word.size()) {
            size_t end = word.size();
            bool found = false;

            while (end > start) {
                std::string substr = word.substr(start, end - start);
                if (start > 0)
                    substr = "##" + substr;

                auto it = mTokenToId.find(substr);
                if (it != mTokenToId.end()) {
                    sub_ids.push_back(it->second);
                    found = true;
                    start = end;
                    break;
                }

                // Shrink by one UTF-8 codepoint from the end
                end = shrink_utf8(word, start, end);
            }

            if (!found) {
                ids.push_back(mUnkId);
                return;
            }
        }

        ids.insert(ids.end(), sub_ids.begin(), sub_ids.end());
    }

    // Shrink end position by one UTF-8 codepoint
    static size_t shrink_utf8(const std::string& s, size_t start, size_t end) {
        if (end <= start)
            return start;
        // Walk backwards to find the start of the last codepoint
        size_t pos = end - 1;
        while (pos > start && (static_cast<unsigned char>(s[pos]) & 0xC0) == 0x80) {
            --pos;
        }
        return pos;
    }

    std::unordered_map<std::string, std::int32_t> mTokenToId;
    std::int32_t mUnkId = -1;
};

} // namespace

std::unique_ptr<ITokenizer> CreateWordPieceTokenizer(const char* data, std::size_t size,
                                                     std::size_t vocab_size) {
    return std::make_unique<WordPieceTokenizer>(data, size, vocab_size);
}

} // namespace trtmc::tapas
