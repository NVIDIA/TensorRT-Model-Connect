/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/megatron_bert/runtime/tokenizer.h"
#include "families/megatron_bert/runtime/wordpiece_lowercase.h"
#include "families/megatron_bert/runtime/wordpiece_unicode.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace trtmc::megatron_bert {
namespace {

// ─── UTF-8 helpers ───

char32_t utf8_to_char32(const std::string& text, size_t& pos) {
    const auto first = static_cast<unsigned char>(text[pos]);
    if (first < 0x80) {
        ++pos;
        return first;
    }
    if (first < 0xC2 || first > 0xF4)
        throw std::invalid_argument("Invalid UTF-8 leading byte");
    const size_t length = first <= 0xDF ? 2 : (first <= 0xEF ? 3 : 4);
    if (length > text.size() - pos)
        throw std::invalid_argument("Truncated UTF-8 code point");

    char32_t point = first & (0x7F >> length);
    for (size_t index = 1; index < length; ++index) {
        const auto byte = static_cast<unsigned char>(text[pos + index]);
        if ((byte & 0xC0) != 0x80)
            throw std::invalid_argument("Invalid UTF-8 continuation byte");
        point = (point << 6) | (byte & 0x3F);
    }
    constexpr char32_t minimum[] = {0, 0, 0x80, 0x800, 0x10000};
    if (point < minimum[length] || point > 0x10FFFF || (point >= 0xD800 && point <= 0xDFFF))
        throw std::invalid_argument("Invalid UTF-8 scalar");
    pos += length;
    return point;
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

// Match the reference clean_text handling of format and private-use characters.
// Ranges verified against tokenizers 0.22.2 BertNormalizer (unicode_categories).
constexpr UnicodeRange kOtherControlRanges[] = {
    {0x00AD, 0x00AD},   {0x0600, 0x0605},   {0x061C, 0x061C},   {0x06DD, 0x06DD},
    {0x070F, 0x070F},   {0x180E, 0x180E},   {0x200B, 0x200F},   {0x202A, 0x202E},
    {0x2060, 0x2064},   {0x2066, 0x206F},   {0xE000, 0xF8FF},   {0xFEFF, 0xFEFF},
    {0xFFF9, 0xFFFB},   {0x110BD, 0x110BD}, {0x1BCA0, 0x1BCA3}, {0x1D173, 0x1D17A},
    {0xE0001, 0xE0001}, {0xE0020, 0xE007F}, {0xF0000, 0xFFFFD}, {0x100000, 0x10FFFD},
};

inline bool is_control_char(char32_t cp) {
    if (cp == '\t' || cp == '\n' || cp == '\r')
        return false;
    return (cp <= 0x1F) || (cp >= 0x7F && cp <= 0x9F) ||
           in_ranges(cp, kOtherControlRanges,
                     sizeof(kOtherControlRanges) / sizeof(kOtherControlRanges[0]));
}

constexpr UnicodeRange kWhitespaceRanges[] = {
    {' ', ' '},       {'\t', '\r'}, // space, tab, LF, VT, FF, CR
    {0x0085, 0x0085}, {0x00A0, 0x00A0}, {0x1680, 0x1680}, {0x2000, 0x200A},
    {0x2028, 0x2029}, {0x202F, 0x202F}, {0x205F, 0x205F}, {0x3000, 0x3000},
};

inline bool is_whitespace(char32_t cp) {
    return in_ranges(cp, kWhitespaceRanges,
                     sizeof(kWhitespaceRanges) / sizeof(kWhitespaceRanges[0]));
}

// Whole blocks split non-punctuation letters and symbols.
constexpr UnicodeRange kPunctuationRanges[] = {
    {0x0021, 0x002F},   {0x003A, 0x0040},   {0x005B, 0x0060},   {0x007B, 0x007E},
    {0x00A1, 0x00A1},   {0x00A7, 0x00A7},   {0x00AB, 0x00AB},   {0x00B6, 0x00B7},
    {0x00BB, 0x00BB},   {0x00BF, 0x00BF},   {0x037E, 0x037E},   {0x0387, 0x0387},
    {0x055A, 0x055F},   {0x0589, 0x058A},   {0x05BE, 0x05BE},   {0x05C0, 0x05C0},
    {0x05C3, 0x05C3},   {0x05C6, 0x05C6},   {0x05F3, 0x05F4},   {0x0609, 0x060A},
    {0x060C, 0x060D},   {0x061B, 0x061B},   {0x061E, 0x061F},   {0x066A, 0x066D},
    {0x06D4, 0x06D4},   {0x0700, 0x070D},   {0x07F7, 0x07F9},   {0x0830, 0x083E},
    {0x085E, 0x085E},   {0x0964, 0x0965},   {0x0970, 0x0970},   {0x0AF0, 0x0AF0},
    {0x0DF4, 0x0DF4},   {0x0E4F, 0x0E4F},   {0x0E5A, 0x0E5B},   {0x0F04, 0x0F12},
    {0x0F14, 0x0F14},   {0x0F3A, 0x0F3D},   {0x0F85, 0x0F85},   {0x0FD0, 0x0FD4},
    {0x0FD9, 0x0FDA},   {0x104A, 0x104F},   {0x10FB, 0x10FB},   {0x1360, 0x1368},
    {0x1400, 0x1400},   {0x166D, 0x166E},   {0x169B, 0x169C},   {0x16EB, 0x16ED},
    {0x1735, 0x1736},   {0x17D4, 0x17D6},   {0x17D8, 0x17DA},   {0x1800, 0x180A},
    {0x1944, 0x1945},   {0x1A1E, 0x1A1F},   {0x1AA0, 0x1AA6},   {0x1AA8, 0x1AAD},
    {0x1B5A, 0x1B60},   {0x1BFC, 0x1BFF},   {0x1C3B, 0x1C3F},   {0x1C7E, 0x1C7F},
    {0x1CC0, 0x1CC7},   {0x1CD3, 0x1CD3},   {0x2010, 0x2027},   {0x2030, 0x2043},
    {0x2045, 0x2051},   {0x2053, 0x205E},   {0x207D, 0x207E},   {0x208D, 0x208E},
    {0x2308, 0x230B},   {0x2329, 0x232A},   {0x2768, 0x2775},   {0x27C5, 0x27C6},
    {0x27E6, 0x27EF},   {0x2983, 0x2998},   {0x29D8, 0x29DB},   {0x29FC, 0x29FD},
    {0x2CF9, 0x2CFC},   {0x2CFE, 0x2CFF},   {0x2D70, 0x2D70},   {0x2E00, 0x2E2E},
    {0x2E30, 0x2E42},   {0x3001, 0x3003},   {0x3008, 0x3011},   {0x3014, 0x301F},
    {0x3030, 0x3030},   {0x303D, 0x303D},   {0x30A0, 0x30A0},   {0x30FB, 0x30FB},
    {0xA4FE, 0xA4FF},   {0xA60D, 0xA60F},   {0xA673, 0xA673},   {0xA67E, 0xA67E},
    {0xA6F2, 0xA6F7},   {0xA874, 0xA877},   {0xA8CE, 0xA8CF},   {0xA8F8, 0xA8FA},
    {0xA8FC, 0xA8FC},   {0xA92E, 0xA92F},   {0xA95F, 0xA95F},   {0xA9C1, 0xA9CD},
    {0xA9DE, 0xA9DF},   {0xAA5C, 0xAA5F},   {0xAADE, 0xAADF},   {0xAAF0, 0xAAF1},
    {0xABEB, 0xABEB},   {0xFD3E, 0xFD3F},   {0xFE10, 0xFE19},   {0xFE30, 0xFE52},
    {0xFE54, 0xFE61},   {0xFE63, 0xFE63},   {0xFE68, 0xFE68},   {0xFE6A, 0xFE6B},
    {0xFF01, 0xFF03},   {0xFF05, 0xFF0A},   {0xFF0C, 0xFF0F},   {0xFF1A, 0xFF1B},
    {0xFF1F, 0xFF20},   {0xFF3B, 0xFF3D},   {0xFF3F, 0xFF3F},   {0xFF5B, 0xFF5B},
    {0xFF5D, 0xFF5D},   {0xFF5F, 0xFF65},   {0x10100, 0x10102}, {0x1039F, 0x1039F},
    {0x103D0, 0x103D0}, {0x1056F, 0x1056F}, {0x10857, 0x10857}, {0x1091F, 0x1091F},
    {0x1093F, 0x1093F}, {0x10A50, 0x10A58}, {0x10A7F, 0x10A7F}, {0x10AF0, 0x10AF6},
    {0x10B39, 0x10B3F}, {0x10B99, 0x10B9C}, {0x11047, 0x1104D}, {0x110BB, 0x110BC},
    {0x110BE, 0x110C1}, {0x11140, 0x11143}, {0x11174, 0x11175}, {0x111C5, 0x111C9},
    {0x111CD, 0x111CD}, {0x111DB, 0x111DB}, {0x111DD, 0x111DF}, {0x11238, 0x1123D},
    {0x112A9, 0x112A9}, {0x114C6, 0x114C6}, {0x115C1, 0x115D7}, {0x11641, 0x11643},
    {0x1173C, 0x1173E}, {0x12470, 0x12474}, {0x16A6E, 0x16A6F}, {0x16AF5, 0x16AF5},
    {0x16B37, 0x16B3B}, {0x16B44, 0x16B44}, {0x1BC9F, 0x1BC9F}, {0x1DA87, 0x1DA8B},
};

inline bool is_punctuation(char32_t cp) {
    if (cp < 0x80)
        return (cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) || (cp >= 91 && cp <= 96) ||
               (cp >= 123 && cp <= 126);
    const auto* end =
        kPunctuationRanges + sizeof(kPunctuationRanges) / sizeof(kPunctuationRanges[0]);
    const auto* found = std::lower_bound(
        kPunctuationRanges, end, cp,
        [](const UnicodeRange& range, char32_t value) { return range.hi < value; });
    return found != end && found->lo <= cp;
}

constexpr UnicodeRange kCjkRanges[] = {
    {0x4E00, 0x9FFF},   {0x3400, 0x4DBF},   {0x20000, 0x2A6DF}, {0x2A700, 0x2B73F},
    {0x2B740, 0x2B81F}, {0x2B920, 0x2CEAF}, {0xF900, 0xFAFF},   {0x2F800, 0x2FA1F},
};

inline bool is_cjk_char(char32_t cp) {
    return in_ranges(cp, kCjkRanges, sizeof(kCjkRanges) / sizeof(kCjkRanges[0]));
}

template <size_t N>
unsigned char unicode_range_value(char32_t cp, const wordpiece_unicode::Range (&ranges)[N]) {
    auto it =
        std::upper_bound(std::begin(ranges), std::end(ranges), cp,
                         [](char32_t value, const auto& range) { return value < range.first; });
    if (it == std::begin(ranges))
        return 0;
    --it;
    return cp <= it->last ? it->value : 0;
}

struct DecomposedCharacter {
    char32_t codepoint;
    unsigned char order;
};

void nfd_decompose(char32_t cp, std::vector<DecomposedCharacter>& out) {
    auto append = [&](char32_t value) {
        out.push_back({value, unicode_range_value(value, wordpiece_unicode::kCombiningClasses)});
    };
    if (cp >= 0xAC00 && cp <= 0xD7A3) {
        const auto syllable = cp - 0xAC00;
        append(0x1100 + syllable / 588);
        append(0x1161 + (syllable % 588) / 28);
        if (syllable % 28 != 0)
            append(0x11A7 + syllable % 28);
        return;
    }
    const auto& mappings = wordpiece_unicode::kDecompositions;
    auto it =
        std::lower_bound(std::begin(mappings), std::end(mappings), cp,
                         [](const auto& entry, char32_t value) { return entry.codepoint < value; });
    if (it != std::end(mappings) && it->codepoint == cp) {
        for (unsigned char i = 0; i < it->size; ++i)
            append(it->values[i]);
    } else {
        append(cp);
    }
}

inline char32_t to_lower(char32_t cp) {
    if (cp < 0x80)
        return cp >= 'A' && cp <= 'Z' ? cp + 32 : cp;
    const auto* ranges = lowercase_unicode::kLowercaseRanges;
    const auto* end = ranges + sizeof(lowercase_unicode::kLowercaseRanges) / sizeof(*ranges);
    const auto* range = std::lower_bound(
        ranges, end, cp, [](const auto& entry, char32_t point) { return entry.last < point; });
    if (range != end && cp >= range->first && (cp - range->first) % range->stride == 0)
        return static_cast<char32_t>(static_cast<std::int32_t>(cp) + range->delta);
    return cp;
}

// ─── BertNormalizer ───

struct BertNormalizerConfig {
    bool clean_text = true;
    bool handle_chinese_chars = true;
    bool lowercase = false;
    bool strip_accents_flag = false;
    bool strip_accents_set = false; // whether strip_accents was explicitly set
};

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
        if (cp == 0x0130)
            result += "i\xcc\x87";
        else
            result += char32_to_utf8(to_lower(cp));
    }
    return result;
}

std::string bert_strip_accents(const std::string& text) {
    std::string result;
    std::vector<DecomposedCharacter> decomposed;
    decomposed.reserve(4);
    // Packing the scalar and class halves retained-run scratch storage.
    constexpr unsigned int codepoint_bits = 21;
    constexpr std::uint32_t codepoint_mask = (1U << codepoint_bits) - 1;
    std::vector<std::uint32_t> pending;
    auto flush = [&]() {
        std::stable_sort(pending.begin(), pending.end(), [](const auto& a, const auto& b) {
            return (a >> codepoint_bits) < (b >> codepoint_bits);
        });
        for (const auto& character : pending)
            result += char32_to_utf8(character & codepoint_mask);
        pending.clear();
    };
    size_t pos = 0;
    while (pos < text.size()) {
        decomposed.clear();
        nfd_decompose(utf8_to_char32(text, pos), decomposed);
        for (const auto& character : decomposed) {
            // Removed class-zero marks still terminate the previous run.
            if (character.order == 0)
                flush();
            if (unicode_range_value(character.codepoint, wordpiece_unicode::kNonspacingMarks))
                continue;
            if (character.order == 0)
                result += char32_to_utf8(character.codepoint);
            else
                pending.push_back((static_cast<std::uint32_t>(character.order) << codepoint_bits) |
                                  static_cast<std::uint32_t>(character.codepoint));
        }
    }
    flush();
    return result;
}

std::string bert_normalize(const std::string& text, const BertNormalizerConfig& cfg) {
    std::string result = text;
    if (cfg.clean_text)
        result = bert_clean_text(result);
    if (cfg.handle_chinese_chars)
        result = bert_handle_chinese(result);
    if (cfg.lowercase)
        result = bert_lowercase(result);
    // strip_accents: if explicitly set, use that; otherwise strip when lowercase is true
    bool do_strip = cfg.strip_accents_set ? cfg.strip_accents_flag : cfg.lowercase;
    if (do_strip)
        result = bert_strip_accents(result);
    return result;
}

// ─── BertPreTokenizer ───
// Splits on whitespace and punctuation. Each punctuation char becomes its own token.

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
    static std::unique_ptr<WordPieceTokenizer> Create(const char* json_data, std::size_t json_size,
                                                      int32_t vocab_limit) {
        auto tok = std::unique_ptr<WordPieceTokenizer>(new WordPieceTokenizer());
        tok->parse_tokenizer_json(json_data, json_size, vocab_limit);
        return tok;
    }

    std::vector<int32_t> encode(const std::string& text) const override {
        std::vector<int32_t> ids;
        std::vector<size_t> occurrences;
        occurrences.reserve(mRawSpecialIds.size());
        for (const auto id : mRawSpecialIds)
            occurrences.push_back(text.find(mIdToToken[id]));

        size_t start = 0;
        while (start < text.size()) {
            size_t next = std::string::npos;
            int32_t special_id = -1;
            size_t special_size = 0;
            for (size_t index = 0; index < mRawSpecialIds.size(); ++index) {
                const auto id = mRawSpecialIds[index];
                const auto& token = mIdToToken[id];
                auto& pos = occurrences[index];
                if (pos < start)
                    pos = text.find(token, start);
                if (pos != std::string::npos &&
                    (pos < next || (pos == next && token.size() > special_size))) {
                    next = pos;
                    special_id = id;
                    special_size = token.size();
                }
            }
            encode_text(text.substr(start, next == std::string::npos ? next : next - start), ids);
            if (next == std::string::npos)
                break;
            ids.push_back(special_id);
            start = next + special_size;
        }

        return ids;
    }

    int32_t id_for_token(std::string_view token) const override {
        auto it = mTokenToId.find(std::string(token));
        return it != mTokenToId.end() ? it->second : -1;
    }

  private:
    WordPieceTokenizer() = default;

    // ─── Greedy longest-match WordPiece encoding ───

    void encode_text(const std::string& text, std::vector<int32_t>& ids) const {
        auto words = bert_pre_tokenize(bert_normalize(text, mNormConfig));
        for (const auto& word : words)
            tokenize_word(word, ids);
    }

    void tokenize_word(const std::string& word, std::vector<int32_t>& ids) const {
        if (word.empty())
            return;

        size_t char_count = 0;
        for (size_t pos = 0; pos < word.size();) {
            utf8_to_char32(word, pos);
            if (++char_count > static_cast<size_t>(mMaxCharsPerWord)) {
                ids.push_back(mUnkId);
                return;
            }
        }

        std::vector<int32_t> sub_ids;
        size_t start = 0;

        while (start < word.size()) {
            size_t end = word.size();
            bool found = false;

            while (end > start) {
                std::string substr = word.substr(start, end - start);
                if (start > 0)
                    substr = mContinuingPrefix + substr;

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

    void parse_tokenizer_json(const char* data, size_t size, int32_t vocab_limit) {
        const auto document = nlohmann::json::parse(data, data + size);
        const auto& model = document.at("model");
        if (!model.is_object() || model.at("type") != "WordPiece" ||
            !document.at("padding").is_null() || !document.at("truncation").is_null() ||
            document.at("pre_tokenizer").at("type") != "BertPreTokenizer")
            throw std::invalid_argument("Unsupported Megatron-BERT WordPiece settings");
        mContinuingPrefix = model.at("continuing_subword_prefix").get<std::string>();
        mMaxCharsPerWord = read_int(model.at("max_input_chars_per_word"), 1, 1024);
        parse_vocab(model.at("vocab"), vocab_limit);
        mUnkId = id_for_token(model.at("unk_token").get<std::string>());
        if (mUnkId < 0)
            throw std::invalid_argument("Megatron-BERT vocabulary requires an unknown token");
        parse_normalizer(document.at("normalizer"));
        parse_added_tokens(document.at("added_tokens"));
    }

    static int32_t read_int(const nlohmann::json& value, int32_t low, int32_t high) {
        if (!value.is_number_integer() || value < low || value > high)
            throw std::invalid_argument("WordPiece integer is outside its supported range");
        return value.get<int32_t>();
    }

    void parse_vocab(const nlohmann::json& vocab, int32_t limit) {
        if (limit <= 0 || !vocab.is_object() || vocab.empty() ||
            vocab.size() > static_cast<size_t>(limit))
            throw std::invalid_argument("WordPiece vocabulary exceeds the embedding table");
        mIdToToken.resize(vocab.size());
        std::vector<bool> used(vocab.size());
        for (const auto& [token, id] : vocab.items()) {
            const auto index = read_int(id, 0, static_cast<int32_t>(vocab.size() - 1));
            if (used[index])
                throw std::invalid_argument("WordPiece entries must have unique IDs");
            used[index] = true;
            // An empty vocabulary entry reserves its ID. Encoding never emits an empty lexeme.
            mIdToToken[index] = token;
            mTokenToId.emplace(token, index);
        }
    }

    void parse_normalizer(const nlohmann::json& norm) {
        if (!norm.is_object() || norm.at("type") != "BertNormalizer")
            throw std::invalid_argument("WordPiece requires a BertNormalizer");
        mNormConfig.clean_text = norm.at("clean_text").get<bool>();
        mNormConfig.handle_chinese_chars = norm.at("handle_chinese_chars").get<bool>();
        mNormConfig.lowercase = norm.at("lowercase").get<bool>();
        const auto& accents = norm.at("strip_accents");
        if (!accents.is_null()) {
            mNormConfig.strip_accents_flag = accents.get<bool>();
            mNormConfig.strip_accents_set = true;
        }
    }

    void parse_added_tokens(const nlohmann::json& tokens) {
        if (!tokens.is_array())
            throw std::invalid_argument("WordPiece added_tokens must be an array");
        for (const auto& token : tokens) {
            if (!token.at("special").get<bool>() || token.at("normalized").get<bool>() ||
                token.at("single_word").get<bool>() || token.at("lstrip").get<bool>() ||
                token.at("rstrip").get<bool>())
                throw std::invalid_argument("WordPiece supports only raw special tokens");
            const auto id =
                read_int(token.at("id"), 0, static_cast<int32_t>(mIdToToken.size() - 1));
            if (mIdToToken[id].empty() || token.at("content") != mIdToToken[id] ||
                std::find(mRawSpecialIds.begin(), mRawSpecialIds.end(), id) != mRawSpecialIds.end())
                throw std::invalid_argument(
                    "WordPiece special tokens must match the base vocabulary");
            mRawSpecialIds.push_back(id);
        }
    }

    std::vector<std::string> mIdToToken;
    std::unordered_map<std::string, int32_t> mTokenToId;
    std::vector<int32_t> mRawSpecialIds;
    std::string mContinuingPrefix;
    int32_t mMaxCharsPerWord = 100;
    BertNormalizerConfig mNormConfig;
    int32_t mUnkId = -1;
};

} // namespace

std::unique_ptr<ITokenizer> CreateWordPieceTokenizer(const char* tokenizer_json_data,
                                                     std::size_t tokenizer_json_size,
                                                     int32_t vocab_limit) {
    return WordPieceTokenizer::Create(tokenizer_json_data, tokenizer_json_size, vocab_limit);
}

} // namespace trtmc::megatron_bert
