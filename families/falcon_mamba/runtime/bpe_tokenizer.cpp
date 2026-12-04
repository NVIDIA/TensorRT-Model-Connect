/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/falcon_mamba/runtime/tokenizer.h"

#include <algorithm>
#include <cassert>
#include <climits>
#include <cstdio>
#include <cstring>
#include <limits>
#include <list>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <string>
#include <unicode/locid.h>
#include <unicode/regex.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::falcon_mamba {
namespace {

// ─── UTF-8 helpers ───

// Decode one UTF-8 codepoint from s starting at pos, advance pos.
inline char32_t utf8_to_char32(const std::string& s, size_t& pos) {
    unsigned char c = static_cast<unsigned char>(s[pos]);
    if (c < 0x80) {
        ++pos;
        return static_cast<char32_t>(c);
    }
    if ((c & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        char32_t cp = (static_cast<char32_t>(c & 0x1F) << 6) |
                      static_cast<char32_t>(static_cast<unsigned char>(s[pos + 1]) & 0x3F);
        pos += 2;
        return cp;
    }
    if ((c & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        char32_t cp = (static_cast<char32_t>(c & 0x0F) << 12) |
                      (static_cast<char32_t>(static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 6) |
                      static_cast<char32_t>(static_cast<unsigned char>(s[pos + 2]) & 0x3F);
        pos += 3;
        return cp;
    }
    if ((c & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        char32_t cp = (static_cast<char32_t>(c & 0x07) << 18) |
                      (static_cast<char32_t>(static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 12) |
                      (static_cast<char32_t>(static_cast<unsigned char>(s[pos + 2]) & 0x3F) << 6) |
                      static_cast<char32_t>(static_cast<unsigned char>(s[pos + 3]) & 0x3F);
        pos += 4;
        return cp;
    }
    ++pos;
    return 0xFFFD;
}

inline std::string utf32_to_utf8(char32_t cp) {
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

// Read one UTF-8 codepoint from raw bytes, advance ptr. Returns 0xFFFD on error.
inline char32_t read_utf8(const char*& p, const char* end) {
    if (p >= end)
        return 0xFFFD;
    unsigned char c = static_cast<unsigned char>(*p);
    if (c < 0x80) {
        ++p;
        return c;
    }
    if ((c & 0xE0) == 0xC0 && end - p >= 2) {
        char32_t cp =
            (static_cast<char32_t>(c & 0x1F) << 6) | (static_cast<unsigned char>(p[1]) & 0x3F);
        p += 2;
        return cp;
    }
    if ((c & 0xF0) == 0xE0 && end - p >= 3) {
        char32_t cp = (static_cast<char32_t>(c & 0x0F) << 12) |
                      (static_cast<char32_t>(static_cast<unsigned char>(p[1]) & 0x3F) << 6) |
                      (static_cast<unsigned char>(p[2]) & 0x3F);
        p += 3;
        return cp;
    }
    if ((c & 0xF8) == 0xF0 && end - p >= 4) {
        char32_t cp = (static_cast<char32_t>(c & 0x07) << 18) |
                      (static_cast<char32_t>(static_cast<unsigned char>(p[1]) & 0x3F) << 12) |
                      (static_cast<char32_t>(static_cast<unsigned char>(p[2]) & 0x3F) << 6) |
                      (static_cast<unsigned char>(p[3]) & 0x3F);
        p += 4;
        return cp;
    }
    ++p;
    return 0xFFFD;
}

// ─── GPT-2 byte encoder: byte value <-> Unicode codepoint ───

struct ByteEncoderTables {
    // byte -> UTF-8 encoded string (precomputed for speed)
    std::string byte_to_utf8[256];
    // Unicode codepoint -> byte value
    std::unordered_map<char32_t, uint8_t> cp_to_byte;

    ByteEncoderTables() {
        // GPT-2 byte encoder: printable bytes map to themselves,
        // others map to 256+ to avoid control chars.
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b)
            direct[b] = true; // !"#$...~
        for (int b = 161; b <= 172; ++b)
            direct[b] = true; // non-breaking space area
        for (int b = 174; b <= 255; ++b)
            direct[b] = true; // extended latin

        int n = 0;
        for (int b = 0; b < 256; ++b) {
            char32_t cp = direct[b] ? static_cast<char32_t>(b) : static_cast<char32_t>(256 + n++);
            byte_to_utf8[b] = utf32_to_utf8(cp);
            cp_to_byte[cp] = static_cast<uint8_t>(b);
        }
    }
};

static const ByteEncoderTables& byte_tables() {
    static ByteEncoderTables tables;
    return tables;
}

constexpr std::string_view kByteLevelPattern =
    R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)";
constexpr std::string_view kCheckpointPunctuation =
    R"([\p{P}\u0021-\u002f\u003a-\u0040\u005b-\u0060\u007b-\u007e]+)";
constexpr std::string_view kCheckpointNumbers = R"(\p{N}+)";
constexpr std::string_view kCheckpointDigitGroup = "[0-9][0-9][0-9]";

std::unique_ptr<icu::RegexPattern> compile_regex(std::string_view pattern) {
    UErrorCode status = U_ZERO_ERROR;
    std::unique_ptr<icu::RegexPattern> regex(
        icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(pattern), 0, status));
    if (!regex || U_FAILURE(status))
        throw std::runtime_error("falcon_mamba could not compile the pre-tokenizer pattern");
    return regex;
}

std::vector<std::string> split_with_regex(const std::string& text, const icu::RegexPattern* regex) {
    if (text.empty())
        return {};
    if (!regex)
        return {text};
    const auto input = icu::UnicodeString::fromUTF8(text);
    UErrorCode status = U_ZERO_ERROR;
    std::unique_ptr<icu::RegexMatcher> matcher(regex->matcher(input, status));
    if (!matcher || U_FAILURE(status))
        throw std::runtime_error("falcon_mamba could not initialize the pre-tokenizer matcher");
    matcher->setTimeLimit(100, status);
    std::vector<std::string> pieces;
    auto append = [&](int32_t start, int32_t end) {
        if (start < end)
            input.tempSubStringBetween(start, end).toUTF8String(pieces.emplace_back());
    };
    int32_t end = 0;
    while (matcher->find(status)) {
        const auto start = matcher->start(status);
        append(end, start);
        end = matcher->end(status);
        append(start, end);
    }
    if (U_FAILURE(status))
        throw std::runtime_error("falcon_mamba pre-tokenizer regex matching failed");
    append(end, input.length());
    return pieces;
}

bool is_whitespace(char32_t cp) {
    return u_isUWhiteSpace(static_cast<UChar32>(cp));
}

std::string join_text(const std::vector<std::string>& pieces) {
    std::string result;
    for (const auto& piece : pieces)
        result += piece;
    return result;
}

class BpeTokenizer final : public ITokenizer {
  public:
    static std::unique_ptr<BpeTokenizer> Create(const char* tokenizer_json_data,
                                                std::size_t tokenizer_json_size,
                                                bool add_special_tokens = false) {
        auto tokenizer = std::unique_ptr<BpeTokenizer>(new BpeTokenizer());
        tokenizer->mAddSpecialTokens = add_special_tokens;
        tokenizer->parse_tokenizer_json(tokenizer_json_data, tokenizer_json_size);
        return tokenizer;
    }

    void encode_segment(const std::string& text, std::vector<int32_t>& result) const {
        if (mIsSentencePiece) {
            encode_sentencepiece(text, result);
        } else if (mIsMetaspace) {
            encode_metaspace(text, result);
        } else {
            encode_bytelevel(text, result);
        }
    }

    std::vector<int32_t> encode(const std::string& text) const override {
        std::vector<int32_t> result;
        if (mAddSpecialTokens) {
            for (int32_t bos_id : mPostBosIds)
                result.push_back(bos_id);
        }

        for (const auto& raw : split_added_tokens(text, mAddedTokenPatterns)) {
            if (raw.added_id >= 0) {
                result.push_back(raw.added_id);
                continue;
            }
            for (const auto& segment :
                 split_added_tokens(normalize_text(raw.text), mNormalizedAddedTokenPatterns)) {
                if (segment.added_id >= 0)
                    result.push_back(segment.added_id);
                else
                    encode_segment(segment.text, result);
            }
        }

        if (mAddSpecialTokens) {
            for (int32_t eos_id : mPostEosIds)
                result.push_back(eos_id);
        }

        return result;
    }

    std::string decode(const std::vector<int32_t>& ids) const override {
        switch (mDecoderType) {
        case DecoderType::kByteLevel:
            return decode_bytelevel(ids);
        case DecoderType::kMetaspace:
            return decode_metaspace(join_vocab_tokens(ids));
        case DecoderType::kSequence:
            return decode_sequence(ids);
        }
        return decode_bytelevel(ids);
    }

    int32_t id_for_token(std::string_view token) const override {
        auto it = mTokenToId.find(std::string(token));
        return it != mTokenToId.end() ? it->second : -1;
    }

    std::string token_for_id(int32_t id) const override {
        if (id >= 0 && static_cast<size_t>(id) < mVocab.size()) {
            return mVocab[id];
        }
        return "";
    }

  private:
    BpeTokenizer() = default;

    enum class DecoderType { kByteLevel, kMetaspace, kSequence };

    std::string normalize_text(const std::string& text) const {
        if (!mNormalizeLowercase && !mNormalizeWhitespace) {
            return text;
        }

        std::string normalized;
        normalized.reserve(text.size());
        const char* cursor = text.data();
        const char* end = cursor + text.size();
        bool previous_was_whitespace = false;
        while (cursor < end) {
            const char* char_start = cursor;
            const char32_t cp = read_utf8(cursor, end);
            if (mNormalizeWhitespace && is_whitespace(cp)) {
                if (!previous_was_whitespace) {
                    normalized.push_back(' ');
                }
                previous_was_whitespace = true;
                continue;
            }
            previous_was_whitespace = false;
            if (mNormalizeLowercase && cp >= 'A' && cp <= 'Z') {
                normalized.push_back(static_cast<char>(cp - 'A' + 'a'));
            } else if (mNormalizeLowercase && cp > 127) {
                icu::UnicodeString(static_cast<UChar32>(cp))
                    .toLower(icu::Locale::getRoot())
                    .toUTF8String(normalized);
            } else {
                normalized.append(char_start, cursor);
            }
        }
        return normalized;
    }

    // ─── Added token segmentation ───

    struct Segment {
        std::string text;
        int32_t added_id; /* -1 = normal */
    };

    struct AddedToken {
        std::string content;
        int32_t id;
        bool single_word;
        bool lstrip;
        bool rstrip;
    };

    static bool word_character(char32_t cp) {
        const auto character = static_cast<UChar32>(cp);
        const auto categories = U_GET_GC_MASK(character);
        return (categories & (U_GC_M_MASK | U_GC_ND_MASK | U_GC_PC_MASK)) != 0 ||
               u_hasBinaryProperty(character, UCHAR_ALPHABETIC) ||
               u_hasBinaryProperty(character, UCHAR_JOIN_CONTROL);
    }

    static size_t previous_character(const std::string& text, size_t pos) {
        --pos;
        while (pos != 0 && (static_cast<unsigned char>(text[pos]) & 0xC0) == 0x80)
            --pos;
        return pos;
    }

    static bool has_word_boundaries(const std::string& text, size_t start, size_t end) {
        if (start != 0) {
            auto previous = previous_character(text, start);
            if (word_character(utf8_to_char32(text, previous)))
                return false;
        }
        return end == text.size() || !word_character(utf8_to_char32(text, end));
    }

    static const AddedToken* longest_added_token(const std::string& text, size_t pos,
                                                 const std::vector<AddedToken>& tokens) {
        for (const auto& token : tokens)
            if (text.compare(pos, token.content.size(), token.content) == 0)
                return &token;
        return nullptr;
    }

    static size_t strip_whitespace_left(const std::string& text, size_t pos, size_t limit) {
        while (pos > limit) {
            const auto previous = previous_character(text, pos);
            auto offset = previous;
            if (!is_whitespace(utf8_to_char32(text, offset)))
                break;
            pos = previous;
        }
        return pos;
    }

    static size_t strip_whitespace_right(const std::string& text, size_t pos) {
        while (pos < text.size()) {
            auto next = pos;
            if (!is_whitespace(utf8_to_char32(text, next)))
                break;
            pos = next;
        }
        return pos;
    }

    static std::vector<Segment> split_added_tokens(const std::string& text,
                                                   const std::vector<AddedToken>& tokens) {
        std::vector<Segment> segments;
        size_t pos = 0;
        size_t ordinary = 0;
        while (!tokens.empty() && pos < text.size()) {
            const auto* token = longest_added_token(text, pos, tokens);
            if (!token) {
                ++pos;
                continue;
            }
            const auto start = pos;
            pos += token->content.size();
            if (token->single_word && !has_word_boundaries(text, start, pos))
                continue;
            const auto first = token->lstrip ? strip_whitespace_left(text, start, ordinary) : start;
            if (ordinary < first)
                segments.push_back({text.substr(ordinary, first - ordinary), -1});
            segments.push_back({{}, token->id});
            if (token->rstrip)
                pos = strip_whitespace_right(text, pos);
            ordinary = pos;
        }
        if (ordinary < text.size())
            segments.push_back({text.substr(ordinary), -1});
        return segments;
    }

    // ─── Encoding helpers ───

    // Metaspace encode (DeepSeek style): raw UTF-8 char split, BPE merge.
    // Spaces are dropped (not in vocab), Ġ (U+0120) used as separator.
    void encode_metaspace(const std::string& text, std::vector<int32_t>& result) const {
        std::vector<std::string> chars;
        const char* cp = text.data();
        const char* ce = cp + text.size();
        while (cp < ce) {
            const char* cs = cp;
            read_utf8(cp, ce);
            std::string ch(cs, cp);
            if (mTokenToId.count(ch)) {
                chars.push_back(std::move(ch));
            }
        }
        auto tokens = apply_merges(std::move(chars));
        for (const auto& token : tokens) {
            auto it = mTokenToId.find(token);
            if (it != mTokenToId.end()) {
                result.push_back(it->second);
            }
        }
    }

    // SentencePiece-style encode: replace spaces with ▁, split to chars, BPE merge.
    // Used for Metaspace pre-tokenizer and Sequence decoder models (LLaMA, Mistral, Phi-3).
    // Normalize text for SentencePiece: replace spaces with ▁, handle prepend
    std::string normalize_sentencepiece(const std::string& text) const {
        static const std::string sp = "\xe2\x96\x81"; // U+2581
        std::string out;
        if (mSentencePiecePrependAlways) {
            out = sp;
        }
        for (char c : text) {
            out += (c == ' ') ? sp : std::string(1, c);
        }
        // Metaspace prepend_scheme=first: prepend if not already starting with ▁
        if (!mSentencePiecePrependAlways && mSentencePiecePrependIfMissing &&
            (out.empty() || out.compare(0, sp.size(), sp) != 0)) {
            out = sp + out;
        }
        return out;
    }

    void encode_sentencepiece(const std::string& text, std::vector<int32_t>& result) const {
        std::string normalized = normalize_sentencepiece(text);

        // Split into UTF-8 characters
        std::vector<std::string> chars;
        const char* cp = normalized.data();
        const char* ce = cp + normalized.size();
        while (cp < ce) {
            const char* cs = cp;
            read_utf8(cp, ce);
            chars.emplace_back(cs, cp);
        }

        // byte_fallback: replace unknown chars with <0xXX>
        if (mByteFallback) {
            chars = apply_byte_fallback_encode(std::move(chars));
        }

        // BPE merge and lookup
        auto tokens = apply_merges(std::move(chars));
        for (const auto& token : tokens) {
            auto it = mTokenToId.find(token);
            if (it != mTokenToId.end()) {
                result.push_back(it->second);
            }
        }
    }

    // For byte_fallback: replace chars not in vocab with <0xXX> byte tokens
    std::vector<std::string> apply_byte_fallback_encode(std::vector<std::string> chars) const {
        std::vector<std::string> result;
        for (auto& ch : chars) {
            if (mTokenToId.count(ch)) {
                result.push_back(std::move(ch));
            } else {
                // Split into individual bytes as <0xXX>
                for (unsigned char byte : ch) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "<0x%02X>", byte);
                    result.push_back(std::string(buf));
                }
            }
        }
        return result;
    }

    void encode_bpe_piece(std::vector<std::string> symbols, std::vector<int32_t>& result) const {
        if (!symbols.empty() && !mEndOfWordSuffix.empty())
            symbols.back() += mEndOfWordSuffix;
        for (const auto& token : apply_merges(std::move(symbols))) {
            const auto it = mTokenToId.find(token);
            if (it != mTokenToId.end())
                result.push_back(it->second);
        }
    }

    void encode_checkpoint_numbers(const std::string& bytes, std::vector<int32_t>& result) const {
        for (const auto& run : split_with_regex(bytes, mCheckpointNumberPattern.get())) {
            for (const auto& piece : split_with_regex(run, mCheckpointDigitPattern.get())) {
                std::vector<std::string> symbols;
                const auto* cursor = piece.data();
                const auto* end = cursor + piece.size();
                while (cursor < end) {
                    const auto* first = cursor;
                    read_utf8(cursor, end);
                    symbols.emplace_back(first, cursor);
                }
                encode_bpe_piece(std::move(symbols), result);
            }
        }
    }

    void encode_bytelevel(std::string text, std::vector<int32_t>& result) const {
        if (mAddByteLevelPrefixSpace && !text.empty() && text.front() != ' ')
            text.insert(text.begin(), ' ');
        for (const auto& run : split_with_regex(text, mCheckpointPunctuationPattern.get())) {
            for (const auto& piece : split_with_regex(run, mPreTokenizerPattern.get())) {
                auto bytes = byte_encode(piece);
                if (mCheckpointNumberPattern)
                    encode_checkpoint_numbers(join_text(bytes), result);
                else
                    encode_bpe_piece(std::move(bytes), result);
            }
        }
    }

    // ─── Decoding helpers ───

    std::string join_vocab_tokens(const std::vector<int32_t>& ids) const {
        std::string joined;
        for (int32_t id : ids) {
            if (mSpecialIds.count(id))
                continue;
            if (id >= 0 && static_cast<size_t>(id) < mVocab.size()) {
                joined += mVocab[id];
            }
        }
        return joined;
    }

    std::string decode_metaspace(const std::string& joined) const {
        std::string result;
        const std::string g_char = utf32_to_utf8(0x0120);
        const std::string spiece_char = "\xe2\x96\x81"; // U+2581
        size_t pos = 0;
        while (pos < joined.size()) {
            if (pos + g_char.size() <= joined.size() &&
                joined.compare(pos, g_char.size(), g_char) == 0) {
                result.push_back(' ');
                pos += g_char.size();
            } else if (pos + spiece_char.size() <= joined.size() &&
                       joined.compare(pos, spiece_char.size(), spiece_char) == 0) {
                result.push_back(' ');
                pos += spiece_char.size();
            } else {
                result.push_back(joined[pos]);
                ++pos;
            }
        }
        if (!result.empty() && result[0] == ' ') {
            result.erase(0, 1);
        }
        return result;
    }

    // ─── Sequence decoder (SentencePiece BPE models: LLaMA, Mistral, Phi-3) ───

    enum class DecoderOperation { kReplace, kByteFallback, kFuse, kStrip };

    struct DecoderStep {
        DecoderOperation operation;
        std::string pattern;
        std::string content;
        size_t start{0};
        size_t stop{0};
    };

    static std::string strip_piece(const std::string& piece, const DecoderStep& step) {
        const auto width = step.content.size();
        size_t first = 0;
        size_t last = piece.size();
        for (size_t i = 0; i < step.start && first + width <= last; ++i) {
            if (piece.compare(first, width, step.content) != 0)
                break;
            first += width;
        }
        for (size_t i = 0; i < step.stop && first + width <= last; ++i) {
            if (piece.compare(last - width, width, step.content) != 0)
                break;
            last -= width;
        }
        return piece.substr(first, last - first);
    }

    std::string decode_sequence(const std::vector<int32_t>& ids) const {
        std::vector<std::string> pieces;
        for (const auto id : ids) {
            if (id >= 0 && static_cast<size_t>(id) < mVocab.size() && !mSpecialIds.count(id))
                pieces.push_back(mVocab[id]);
        }
        for (const auto& step : mSequenceDecoder) {
            switch (step.operation) {
            case DecoderOperation::kReplace:
                for (auto& piece : pieces)
                    piece = string_replace_all(piece, step.pattern, step.content);
                break;
            case DecoderOperation::kByteFallback:
                pieces = decode_fallback_runs(pieces);
                break;
            case DecoderOperation::kFuse:
                pieces = {join_text(pieces)};
                break;
            case DecoderOperation::kStrip:
                for (auto& piece : pieces)
                    piece = strip_piece(piece, step);
                break;
            }
        }
        return join_text(pieces);
    }

    static std::string string_replace_all(const std::string& input, const std::string& from,
                                          const std::string& to) {
        if (from.empty())
            return input;
        std::string result;
        result.reserve(input.size());
        size_t pos = 0;
        while (pos < input.size()) {
            if (pos + from.size() <= input.size() && input.compare(pos, from.size(), from) == 0) {
                result += to;
                pos += from.size();
            } else {
                result.push_back(input[pos]);
                ++pos;
            }
        }
        return result;
    }

    static int hex_char_value(char c) {
        if (c >= '0' && c <= '9')
            return c - '0';
        if (c >= 'a' && c <= 'f')
            return c - 'a' + 10;
        if (c >= 'A' && c <= 'F')
            return c - 'A' + 10;
        return -1;
    }

    static int try_parse_byte_token(std::string_view token) {
        if (token.size() != 6 || token.substr(0, 3) != "<0x" || token.back() != '>')
            return -1;
        const auto high = hex_char_value(token[3]);
        const auto low = hex_char_value(token[4]);
        return high < 0 || low < 0 ? -1 : (high << 4) | low;
    }

    static void append_fallback_run(std::vector<std::string>& pieces, std::string& bytes) {
        if (bytes.empty())
            return;
        std::string utf8;
        icu::UnicodeString::fromUTF8(bytes).toUTF8String(utf8);
        if (utf8 == bytes) {
            pieces.push_back(bytes);
        } else {
            for (size_t i = 0; i < bytes.size(); ++i)
                pieces.emplace_back("\xef\xbf\xbd");
        }
        bytes.clear();
    }

    static std::vector<std::string> decode_fallback_runs(const std::vector<std::string>& tokens) {
        std::vector<std::string> result;
        std::string bytes;
        for (const auto& token : tokens) {
            const auto byte = try_parse_byte_token(token);
            if (byte >= 0) {
                bytes.push_back(static_cast<char>(byte));
            } else {
                append_fallback_run(result, bytes);
                result.push_back(token);
            }
        }
        append_fallback_run(result, bytes);
        return result;
    }

    // ─── Byte-level encoding ───

    static std::vector<std::string> byte_encode(const std::string& text) {
        const auto& tables = byte_tables();
        std::vector<std::string> result;
        result.reserve(text.size());
        for (unsigned char byte : text) {
            result.push_back(tables.byte_to_utf8[byte]);
        }
        return result;
    }

    static std::string byte_decode_piece(const std::string& text) {
        const auto& table = byte_tables().cp_to_byte;
        std::string bytes;
        bytes.reserve(text.size());
        std::size_t position = 0;
        while (position < text.size()) {
            const auto cp = utf8_to_char32(text, position);
            const auto entry = table.find(cp);
            if (entry == table.end())
                return text;
            bytes.push_back(static_cast<char>(entry->second));
        }
        return bytes;
    }

    std::string decode_bytelevel(const std::vector<std::int32_t>& ids) const {
        std::string bytes;
        for (const auto id : ids)
            if (!mSpecialIds.count(id) && id >= 0 && static_cast<std::size_t>(id) < mVocab.size())
                bytes += byte_decode_piece(mVocab[id]);
        std::string result;
        icu::UnicodeString::fromUTF8(bytes).toUTF8String(result);
        return result;
    }

    // ─── BPE merge algorithm ───

    std::vector<std::string> apply_merges(std::vector<std::string> tokens) const {
        if (tokens.size() < 2)
            return tokens;
        constexpr auto end = std::numeric_limits<std::size_t>::max();
        struct Symbol {
            std::size_t previous, next;
            std::size_t revision{0};
        };
        struct Candidate {
            int rank;
            std::size_t left, right, left_revision, right_revision;
            bool operator<(const Candidate& other) const {
                return rank == other.rank ? left > other.left : rank > other.rank;
            }
        };

        std::vector<Symbol> links;
        links.reserve(tokens.size());
        for (std::size_t i = 0; i < tokens.size(); ++i)
            links.push_back({i == 0 ? end : i - 1, i + 1 == tokens.size() ? end : i + 1});
        std::priority_queue<Candidate> queue;
        const auto enqueue = [&](std::size_t left) {
            if (left == end || links[left].next == end)
                return;
            const auto right = links[left].next;
            const auto pair =
                mMergeRank.find(std::make_pair(std::cref(tokens[left]), std::cref(tokens[right])));
            if (pair != mMergeRank.end())
                queue.push(
                    {pair->second, left, right, links[left].revision, links[right].revision});
        };
        for (std::size_t i = 0; i < tokens.size(); ++i)
            enqueue(i);
        while (!queue.empty()) {
            const auto merge = queue.top();
            queue.pop();
            auto& left = links[merge.left];
            auto& right = links[merge.right];
            if (left.next != merge.right || left.revision != merge.left_revision ||
                right.revision != merge.right_revision)
                continue;
            tokens[merge.left] += tokens[merge.right];
            ++left.revision;
            ++right.revision;
            left.next = right.next;
            if (left.next != end)
                links[left.next].previous = merge.left;
            enqueue(left.previous);
            enqueue(merge.left);
        }
        std::vector<std::string> result;
        for (std::size_t i = 0; i != end; i = links[i].next)
            result.push_back(std::move(tokens[i]));
        return result;
    }

    // ─── JSON parsing helpers ───

    void parse_vocab(const nlohmann::json& j) {
        auto& vocab_obj = j["model"]["vocab"];
        size_t vocab_size = vocab_obj.size();
        mVocab.resize(vocab_size);

        for (auto& [token, id] : vocab_obj.items()) {
            if (!id.is_number_integer() || id < 0 || id >= vocab_size || token.empty())
                throw std::runtime_error("falcon_mamba requires a dense, integer BPE vocabulary");
            const auto token_id = id.get<std::int32_t>();
            if (!mVocab[token_id].empty())
                throw std::runtime_error("falcon_mamba duplicate BPE vocabulary ID");
            mVocab[token_id] = token;
            mTokenToId[token] = token_id;
        }
    }

    void parse_merges(const nlohmann::json& j) {
        if (!j["model"].contains("merges"))
            throw std::runtime_error("Invalid tokenizer.json: missing model.merges");

        auto& merges_arr = j["model"]["merges"];
        mMergeRank.reserve(merges_arr.size());

        for (size_t i = 0; i < merges_arr.size(); ++i) {
            std::string first, second;

            if (merges_arr[i].is_array()) {
                auto arr = merges_arr[i].get<std::vector<std::string>>();
                if (arr.size() != 2)
                    continue;
                first = std::move(arr[0]);
                second = std::move(arr[1]);
            } else if (merges_arr[i].is_string()) {
                std::string merge_str = merges_arr[i].get<std::string>();
                auto space_pos = merge_str.find(' ');
                if (space_pos == std::string::npos)
                    continue;
                first = merge_str.substr(0, space_pos);
                second = merge_str.substr(space_pos + 1);
            } else {
                continue;
            }

            if (!mTokenToId.count(first) || !mTokenToId.count(second) ||
                !mTokenToId.count(first + second))
                throw std::runtime_error(
                    "falcon_mamba BPE merge refers to a missing vocabulary token");
            auto pair = std::make_pair(std::move(first), std::move(second));
            mMergeRank[pair] = static_cast<int>(i);
        }
    }

    void parse_added_tokens(const nlohmann::json& j) {
        if (!j.contains("added_tokens"))
            return;
        const auto& added = j.at("added_tokens");
        if (!added.is_array())
            throw std::runtime_error("Invalid tokenizer.json: added_tokens must be an array");
        const auto id_limit = mVocab.size() + added.size();
        for (const auto& tok : added) {
            std::string content = tok.at("content").get<std::string>();
            const auto& token_id = tok.at("id");
            if (!token_id.is_number_integer() || token_id < 0 || token_id >= id_limit ||
                content.empty())
                throw std::runtime_error(
                    "Invalid tokenizer.json: invalid added token ID or content");
            const auto id = token_id.get<int32_t>();

            if (static_cast<std::size_t>(id) >= mVocab.size())
                mVocab.resize(static_cast<std::size_t>(id) + 1);
            const auto existing = mTokenToId.find(content);
            if ((!mVocab[id].empty() && mVocab[id] != content) ||
                (existing != mTokenToId.end() && existing->second != id))
                throw std::runtime_error("falcon_mamba added token conflicts with the vocabulary");
            mVocab[id] = content;
            mTokenToId[content] = id;

            if (tok.value("special", false))
                mSpecialIds.insert(id);
            const auto normalized = tok.value("normalized", true);
            auto& patterns = normalized ? mNormalizedAddedTokenPatterns : mAddedTokenPatterns;
            if (normalized)
                content = normalize_text(content);
            patterns.push_back({std::move(content), id, tok.value("single_word", false),
                                tok.value("lstrip", false), tok.value("rstrip", false)});
        }
        for (auto* patterns : {&mAddedTokenPatterns, &mNormalizedAddedTokenPatterns})
            std::stable_sort(patterns->begin(), patterns->end(), [](const auto& a, const auto& b) {
                return a.content.size() > b.content.size();
            });
    }

    static bool is_bytelevel_step(const nlohmann::json& step, bool use_regex) {
        return step.value("type", "") == "ByteLevel" && !step.value("add_prefix_space", false) &&
               step.value("use_regex", true) == use_regex;
    }

    static std::string isolated_regex(const nlohmann::json& step) {
        if (step.value("type", "") != "Split" || step.value("behavior", "") != "Isolated" ||
            step.value("invert", false) || !step.at("pattern").contains("Regex"))
            return {};
        return step.at("pattern").at("Regex").get<std::string>();
    }

    static bool is_checkpoint_sequence(const nlohmann::json& steps) {
        return steps.size() == 4 && steps[0].value("type", "") == "Punctuation" &&
               steps[0].value("behavior", "") == "Contiguous" &&
               is_bytelevel_step(steps[1], true) && steps[2].value("type", "") == "Digits" &&
               !steps[2].value("individual_digits", true) &&
               isolated_regex(steps[3]) == kCheckpointDigitGroup;
    }

    void configure_pretokenizer_sequence(const nlohmann::json& steps) {
        if (is_checkpoint_sequence(steps)) {
            mPreTokenizerPattern = compile_regex(kByteLevelPattern);
            mCheckpointPunctuationPattern = compile_regex(kCheckpointPunctuation);
            mCheckpointNumberPattern = compile_regex(kCheckpointNumbers);
            mCheckpointDigitPattern = compile_regex(kCheckpointDigitGroup);
            return;
        }
        if (steps.size() != 2 || !is_bytelevel_step(steps[1], false))
            throw std::runtime_error("falcon_mamba unsupported pre-tokenizer sequence");
        const auto pattern = isolated_regex(steps[0]);
        if (pattern == kByteLevelPattern) {
            mPreTokenizerPattern = compile_regex(pattern);
            return;
        }
        const std::string prefix = R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N})";
        const std::string suffix = R"(| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
        if (pattern != prefix + suffix && pattern != prefix + "{1,3}" + suffix)
            throw std::runtime_error("falcon_mamba unsupported Split regex or options");
        mPreTokenizerPattern = compile_regex(pattern);
    }

    static bool is_space_split_pre_tokenizer(const nlohmann::json& pt, const std::string& pt_type) {
        if (pt_type != "Split")
            return false;
        if (!pt.contains("pattern") || !pt["pattern"].contains("String"))
            return false;
        return pt["pattern"]["String"].get<std::string>() == " ";
    }

    void detect_pre_tokenizer(const nlohmann::json& j) {
        if (!j.contains("pre_tokenizer") || j["pre_tokenizer"].is_null()) {
            mPreTokenizerPattern = compile_regex(kByteLevelPattern);
            return;
        }
        const auto* pre_tokenizer = &j["pre_tokenizer"];
        while (pre_tokenizer->value("type", "") == "Sequence") {
            const auto& steps = pre_tokenizer->at("pretokenizers");
            if (!steps.is_array() || steps.size() != 1)
                break;
            pre_tokenizer = &steps.front();
        }
        const auto& pt = *pre_tokenizer;
        const auto pt_type = pt.value("type", "");
        mExplicitByteLevel = pt_type == "ByteLevel" || pt_type == "Sequence";

        if (pt_type == "ByteLevel") {
            if (pt.value("use_regex", true))
                mPreTokenizerPattern = compile_regex(kByteLevelPattern);
            mAddByteLevelPrefixSpace = pt.value("add_prefix_space", false);
        } else if (pt_type == "Sequence") {
            configure_pretokenizer_sequence(pt.at("pretokenizers"));
        } else if (pt_type == "Metaspace") {
            mIsMetaspace = true;
        } else if (!pt_type.empty() && !is_space_split_pre_tokenizer(pt, pt_type)) {
            throw std::runtime_error("Unsupported pre_tokenizer type: " + pt_type);
        }
    }

    DecoderType classify_decoder_type(const nlohmann::json& j) const {
        if (!j.contains("decoder") || j["decoder"].is_null()) {
            return mIsMetaspace ? DecoderType::kMetaspace : DecoderType::kByteLevel;
        }
        std::string dt = j["decoder"].value("type", "");
        if (dt == "ByteLevel")
            return DecoderType::kByteLevel;
        if (dt == "Metaspace")
            return DecoderType::kMetaspace;
        if (dt == "Sequence")
            return DecoderType::kSequence;
        return mIsMetaspace ? DecoderType::kMetaspace : DecoderType::kByteLevel;
    }

    void detect_decoder(const nlohmann::json& j) {
        mDecoderType = classify_decoder_type(j);
        if (mDecoderType == DecoderType::kSequence) {
            parse_sequence_decoder(j["decoder"]);
        }
        // SentencePiece encode: vocab uses ▁ (U+2581) for spaces.
        // Detect by: (1) ▁ in vocabulary, or (2) normalizer prepends ▁.
        static const std::string spiece_marker = "\xe2\x96\x81"; // U+2581
        mIsSentencePiece = !mExplicitByteLevel &&
                           (mTokenToId.count(spiece_marker) > 0 || mSentencePiecePrependAlways);
    }

    void parse_sequence_decoder(const nlohmann::json& decoder) {
        const auto& steps = decoder.at("decoders");
        if (!steps.is_array())
            throw std::runtime_error("falcon_mamba invalid Sequence decoder");
        for (const auto& step : steps) {
            const auto type = step.at("type").get<std::string>();
            if (type == "Replace") {
                auto pattern = step.at("pattern").at("String").get<std::string>();
                if (pattern.empty())
                    throw std::runtime_error(
                        "falcon_mamba requires a nonempty decoder replacement pattern");
                mSequenceDecoder.push_back({DecoderOperation::kReplace, std::move(pattern),
                                            step.at("content").get<std::string>()});
            } else if (type == "ByteFallback") {
                mSequenceDecoder.push_back({DecoderOperation::kByteFallback, {}, {}});
            } else if (type == "Fuse") {
                mSequenceDecoder.push_back({DecoderOperation::kFuse, {}, {}});
            } else if (type == "Strip") {
                auto content = step.at("content").get<std::string>();
                const auto& start = step.at("start");
                const auto& stop = step.at("stop");
                if (icu::UnicodeString::fromUTF8(content).countChar32() != 1 ||
                    !start.is_number_unsigned() || !stop.is_number_unsigned())
                    throw std::runtime_error("falcon_mamba invalid Strip decoder settings");
                mSequenceDecoder.push_back({DecoderOperation::kStrip,
                                            {},
                                            std::move(content),
                                            start.get<size_t>(),
                                            stop.get<size_t>()});
            } else {
                throw std::runtime_error("falcon_mamba unsupported Sequence decoder step: " + type);
            }
        }
    }

    static std::string optional_model_string(const nlohmann::json& model, const char* key) {
        auto it = model.find(key);
        if (it != model.end() && it->is_string())
            return it->get<std::string>();
        return {};
    }

    void parse_tokenizer_json(const char* json_data, std::size_t json_size) {
        nlohmann::json j;
        try {
            j = nlohmann::json::parse(json_data, json_data + json_size);
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("Failed to parse tokenizer.json: ") + e.what());
        }

        if (!j.contains("model"))
            throw std::runtime_error("Invalid tokenizer.json: missing model");
        auto& model = j["model"];
        if (!model.contains("vocab") || !model["vocab"].is_object())
            throw std::runtime_error("Invalid tokenizer.json: model.vocab must be an object");
        if (!model.contains("merges") || !model["merges"].is_array())
            throw std::runtime_error("Invalid tokenizer.json: model.merges must be an array");

        if (model.contains("unk_token") && !model.at("unk_token").is_null())
            throw std::runtime_error(
                "falcon_mamba does not support a configured BPE unknown token");
        mByteFallback = model.value("byte_fallback", false);
        mEndOfWordSuffix = optional_model_string(model, "end_of_word_suffix");
        parse_vocab(j);
        parse_merges(j);
        detect_normalizer(j);
        parse_added_tokens(j);
        parse_post_processor(j);
        detect_pre_tokenizer(j);
        detect_decoder(j);
    }

    // Detect normalizer: check for Prepend (always prepend ▁) vs none
    static bool normalizer_sequence_prepends(const nlohmann::json& norm,
                                             const std::string& norm_type) {
        if (norm_type != "Sequence" || !norm.contains("normalizers"))
            return false;
        for (auto& sub : norm["normalizers"]) {
            if (sub.value("type", "") == "Prepend")
                return true;
        }
        return false;
    }

    static bool normalizer_replaces_space_with_sentence_piece(const nlohmann::json& norm,
                                                              const std::string& norm_type) {
        if (norm_type == "Sequence" && norm.contains("normalizers")) {
            for (const auto& sub : norm["normalizers"]) {
                if (normalizer_replaces_space_with_sentence_piece(sub, sub.value("type", ""))) {
                    return true;
                }
            }
            return false;
        }
        if (norm_type != "Replace")
            return false;
        if (!norm.contains("pattern") || !norm["pattern"].contains("String"))
            return false;
        if (norm["pattern"]["String"].get<std::string>() != " ")
            return false;
        return norm.value("content", "") == "\xe2\x96\x81";
    }

    void detect_normalizer(const nlohmann::json& j) {
        if (!j.contains("normalizer") || j["normalizer"].is_null())
            return;
        auto& norm = j["normalizer"];
        std::string norm_type = norm.value("type", "");
        detect_text_normalizers(norm);
        if (normalizer_sequence_prepends(norm, norm_type)) {
            mSentencePiecePrependAlways = true;
        } else if (normalizer_replaces_space_with_sentence_piece(norm, norm_type)) {
            // Gemma replaces spaces with ▁ but does not prepend ▁ to the
            // first token. Preserve the old prepend-if-missing behavior for
            // Metaspace-style SentencePiece models.
            mSentencePiecePrependIfMissing = false;
        }
    }

    void detect_text_normalizers(const nlohmann::json& normalizer) {
        const std::string type = normalizer.value("type", "");
        if (type == "Sequence" && normalizer.contains("normalizers")) {
            for (const auto& child : normalizer["normalizers"]) {
                detect_text_normalizers(child);
            }
            return;
        }
        if (type == "Lowercase") {
            mNormalizeLowercase = true;
            return;
        }
        if (type == "Replace" && normalizer.contains("pattern") &&
            normalizer["pattern"].contains("Regex") &&
            normalizer["pattern"]["Regex"].get<std::string>() == "\\s+" &&
            normalizer.value("content", "") == " ") {
            mNormalizeWhitespace = true;
        }
    }

    // Parse post_processor to extract BOS/EOS tokens for add_special_tokens
    void parse_post_processor(const nlohmann::json& j) {
        if (!j.contains("post_processor") || j["post_processor"].is_null())
            return;
        auto& pp = j["post_processor"];
        std::string pp_type = pp.value("type", "");

        if (pp_type == "TemplateProcessing") {
            parse_template_post_processor(pp);
        } else if (pp_type == "Sequence") {
            parse_sequence_post_processor(pp);
        } else if (pp_type == "RobertaProcessing") {
            parse_roberta_post_processor(pp);
        }
        // ByteLevel post_processor doesn't add tokens, nothing to do
    }

    // Iterate Sequence post_processor's processors array to find TemplateProcessing
    void parse_sequence_post_processor(const nlohmann::json& pp) {
        if (!pp.contains("processors"))
            return;
        for (auto& sub : pp["processors"]) {
            if (sub.value("type", "") == "TemplateProcessing") {
                parse_template_post_processor(sub);
                return; // first TemplateProcessing wins
            }
        }
    }

    // RobertaProcessing: {"type":"RobertaProcessing","cls":["<s>",0],"sep":["</s>",2],...}
    void parse_roberta_post_processor(const nlohmann::json& pp) {
        if (pp.contains("cls") && pp["cls"].is_array() && pp["cls"].size() >= 2) {
            int32_t cls_id = pp["cls"][1].get<int32_t>();
            mPostBosIds.push_back(cls_id);
        }
        if (pp.contains("sep") && pp["sep"].is_array() && pp["sep"].size() >= 2) {
            int32_t sep_id = pp["sep"][1].get<int32_t>();
            mPostEosIds.push_back(sep_id);
        }
    }

    void append_template_special_ids(const nlohmann::json& mapping, const nlohmann::json& entry,
                                     std::vector<int32_t>& destination) const {
        const auto alias = entry.at("SpecialToken").at("id").get<std::string>();
        const auto& ids = mapping.at(alias).at("ids");
        if (!ids.is_array() || ids.empty())
            throw std::runtime_error("falcon_mamba invalid template special token IDs");
        for (const auto& id : ids) {
            if (!id.is_number_integer() || id < 0 || id >= mVocab.size() ||
                mVocab[id.get<size_t>()].empty())
                throw std::runtime_error("falcon_mamba template special token ID is out of range");
            destination.push_back(id.get<int32_t>());
        }
    }

    void parse_template_post_processor(const nlohmann::json& pp) {
        const auto& entries = pp.at("single");
        const auto& mapping = pp.at("special_tokens");
        if (!entries.is_array() || !mapping.is_object())
            throw std::runtime_error("falcon_mamba invalid single-input template");
        bool seen_sequence = false;
        for (const auto& entry : entries) {
            if (entry.contains("Sequence")) {
                if (std::exchange(seen_sequence, true) || entry.at("Sequence").at("id") != "A")
                    throw std::runtime_error(
                        "falcon_mamba requires one input in the single template");
            } else {
                append_template_special_ids(mapping, entry,
                                            seen_sequence ? mPostEosIds : mPostBosIds);
            }
        }
        if (!seen_sequence)
            throw std::runtime_error("falcon_mamba template has no input sequence");
    }

    // ─── Data members ───

    std::vector<std::string> mVocab;
    std::unordered_map<std::string, int32_t> mTokenToId;

    struct PairHash {
        size_t operator()(const std::pair<std::string, std::string>& p) const {
            size_t h1 = std::hash<std::string>{}(p.first);
            size_t h2 = std::hash<std::string>{}(p.second);
            return h1 ^ (h2 * 0x9e3779b97f4a7c15ULL + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
        }
    };

    std::unordered_map<std::pair<std::string, std::string>, int, PairHash> mMergeRank;

    std::unordered_set<int32_t> mSpecialIds;
    std::vector<AddedToken> mAddedTokenPatterns;
    std::vector<AddedToken> mNormalizedAddedTokenPatterns;

    bool mAddSpecialTokens = false;
    bool mIsMetaspace = false; // Set by detect_pre_tokenizer.
    bool mIsSentencePiece = false;
    bool mSentencePiecePrependAlways =
        false; // true for Normalizer Prepend, false for Metaspace first
    bool mSentencePiecePrependIfMissing = true;
    bool mByteFallback = false;
    bool mNormalizeLowercase = false;
    bool mNormalizeWhitespace = false;
    std::string mEndOfWordSuffix;

    // Post-processor: BOS/EOS token IDs to add when add_special_tokens=true
    // Vectors to support multiple BOS/EOS tokens (e.g. GLM-4: [gMASK] + <sop>)
    std::vector<int32_t> mPostBosIds;
    std::vector<int32_t> mPostEosIds;
    std::unique_ptr<icu::RegexPattern> mPreTokenizerPattern;
    std::unique_ptr<icu::RegexPattern> mCheckpointPunctuationPattern;
    std::unique_ptr<icu::RegexPattern> mCheckpointNumberPattern;
    std::unique_ptr<icu::RegexPattern> mCheckpointDigitPattern;

    bool mExplicitByteLevel{false};
    bool mAddByteLevelPrefixSpace{false};
    DecoderType mDecoderType = DecoderType::kByteLevel;

    std::vector<DecoderStep> mSequenceDecoder;
};

} // namespace

std::unique_ptr<ITokenizer> CreateBpeTokenizer(const char* tokenizer_json_data,
                                               std::size_t tokenizer_json_size,
                                               bool add_special_tokens) {
    return BpeTokenizer::Create(tokenizer_json_data, tokenizer_json_size, add_special_tokens);
}

} // namespace trtmc::falcon_mamba
