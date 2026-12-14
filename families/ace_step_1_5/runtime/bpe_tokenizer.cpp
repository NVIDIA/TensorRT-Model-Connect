/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ace_step_1_5/runtime/tokenizer.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::ace_step_1_5 {
namespace {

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

inline char32_t read_utf8(const char*& p, const char* end) {
    if (p >= end)
        return 0xFFFD;
    unsigned char c = static_cast<unsigned char>(*p);
    if (c < 0x80) {
        ++p;
        return c;
    }
    const auto left = end - p;
    if ((c & 0xE0) == 0xC0 && left >= 2) {
        char32_t cp =
            (static_cast<char32_t>(c & 0x1F) << 6) | (static_cast<unsigned char>(p[1]) & 0x3F);
        p += 2;
        return cp;
    }
    if ((c & 0xF0) == 0xE0 && left >= 3) {
        char32_t cp = (static_cast<char32_t>(c & 0x0F) << 12) |
                      (static_cast<char32_t>(static_cast<unsigned char>(p[1]) & 0x3F) << 6) |
                      (static_cast<unsigned char>(p[2]) & 0x3F);
        p += 3;
        return cp;
    }
    if ((c & 0xF8) == 0xF0 && left >= 4) {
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

struct ByteEncoderTables {
    std::string byte_to_utf8[256];
    std::unordered_map<char32_t, uint8_t> cp_to_byte;

    ByteEncoderTables() {
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b)
            direct[b] = true;
        for (int b = 161; b <= 172; ++b)
            direct[b] = true;
        for (int b = 174; b <= 255; ++b)
            direct[b] = true;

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

namespace pretok {

inline bool is_letter(char32_t cp) {
    return (U_GET_GC_MASK(static_cast<UChar32>(cp)) & U_GC_L_MASK) != 0;
}

inline bool is_digit(char32_t cp) {
    return (U_GET_GC_MASK(static_cast<UChar32>(cp)) & U_GC_N_MASK) != 0;
}

inline bool is_whitespace(char32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == 0x0B || cp == 0x0C ||
           cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
           cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

inline bool is_newline(char32_t cp) {
    return cp == '\n' || cp == '\r';
}

inline void scan_letters(const char*& p, const char* end) {
    while (p < end) {
        const char* peek = p;
        if (!is_letter(read_utf8(peek, end)))
            break;
        p = peek;
    }
}

inline void scan_others(const char*& p, const char* end) {
    while (p < end) {
        const char* peek = p;
        char32_t nc = read_utf8(peek, end);
        if (is_whitespace(nc) || is_letter(nc) || is_digit(nc))
            break;
        p = peek;
    }
}

inline void scan_newlines(const char*& p, const char* end) {
    while (p < end) {
        const char* peek = p;
        if (!is_newline(read_utf8(peek, end)))
            break;
        p = peek;
    }
}

inline void scan_newline_chunk(char32_t first_cp, const char*& p, const char* end) {
    const char* last_newline = is_newline(first_cp) ? p : nullptr;
    const char* scan = p;
    while (scan < end) {
        const auto cp = read_utf8(scan, end);
        if (!is_whitespace(cp))
            break;
        if (is_newline(cp))
            last_newline = scan;
    }
    if (last_newline)
        p = last_newline;
}

inline void emit_whitespace_leave_last(const char*& p, const char* end, const char* start,
                                       std::vector<std::string>& result) {
    const char* last_ws_start = start;
    while (p < end) {
        const char* peek = p;
        char32_t nc = read_utf8(peek, end);
        if (!is_whitespace(nc))
            break;
        last_ws_start = p;
        p = peek;
    }
    if (p < end && last_ws_start > start) {
        p = last_ws_start;
    }
    result.emplace_back(start, p);
}

inline bool is_two_char_contraction(char32_t c1, char32_t c2) {
    return (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l');
}

inline char32_t contraction_case(char32_t cp) {
    if (cp >= 'A' && cp <= 'Z')
        return cp + ('a' - 'A');
    return cp == 0x17F ? 's' : cp;
}

inline int match_contraction_suffix(const char* p, const char* end) {
    if (p >= end)
        return 0;
    const char* next = p;
    const auto c = contraction_case(read_utf8(next, end));
    if (c == 's' || c == 't' || c == 'm' || c == 'd')
        return static_cast<int>(next - p);
    if (next < end && is_two_char_contraction(c, contraction_case(read_utf8(next, end))))
        return static_cast<int>(next - p);
    return 0;
}

inline bool try_contraction(char32_t cp, const char*& p, const char* end, const char* start,
                            std::vector<std::string>& result) {
    if (cp != '\'')
        return false;
    const int suffix = match_contraction_suffix(p, end);
    if (suffix == 0)
        return false;
    p += suffix;
    result.emplace_back(start, p);
    return true;
}

inline bool try_prefix_run(char32_t cp, const char*& p, const char* end, const char* start,
                           std::vector<std::string>& result) {
    if (p >= end || is_newline(cp) || is_letter(cp) || is_digit(cp))
        return false;
    const char* after_prefix = p;
    const char32_t next_cp = read_utf8(p, end);
    if (is_letter(next_cp)) {
        scan_letters(p, end);
    } else if (cp == ' ' && !is_digit(next_cp) && !is_whitespace(next_cp)) {
        scan_others(p, end);
        scan_newlines(p, end);
    } else {
        p = after_prefix;
        return false;
    }
    result.emplace_back(start, p);
    return true;
}

inline bool has_newline_in_ws(char32_t first_cp, const char* p, const char* end) {
    if (is_newline(first_cp))
        return true;
    const char* scan = p;
    while (scan < end) {
        const char* peek = scan;
        char32_t nc = read_utf8(peek, end);
        if (!is_whitespace(nc))
            break;
        if (is_newline(nc))
            return true;
        scan = peek;
    }
    return false;
}

inline bool try_whitespace_run(char32_t cp, const char*& p, const char* end, const char* start,
                               std::vector<std::string>& result) {
    if (!is_whitespace(cp))
        return false;
    if (has_newline_in_ws(cp, p, end)) {
        scan_newline_chunk(cp, p, end);
        result.emplace_back(start, p);
    } else {
        emit_whitespace_leave_last(p, end, start, result);
    }
    return true;
}

std::vector<std::string> pre_tokenize(const std::string& text) {
    std::vector<std::string> result;
    const char* p = text.data();
    const char* end = p + text.size();
    while (p < end) {
        const char* start = p;
        const char32_t cp = read_utf8(p, end);
        if (try_contraction(cp, p, end, start, result) ||
            try_prefix_run(cp, p, end, start, result) ||
            try_whitespace_run(cp, p, end, start, result)) {
            continue;
        }
        if (is_letter(cp)) {
            scan_letters(p, end);
        } else if (!is_digit(cp)) {
            scan_others(p, end);
            scan_newlines(p, end);
        }
        result.emplace_back(start, p);
    }
    return result;
}

} // namespace pretok

class BpeTokenizer final : public ITokenizer {
  public:
    static std::unique_ptr<BpeTokenizer> Create(const char* tokenizer_json_data,
                                                std::size_t tokenizer_json_size,
                                                std::int32_t vocab_limit) {
        if (vocab_limit <= 0)
            throw std::invalid_argument("the tokenizer needs the decoder vocabulary size");
        auto tokenizer = std::unique_ptr<BpeTokenizer>(new BpeTokenizer());
        tokenizer->mVocabLimit = vocab_limit;
        try {
            tokenizer->parse_tokenizer_json(tokenizer_json_data, tokenizer_json_size);
        } catch (const nlohmann::json::exception& error) {
            throw std::runtime_error(std::string("tokenizer.json is malformed: ") + error.what());
        }
        return tokenizer;
    }

    std::vector<int32_t> encode(const std::string& text, size_t limit) const override {
        std::vector<int32_t> result;
        if (text.empty())
            return result;
        if (text.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
            utf8_lossy(text) != text)
            throw std::invalid_argument("tokenizer input must be valid UTF-8 below 2 GiB");

        auto segments = split_added_tokens(text);
        for (const auto& seg : segments) {
            if (seg.added_id >= 0)
                result.push_back(seg.added_id);
            else
                encode_bytelevel(nfc(seg.text), result, limit);
            if (result.size() > limit)
                throw std::invalid_argument("ACE-Step 1.5 tokenizer exceeded the prompt budget");
        }

        return result;
    }

    std::string decode(const std::vector<int32_t>& ids) const override {
        return utf8_lossy(byte_level_bytes(ids));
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

    static std::string nfc(const std::string& text) {
        UErrorCode status = U_ZERO_ERROR;
        const auto* normalizer = icu::Normalizer2::getNFCInstance(status);
        if (U_FAILURE(status))
            throw std::runtime_error("cannot initialize NFC normalization");
        const auto source =
            icu::UnicodeString::fromUTF8(icu::StringPiece(text.data(), text.size()));
        if (normalizer->isNormalized(source, status) && U_SUCCESS(status))
            return text;
        status = U_ZERO_ERROR;
        icu::UnicodeString normalized;
        normalizer->normalize(source, normalized, status);
        if (U_FAILURE(status))
            throw std::runtime_error("cannot NFC-normalize tokenizer input");
        std::string result;
        normalized.toUTF8String(result);
        return result;
    }

    struct Segment {
        std::string text;
        int32_t added_id;
    };

    std::pair<int32_t, size_t> find_longest_added_token(const std::string& text, size_t pos) const {
        if (text[pos] != '<')
            return {-1, 0};
        int32_t best_id = -1;
        size_t best_len = 0;
        for (const auto& [content, id] : mAddedTokenPatterns) {
            if (pos + content.size() <= text.size() && content.size() > best_len &&
                text.compare(pos, content.size(), content) == 0) {
                best_id = id;
                best_len = content.size();
            }
        }
        return {best_id, best_len};
    }

    std::vector<Segment> split_added_tokens(const std::string& text) const {
        std::vector<Segment> segments;
        if (mAddedTokenPatterns.empty()) {
            segments.push_back({text, -1});
            return segments;
        }
        size_t pos = 0;
        while (pos < text.size()) {
            auto [best_id, best_len] = find_longest_added_token(text, pos);
            if (best_id >= 0) {
                segments.push_back({text.substr(pos, best_len), best_id});
                pos += best_len;
            } else {
                if (segments.empty() || segments.back().added_id >= 0) {
                    segments.push_back({"", -1});
                }
                segments.back().text.push_back(text[pos]);
                ++pos;
            }
        }
        return segments;
    }

    void encode_bytelevel(const std::string& text, std::vector<int32_t>& result,
                          size_t limit) const {
        for (const auto& word : pretok::pre_tokenize(text)) {
            auto tokens = apply_merges(byte_encode(word));
            if (tokens.size() > limit - result.size())
                throw std::invalid_argument("ACE-Step 1.5 tokenizer exceeded the prompt budget");
            for (const auto& token : tokens)
                result.push_back(mTokenToId.at(token));
        }
    }

    std::string byte_level_bytes(const std::vector<int32_t>& ids) const {
        const auto& tables = byte_tables();
        std::string bytes;
        for (int32_t id : ids) {
            if (mSpecialIds.count(id) || id < 0 || static_cast<size_t>(id) >= mVocab.size())
                continue;
            const std::string& token = mVocab[id];
            std::string mapped;
            bool every_character_mapped = true;
            for (size_t pos = 0; pos < token.size() && every_character_mapped;) {
                const auto it = tables.cp_to_byte.find(utf8_to_char32(token, pos));
                if (it == tables.cp_to_byte.end())
                    every_character_mapped = false;
                else
                    mapped.push_back(static_cast<char>(it->second));
            }
            bytes += every_character_mapped ? mapped : token;
        }
        return bytes;
    }

    static std::vector<std::string> byte_encode(const std::string& text) {
        const auto& tables = byte_tables();
        std::vector<std::string> result;
        result.reserve(text.size());
        for (unsigned char byte : text) {
            result.push_back(tables.byte_to_utf8[byte]);
        }
        return result;
    }

    static std::string utf8_lossy(const std::string& bytes) {
        static const char kReplacement[] = "\xEF\xBF\xBD";
        const auto* data = reinterpret_cast<const unsigned char*>(bytes.data());
        const std::size_t size = bytes.size();
        std::string result;
        result.reserve(size);
        std::size_t i = 0;
        while (i < size) {
            const unsigned char lead = data[i];
            if (lead < 0x80) {
                result.push_back(static_cast<char>(lead));
                ++i;
                continue;
            }
            std::size_t continuations = 0;
            unsigned char low = 0x80;
            unsigned char high = 0xBF;
            if (lead >= 0xC2 && lead <= 0xDF) {
                continuations = 1;
            } else if (lead == 0xE0) {
                continuations = 2;
                low = 0xA0;
            } else if ((lead >= 0xE1 && lead <= 0xEC) || lead == 0xEE || lead == 0xEF) {
                continuations = 2;
            } else if (lead == 0xED) {
                continuations = 2;
                high = 0x9F;
            } else if (lead == 0xF0) {
                continuations = 3;
                low = 0x90;
            } else if (lead >= 0xF1 && lead <= 0xF3) {
                continuations = 3;
            } else if (lead == 0xF4) {
                continuations = 3;
                high = 0x8F;
            } else {
                result += kReplacement;
                ++i;
                continue;
            }
            std::size_t next = i + 1;
            bool complete = true;
            for (std::size_t k = 0; k < continuations; ++k, ++next) {
                const unsigned char lower = k == 0 ? low : 0x80;
                const unsigned char upper = k == 0 ? high : 0xBF;
                if (next >= size || data[next] < lower || data[next] > upper) {
                    complete = false;
                    break;
                }
            }
            if (complete) {
                result.append(bytes, i, continuations + 1);
            } else {
                result += kReplacement;
            }
            i = next;
        }
        return result;
    }

    std::vector<std::string> apply_merges(std::vector<std::string> tokens) const {
        using Entry = std::tuple<int, size_t, size_t>;
        std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> pending;
        const auto end = tokens.size();
        if (end < 2)
            return tokens;

        std::vector<size_t> next(end), prev(end), revision(end);
        for (size_t i = 0; i < end; ++i) {
            next[i] = i + 1;
            prev[i] = i == 0 ? end : i - 1;
        }
        const auto add_edge = [&](size_t left) {
            if (left == end || next[left] == end)
                return;
            const auto it = mMergeRank.find({tokens[left], tokens[next[left]]});
            if (it != mMergeRank.end())
                pending.emplace(it->second, left, revision[left]);
        };
        for (size_t i = 0; i + 1 < end; ++i)
            add_edge(i);
        while (!pending.empty()) {
            const auto [rank, left, expected_revision] = pending.top();
            pending.pop();
            if (revision[left] != expected_revision)
                continue;
            const auto right = next[left];
            tokens[left] += tokens[right];
            next[left] = next[right];
            if (next[left] != end)
                prev[next[left]] = left;
            ++revision[left];
            ++revision[right];
            add_edge(left);
            if (prev[left] != end) {
                ++revision[prev[left]];
                add_edge(prev[left]);
            }
        }
        std::vector<std::string> result;
        for (size_t i = 0; i != end; i = next[i])
            result.push_back(std::move(tokens[i]));
        return result;
    }

    void parse_vocab(const nlohmann::json& j) {
        const auto& vocab_obj = j["model"]["vocab"];
        std::int64_t highest = -1;
        for (const auto& [token, id] : vocab_obj.items()) {
            if (!id.is_number_integer() || id.get<std::int64_t>() < 0 ||
                id.get<std::int64_t>() >= mVocabLimit)
                throw std::runtime_error("tokenizer.json token " + token + " has id " + id.dump() +
                                         ", outside the decoder vocabulary of " +
                                         std::to_string(mVocabLimit));
            highest = std::max(highest, id.get<std::int64_t>());
        }
        if (static_cast<size_t>(highest + 1) != vocab_obj.size())
            throw std::runtime_error(
                "ACE-Step 1.5 tokenizer requires contiguous base vocabulary IDs");
        mVocab.resize(vocab_obj.size());
        std::vector<bool> taken(static_cast<size_t>(highest + 1), false);
        for (const auto& [token, id] : vocab_obj.items()) {
            const auto token_id = id.get<int32_t>();
            if (taken[static_cast<size_t>(token_id)])
                throw std::runtime_error("tokenizer.json vocabulary id " +
                                         std::to_string(token_id) +
                                         " is used by more than one token");
            taken[static_cast<size_t>(token_id)] = true;
            mVocab[static_cast<size_t>(token_id)] = token;
            mTokenToId[token] = token_id;
        }
        for (const auto& byte : byte_tables().byte_to_utf8) {
            if (mTokenToId.count(byte) == 0)
                throw std::runtime_error("ACE-Step 1.5 tokenizer is missing a ByteLevel symbol");
        }
    }

    void parse_merges(const nlohmann::json& j) {
        const auto& merges_arr = j["model"]["merges"];
        const auto reject = [](const nlohmann::json& entry, const char* why) {
            throw std::runtime_error("tokenizer.json merge " + entry.dump() +
                                     " is not supported: " + why);
        };
        const bool strings = !merges_arr.empty() && merges_arr[0].is_string();
        mMergeRank.reserve(merges_arr.size());
        int rank = 0;
        for (const auto& entry : merges_arr) {
            std::string first, second;
            if (strings) {
                if (!entry.is_string())
                    reject(entry, "the table mixes two entry formats");
                const auto text = entry.get<std::string>();
                if (text.rfind("#version", 0) == 0)
                    continue;
                const auto space = text.find(' ');
                if (space == std::string::npos || text.find(' ', space + 1) != std::string::npos)
                    reject(entry, "not two parts around one space");
                first = text.substr(0, space);
                second = text.substr(space + 1);
            } else {
                if (!entry.is_array() || entry.size() != 2 || !entry[0].is_string() ||
                    !entry[1].is_string())
                    reject(entry, "not a pair of strings");
                first = entry[0].get<std::string>();
                second = entry[1].get<std::string>();
            }
            if (mTokenToId.count(first) == 0 || mTokenToId.count(second) == 0 ||
                mTokenToId.count(first + second) == 0)
                reject(entry, "an operand or the result is outside the vocabulary");
            if (!mMergeRank.emplace(std::make_pair(std::move(first), std::move(second)), rank++)
                     .second)
                reject(entry, "duplicate pair");
        }
    }

    void parse_added_tokens(const nlohmann::json& j, std::int32_t template_eos_id) {
        if (!j.contains("added_tokens"))
            throw std::runtime_error("missing ACE-Step 1.5 special end-of-text added token");
        const auto& tokens = j.at("added_tokens");
        if (!tokens.is_array())
            throw std::runtime_error("tokenizer.json added_tokens must be a list");
        std::int64_t next_id = static_cast<std::int64_t>(mTokenToId.size());
        std::unordered_set<std::string> assigned;
        bool eos_special = false;
        for (const auto& tok : tokens) {
            const auto content_field = tok.is_object() ? tok.find("content") : tok.end();
            const auto id_field = tok.is_object() ? tok.find("id") : tok.end();
            if (content_field == tok.end() || !content_field->is_string() ||
                id_field == tok.end() || !id_field->is_number_integer())
                throw std::runtime_error(
                    "tokenizer.json added token needs a string content and an integer id");
            for (const char* option : {"lstrip", "rstrip", "single_word", "normalized"}) {
                const auto it = tok.find(option);
                if (it == tok.end() || !it->is_boolean() || it->get<bool>())
                    unsupported("added token option", tok);
            }
            const auto special_field = tok.find("special");
            if (special_field == tok.end() || !special_field->is_boolean())
                unsupported("added token special", tok);
            const std::string content = content_field->get<std::string>();
            if (content.size() < 3 || content.front() != '<' || content.back() != '>')
                throw std::runtime_error(
                    "ACE-Step 1.5 added tokens must be delimited by angle brackets");
            const std::int64_t raw_id = id_field->get<std::int64_t>();
            if (raw_id < 0 || raw_id >= mVocabLimit)
                throw std::runtime_error(
                    "tokenizer.json added token " + content + " has id " + std::to_string(raw_id) +
                    ", outside the decoder vocabulary of " + std::to_string(mVocabLimit));
            std::int64_t expected = next_id;
            if (!assigned.insert(content).second)
                throw std::runtime_error("duplicate ACE-Step 1.5 added token: " + content);
            if (const auto row = mTokenToId.find(content); row != mTokenToId.end())
                expected = row->second;
            else
                ++next_id;
            if (raw_id != expected)
                throw std::runtime_error(
                    "tokenizer.json added token " + content + " has id " + std::to_string(raw_id) +
                    ", but the reference assigns it " + std::to_string(expected));
            const auto id = static_cast<int32_t>(raw_id);

            if (static_cast<size_t>(id) >= mVocab.size()) {
                mVocab.resize(static_cast<size_t>(id) + 1);
            }
            mVocab[id] = content;
            mTokenToId[content] = id;

            if (special_field->get<bool>())
                mSpecialIds.insert(id);
            if (content == "<|endoftext|>") {
                if (id != template_eos_id || !special_field->get<bool>())
                    throw std::runtime_error("invalid ACE-Step 1.5 end-of-text added token");
                eos_special = true;
            }
            mAddedTokenPatterns.push_back({content, id});
        }
        if (!eos_special)
            throw std::runtime_error("missing ACE-Step 1.5 special end-of-text added token");
        std::sort(mAddedTokenPatterns.begin(), mAddedTokenPatterns.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    }

    void parse_tokenizer_json(const char* json_data, std::size_t json_size) {
        if (json_data == nullptr || std::memchr(json_data, '\0', json_size) != nullptr)
            throw std::runtime_error("Failed to parse tokenizer.json: embedded NUL byte");
        nlohmann::json j;
        try {
            std::vector<std::unordered_set<std::string>> keys;
            j = nlohmann::json::parse(
                json_data, json_data + json_size,
                [&](int, nlohmann::json::parse_event_t event, nlohmann::json& value) {
                    if (event == nlohmann::json::parse_event_t::object_start)
                        keys.emplace_back();
                    else if (event == nlohmann::json::parse_event_t::object_end)
                        keys.pop_back();
                    else if (event == nlohmann::json::parse_event_t::key &&
                             !keys.back().insert(value.get<std::string>()).second)
                        throw std::invalid_argument("an object repeats a key");
                    return true;
                });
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

        const std::int32_t template_eos_id = check_supported_layout(j);
        parse_vocab(j);
        parse_merges(j);
        parse_added_tokens(j, template_eos_id);
    }

    // Qwen3 pre-tokenizer Split regex (Qwen/Qwen3-Embedding-0.6B, Apache-2.0; see ../NOTICE).
    static constexpr const char* kQwenSplitPattern =
        R"re((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)re";

    [[noreturn]] static void unsupported(const char* part, const nlohmann::json& value) {
        throw std::runtime_error(std::string("tokenizer.json ") + part +
                                 " is not supported: " + value.dump());
    }

    static bool flag(const nlohmann::json& object, const char* key, bool fallback) {
        const auto it = object.find(key);
        if (it == object.end() || it->is_null())
            return fallback;
        if (!it->is_boolean())
            unsupported(key, *it);
        return it->get<bool>();
    }

    static bool empty_string(const nlohmann::json& object, const char* key) {
        const auto it = object.find(key);
        return it == object.end() || it->is_null() ||
               (it->is_string() && it->get<std::string>().empty());
    }

    static bool is_byte_level(const nlohmann::json& object) {
        auto is_false = [&](const char* key) {
            const auto it = object.find(key);
            return it != object.end() && it->is_boolean() && !it->get<bool>();
        };
        return object.is_object() && object.value("type", "") == "ByteLevel" &&
               is_false("add_prefix_space") && is_false("trim_offsets") && is_false("use_regex");
    }

    std::int32_t check_supported_layout(const nlohmann::json& j) const {
        if (j.value("version", std::string{}) != "1.0")
            throw std::runtime_error("ACE-Step 1.5 tokenizer requires version 1.0");
        const auto normalizer = j.value("normalizer", nlohmann::json());
        if (normalizer != nlohmann::json{{"type", "NFC"}})
            unsupported("normalizer", normalizer);
        for (const char* field : {"truncation", "padding"}) {
            if (j.contains(field) && !j[field].is_null())
                unsupported(field, j[field]);
        }
        const auto post = j.value("post_processor", nlohmann::json());
        const nlohmann::json single = nlohmann::json::parse(R"([
            {"Sequence": {"id": "A", "type_id": 0}},
            {"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}}
        ])");
        const nlohmann::json pair = nlohmann::json::parse(R"([
            {"Sequence": {"id": "A", "type_id": 0}},
            {"Sequence": {"id": "B", "type_id": 0}},
            {"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}}
        ])");
        const auto has_integer_type_ids = [](const nlohmann::json& ops) {
            if (!ops.is_array())
                return false;
            for (const auto& entry : ops) {
                if (!entry.is_object() || entry.size() != 1)
                    return false;
                const auto it = entry.begin();
                const auto& body = it.value();
                if (!body.is_object() || !body.contains("type_id") ||
                    !body["type_id"].is_number_integer())
                    return false;
            }
            return true;
        };
        std::int64_t template_eos_id = -1;
        bool valid_post = false;
        if (post.is_object() && post.value("type", "") == "Sequence" &&
            post.contains("processors") && post["processors"].is_array() &&
            post["processors"].size() == 2 && is_byte_level(post["processors"][0]) &&
            post["processors"][1].is_object() &&
            post["processors"][1].value("type", "") == "TemplateProcessing" &&
            post["processors"][1].value("single", nlohmann::json()) == single &&
            post["processors"][1].value("pair", nlohmann::json()) == pair &&
            has_integer_type_ids(post["processors"][1]["single"]) &&
            has_integer_type_ids(post["processors"][1]["pair"]) &&
            post["processors"][1].contains("special_tokens") &&
            post["processors"][1]["special_tokens"].is_object() &&
            post["processors"][1]["special_tokens"].contains("<|endoftext|>")) {
            const auto& eos_obj = post["processors"][1]["special_tokens"]["<|endoftext|>"];
            if (eos_obj.is_object() && eos_obj.contains("ids") && eos_obj["ids"].is_array() &&
                eos_obj["ids"].size() == 1 && eos_obj["ids"][0].is_number_integer()) {
                template_eos_id = eos_obj["ids"][0].get<std::int64_t>();
                const nlohmann::json eos_record = {
                    {"id", "<|endoftext|>"},
                    {"ids", nlohmann::json::array({template_eos_id})},
                    {"tokens", nlohmann::json::array({"<|endoftext|>"})},
                };
                valid_post =
                    template_eos_id >= 0 && template_eos_id < mVocabLimit && eos_obj == eos_record;
            }
        }
        if (!valid_post)
            unsupported("post_processor", post);
        const auto pre = j.value("pre_tokenizer", nlohmann::json());
        const auto steps = pre.is_object() && pre.value("type", "") == "Sequence"
                               ? pre.value("pretokenizers", nlohmann::json())
                               : nlohmann::json();
        const bool qwen = steps.is_array() && steps.size() == 2 && steps[0].is_object() &&
                          steps[1].is_object() && steps[0].value("type", "") == "Split" &&
                          steps[0].contains("pattern") && steps[0]["pattern"].is_object() &&
                          steps[0]["pattern"].value("Regex", "") == kQwenSplitPattern &&
                          steps[0].value("behavior", "") == "Isolated" &&
                          steps[0].contains("invert") && steps[0]["invert"].is_boolean() &&
                          !steps[0]["invert"].get<bool>() && is_byte_level(steps[1]);
        if (!qwen)
            unsupported("pre_tokenizer", pre);
        const auto decoder = j.value("decoder", nlohmann::json());
        if (!is_byte_level(decoder))
            unsupported("decoder", decoder);
        const auto& model = j["model"];
        if (model.value("type", "") != "BPE" || flag(model, "byte_fallback", false) ||
            flag(model, "ignore_merges", false) || flag(model, "fuse_unk", false) ||
            !model.value("dropout", nlohmann::json()).is_null() ||
            !model.value("unk_token", nlohmann::json()).is_null() ||
            !empty_string(model, "continuing_subword_prefix") ||
            !empty_string(model, "end_of_word_suffix")) {
            auto settings = model;
            settings.erase("vocab");
            settings.erase("merges");
            unsupported("model", settings);
        }
        return static_cast<std::int32_t>(template_eos_id);
    }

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
    std::vector<std::pair<std::string, int32_t>> mAddedTokenPatterns;
    std::int64_t mVocabLimit = 0;
};

} // namespace

std::unique_ptr<ITokenizer> CreateBpeTokenizer(const char* tokenizer_json_data,
                                               std::size_t tokenizer_json_size,
                                               std::int32_t vocab_limit) {
    return BpeTokenizer::Create(tokenizer_json_data, tokenizer_json_size, vocab_limit);
}

} // namespace trtmc::ace_step_1_5
