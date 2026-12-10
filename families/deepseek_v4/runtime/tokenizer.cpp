/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deepseek_v4/runtime/tokenizer.h"

#include <algorithm>
#include <array>
#include <climits>
#include <functional>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <unicode/regex.h>
#include <unicode/utf8.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace trtmc::deepseek_v4 {

namespace {

// Split patterns from deepseek-ai/DeepSeek-V4-Flash-0731 tokenizer.json.
constexpr std::string_view kPatterns[] = {
    "\\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|"
    "[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|"
    "\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
};

char32_t decode_utf8(std::string_view s, std::size_t i, std::size_t& length) {
    const auto b0 = static_cast<unsigned char>(s[i]);
    const auto cont = [&](std::size_t k) {
        return i + k < s.size() && (static_cast<unsigned char>(s[i + k]) & 0xC0) == 0x80;
    };
    if (b0 < 0x80) {
        length = 1;
        return b0;
    }
    if ((b0 & 0xE0) == 0xC0 && cont(1)) {
        length = 2;
        return ((b0 & 0x1FU) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3FU);
    }
    if ((b0 & 0xF0) == 0xE0 && cont(1) && cont(2)) {
        length = 3;
        return ((b0 & 0x0FU) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3FU) << 6) |
               (static_cast<unsigned char>(s[i + 2]) & 0x3FU);
    }
    if ((b0 & 0xF8) == 0xF0 && cont(1) && cont(2) && cont(3)) {
        length = 4;
        return ((b0 & 0x07U) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3FU) << 12) |
               ((static_cast<unsigned char>(s[i + 2]) & 0x3FU) << 6) |
               (static_cast<unsigned char>(s[i + 3]) & 0x3FU);
    }
    length = 1;
    return b0;
}

void append_utf8(std::string& out, char32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

std::string utf8_lossy(std::string_view bytes) {
    std::string out;
    out.reserve(bytes.size());
    for (std::size_t i = 0; i < bytes.size();) {
        const auto lead = static_cast<unsigned char>(bytes[i]);
        const std::size_t length = lead < 0x80                    ? 1
                                   : lead >= 0xC2 && lead <= 0xDF ? 2
                                   : lead >= 0xE0 && lead <= 0xEF ? 3
                                   : lead >= 0xF0 && lead <= 0xF4 ? 4
                                                                  : 0;
        std::size_t valid = length == 0 ? 0 : 1;
        for (std::size_t j = 1; valid == j && j < length && i + j < bytes.size(); ++j) {
            const auto byte = static_cast<unsigned char>(bytes[i + j]);
            bool ok = byte >= 0x80 && byte <= 0xBF;
            if (j == 1) {
                ok = ok && !(lead == 0xE0 && byte < 0xA0) && !(lead == 0xED && byte >= 0xA0) &&
                     !(lead == 0xF0 && byte < 0x90) && !(lead == 0xF4 && byte >= 0x90);
            }
            valid += ok ? 1 : 0;
        }
        if (length != 0 && valid == length) {
            out.append(bytes.substr(i, length));
            i += length;
        } else {
            out += "\xEF\xBF\xBD";
            i += std::max<std::size_t>(valid, 1);
        }
    }
    return out;
}

using Pieces = std::vector<icu::UnicodeString>;

const auto& patterns() {
    static const auto compiled = [] {
        std::array<std::unique_ptr<icu::RegexPattern>, std::size(kPatterns)> result;
        UErrorCode error = U_ZERO_ERROR;
        for (std::size_t i = 0; i < result.size(); ++i) {
            const auto pattern = icu::UnicodeString::fromUTF8(kPatterns[i]);
            result[i].reset(icu::RegexPattern::compile(pattern, 0, error));
            if (U_FAILURE(error)) {
                throw std::runtime_error(std::string("DeepSeek-V4 tokenizer regex: ") +
                                         u_errorName(error));
            }
        }
        return result;
    }();
    return compiled;
}

Pieces split_pieces(Pieces source, const icu::RegexPattern& pattern) {
    Pieces result;
    UErrorCode error = U_ZERO_ERROR;
    for (const auto& piece : source) {
        std::unique_ptr<icu::RegexMatcher> matcher(pattern.matcher(piece, error));
        if (U_FAILURE(error)) {
            throw std::runtime_error(std::string("DeepSeek-V4 tokenizer matcher: ") +
                                     u_errorName(error));
        }
        std::int32_t offset = 0;
        while (matcher->find(error)) {
            const auto start = matcher->start(error);
            const auto end = matcher->end(error);
            if (U_FAILURE(error))
                break;
            if (offset < start)
                result.emplace_back(piece, offset, start - offset);
            result.emplace_back(piece, start, end - start);
            offset = end;
        }
        if (U_FAILURE(error)) {
            throw std::runtime_error(std::string("DeepSeek-V4 tokenizer split: ") +
                                     u_errorName(error));
        }
        if (offset < piece.length())
            result.emplace_back(piece, offset);
    }
    return result;
}

struct ByteTables {
    std::array<std::string, 256> encode;
    std::unordered_map<char32_t, unsigned char> decode;
};

const ByteTables& byte_tables() {
    static const ByteTables tables = [] {
        ByteTables t;
        int extra = 0;
        for (int byte = 0; byte < 256; ++byte) {
            const bool printable = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                                   (byte >= 174 && byte <= 255);
            const char32_t cp =
                printable ? static_cast<char32_t>(byte) : static_cast<char32_t>(256 + extra++);
            append_utf8(t.encode[static_cast<std::size_t>(byte)], cp);
            t.decode[cp] = static_cast<unsigned char>(byte);
        }
        return t;
    }();
    return tables;
}

std::invalid_argument too_many_tokens(std::size_t max_tokens) {
    return std::invalid_argument("DeepSeek-V4 prompt has more than " + std::to_string(max_tokens) +
                                 " tokens");
}

template <class Visit>
void for_each_word(std::string_view text, Visit visit) {
    if (text.size() > static_cast<std::size_t>(INT32_MAX))
        throw std::invalid_argument("DeepSeek-V4 tokenizer text exceeds ICU's length limit");
    Pieces pieces{icu::UnicodeString::fromUTF8(text)};
    for (const auto& pattern : patterns())
        pieces = split_pieces(std::move(pieces), *pattern);
    for (const auto& piece : pieces) {
        std::string utf8;
        piece.toUTF8String(utf8);
        visit(utf8);
    }
}

struct PairHash {
    std::size_t operator()(const std::pair<std::string, std::string>& pair) const {
        const std::size_t a = std::hash<std::string>{}(pair.first);
        const std::size_t b = std::hash<std::string>{}(pair.second);
        return a ^ (b + 0x9E3779B97F4A7C15ULL + (a << 6) + (a >> 2));
    }
};

const nlohmann::json& require(const nlohmann::json& object, const char* key) {
    if (!object.is_object() || !object.contains(key)) {
        throw std::runtime_error(std::string("DeepSeek-V4 tokenizer.json is missing '") + key +
                                 "'");
    }
    return object.at(key);
}

void require_equal(const nlohmann::json& object, const char* key, const nlohmann::json& value) {
    if (require(object, key) != value) {
        throw std::runtime_error(std::string("DeepSeek-V4 tokenizer.json has unsupported '") + key +
                                 "': " + object.at(key).dump());
    }
}

std::int32_t token_id(const nlohmann::json& value) {
    if (value.is_number_unsigned()) {
        const auto id = value.get<std::uint64_t>();
        if (id <= INT32_MAX)
            return static_cast<std::int32_t>(id);
    } else if (value.is_number_integer()) {
        const auto id = value.get<std::int64_t>();
        if (id >= 0 && id <= INT32_MAX)
            return static_cast<std::int32_t>(id);
    }
    throw std::runtime_error("DeepSeek-V4 tokenizer.json has an invalid token id: " + value.dump());
}

void validate_split(const nlohmann::json& split, std::string_view regex) {
    require_equal(split, "type", "Split");
    require_equal(split, "behavior", "Isolated");
    require_equal(split, "invert", false);
    if (require(require(split, "pattern"), "Regex").get<std::string>() != regex)
        throw std::runtime_error("DeepSeek-V4 tokenizer.json has an unsupported Split pattern");
}

std::pair<std::string, std::string> parse_merge_rule(const nlohmann::json& merge) {
    if (merge.is_string()) {
        const auto s = merge.get<std::string>();
        const auto space = s.find(' ');
        if (space == std::string::npos || space == 0 || space + 1 >= s.size() ||
            s.find(' ', space + 1) != std::string::npos) {
            throw std::runtime_error("DeepSeek-V4 tokenizer.json has malformed merge: " + s);
        }
        return {s.substr(0, space), s.substr(space + 1)};
    }
    if (merge.is_array() && merge.size() == 2 && merge[0].is_string() && merge[1].is_string())
        return {merge[0].get<std::string>(), merge[1].get<std::string>()};
    throw std::runtime_error("DeepSeek-V4 tokenizer.json merges must be string or pair rules");
}

} // namespace

struct Tokenizer::State {
    std::unordered_map<std::string, std::int32_t> vocab;
    std::unordered_map<std::int32_t, std::string> id_to_token;
    std::unordered_map<std::pair<std::string, std::string>, int, PairHash> merge_rank;
    std::vector<std::pair<std::string, std::int32_t>> added_raw;
    std::vector<std::pair<std::string, std::int32_t>> added_norm;
    std::unordered_set<std::int32_t> special;
    std::size_t longest_token = 1;
    std::int32_t largest_id = -1;

    void parse(const nlohmann::json& json);
    void parse_vocab_and_merges(const nlohmann::json& model);
    void parse_added_tokens(const nlohmann::json& json);
    void encode_word(std::string_view word, std::vector<std::int32_t>& out,
                     std::size_t max_tokens) const;
    void encode_text(std::string_view text, std::vector<std::int32_t>& out,
                     std::size_t max_tokens) const;
};

void Tokenizer::State::parse_vocab_and_merges(const nlohmann::json& model) {
    const auto& vocabulary = require(model, "vocab");
    if (!vocabulary.is_object() || vocabulary.empty())
        throw std::runtime_error("DeepSeek-V4 tokenizer.json must have a BPE vocabulary");
    for (const auto& [token, id] : vocabulary.items()) {
        const auto value = token_id(id);
        if (!id_to_token.emplace(value, token).second) {
            throw std::runtime_error("DeepSeek-V4 tokenizer.json repeats vocab id " +
                                     std::to_string(value));
        }
        vocab[token] = value;
        const auto bytes = std::count_if(token.begin(), token.end(),
                                         [](unsigned char c) { return (c & 0xC0U) != 0x80U; });
        longest_token = std::max(longest_token, static_cast<std::size_t>(bytes));
        largest_id = std::max(largest_id, value);
    }
    if (static_cast<std::size_t>(largest_id) + 1 != vocab.size())
        throw std::runtime_error("DeepSeek-V4 tokenizer vocabulary IDs must be contiguous");
    for (const auto& byte_token : byte_tables().encode) {
        if (vocab.count(byte_token) == 0)
            throw std::runtime_error("DeepSeek-V4 tokenizer vocabulary is missing a byte token");
    }
    const auto& merges = require(model, "merges");
    if (!merges.is_array() || merges.size() > static_cast<std::size_t>(INT_MAX))
        throw std::runtime_error("DeepSeek-V4 tokenizer.json merges must be an array");
    int merge_kind = 0; // 1 = string, 2 = pair array
    for (std::size_t rank = 0; rank < merges.size(); ++rank) {
        const int kind = merges[rank].is_string() ? 1 : (merges[rank].is_array() ? 2 : 0);
        if (kind == 0 || (merge_kind != 0 && kind != merge_kind))
            throw std::runtime_error(
                "DeepSeek-V4 tokenizer.json merges must use one uniform encoding");
        merge_kind = kind;
        auto [first, second] = parse_merge_rule(merges[rank]);
        if (vocab.count(first) == 0 || vocab.count(second) == 0 ||
            vocab.count(first + second) == 0) {
            throw std::runtime_error("DeepSeek-V4 tokenizer.json merge '" + first + " " + second +
                                     "' is not within the vocabulary");
        }
        if (!merge_rank
                 .emplace(std::make_pair(std::move(first), std::move(second)),
                          static_cast<int>(rank))
                 .second) {
            throw std::runtime_error("DeepSeek-V4 tokenizer.json repeats a merge rule");
        }
    }
}

void Tokenizer::State::parse_added_tokens(const nlohmann::json& json) {
    const auto& added_tokens = require(json, "added_tokens");
    if (!added_tokens.is_array())
        throw std::runtime_error("DeepSeek-V4 tokenizer added_tokens must be an array");
    const auto base_count = static_cast<std::int64_t>(vocab.size());
    std::int64_t largest_added = -1;
    std::unordered_set<std::string> added_contents;
    for (const auto& token : added_tokens) {
        for (const char* flag : {"lstrip", "rstrip", "single_word"})
            require_equal(token, flag, false);
        if (!require(token, "normalized").is_boolean() || !require(token, "special").is_boolean())
            throw std::runtime_error("DeepSeek-V4 added token flags must be booleans");
        const auto content = require(token, "content").get<std::string>();
        if (content.empty() || !added_contents.insert(content).second)
            throw std::runtime_error("DeepSeek-V4 added token must be nonempty and unique");
        const auto id = token_id(require(token, "id"));
        const auto known_id = id_to_token.find(id);
        const auto known_content = vocab.find(content);
        const std::int64_t assigned = known_content != vocab.end()  ? known_content->second
                                      : largest_added >= base_count ? largest_added + 1
                                                                    : base_count;
        if (id != assigned || (known_id != id_to_token.end() && known_id->second != content)) {
            throw std::runtime_error("DeepSeek-V4 added token '" + content + "' has id " +
                                     std::to_string(id) + "; expected " + std::to_string(assigned));
        }
        largest_added = std::max<std::int64_t>(largest_added, id);
        if (token.at("normalized").get<bool>())
            added_norm.emplace_back(content, id);
        else
            added_raw.emplace_back(content, id);
        id_to_token[id] = content;
        longest_token = std::max(longest_token, content.size());
        largest_id = std::max(largest_id, id);
        if (token.at("special").get<bool>())
            special.insert(id);
    }
    if (static_cast<std::size_t>(largest_id) + 1 != id_to_token.size())
        throw std::runtime_error("DeepSeek-V4 tokenizer IDs must be contiguous");
    const auto by_longest = [](const auto& a, const auto& b) {
        return a.first.size() > b.first.size();
    };
    std::stable_sort(added_raw.begin(), added_raw.end(), by_longest);
    std::stable_sort(added_norm.begin(), added_norm.end(), by_longest);
}

void Tokenizer::State::parse(const nlohmann::json& json) {
    require_equal(json, "version", "1.0");
    for (const char* name : {"truncation", "padding"}) {
        if (json.contains(name))
            require_equal(json, name, nullptr);
    }
    const auto& model = require(json, "model");
    require_equal(model, "type", "BPE");
    require_equal(model, "byte_fallback", false);
    require_equal(model, "fuse_unk", false);
    if (model.contains("ignore_merges"))
        require_equal(model, "ignore_merges", false);
    for (const char* option :
         {"continuing_subword_prefix", "end_of_word_suffix", "dropout", "unk_token"}) {
        require_equal(model, option, nullptr);
    }
    const auto& normalizer = require(json, "normalizer");
    require_equal(normalizer, "type", "Sequence");
    require_equal(normalizer, "normalizers", nlohmann::json::array());

    const auto& pre = require(json, "pre_tokenizer");
    require_equal(pre, "type", "Sequence");
    const auto& steps = require(pre, "pretokenizers");
    if (!steps.is_array() || steps.size() != std::size(kPatterns) + 1)
        throw std::runtime_error("DeepSeek-V4 tokenizer.json has an unsupported pre-tokenizer");
    for (std::size_t i = 0; i < std::size(kPatterns); ++i)
        validate_split(steps[i], kPatterns[i]);
    require_equal(steps.back(), "type", "ByteLevel");
    require_equal(steps.back(), "add_prefix_space", false);
    require_equal(steps.back(), "use_regex", false);
    require_equal(require(json, "decoder"), "type", "ByteLevel");
    require_equal(require(json, "post_processor"), "type", "ByteLevel");

    parse_vocab_and_merges(model);
    parse_added_tokens(json);
}

void Tokenizer::State::encode_word(std::string_view word, std::vector<std::int32_t>& out,
                                   std::size_t max_tokens) const {
    struct Symbol {
        std::string text;
        std::ptrdiff_t prev;
        std::ptrdiff_t next;
    };
    const auto& tables = byte_tables();
    const auto length = static_cast<std::ptrdiff_t>(word.size());
    std::vector<Symbol> symbols;
    symbols.reserve(word.size());
    for (std::ptrdiff_t k = 0; k < length; ++k) {
        symbols.push_back(
            {tables.encode[static_cast<unsigned char>(word[static_cast<std::size_t>(k)])], k - 1,
             k + 1 < length ? k + 1 : -1});
    }
    using Candidate = std::pair<int, std::ptrdiff_t>;
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> queue;
    const auto consider = [&](std::ptrdiff_t left) {
        const auto right = symbols[static_cast<std::size_t>(left)].next;
        if (right < 0)
            return;
        const auto it = merge_rank.find({symbols[static_cast<std::size_t>(left)].text,
                                         symbols[static_cast<std::size_t>(right)].text});
        if (it != merge_rank.end())
            queue.push({it->second, left});
    };
    for (std::ptrdiff_t k = 0; k + 1 < length; ++k)
        consider(k);
    while (!queue.empty()) {
        const auto [rank, left] = queue.top();
        queue.pop();
        auto& symbol = symbols[static_cast<std::size_t>(left)];
        if (symbol.text.empty() || symbol.next < 0)
            continue;
        auto& right = symbols[static_cast<std::size_t>(symbol.next)];
        const auto it = merge_rank.find({symbol.text, right.text});
        if (it == merge_rank.end() || it->second != rank)
            continue;
        symbol.text += right.text;
        right.text.clear();
        symbol.next = right.next;
        if (symbol.next >= 0)
            symbols[static_cast<std::size_t>(symbol.next)].prev = left;
        if (symbol.prev >= 0)
            consider(symbol.prev);
        consider(left);
    }
    for (const auto& symbol : symbols) {
        if (symbol.text.empty())
            continue;
        const auto it = vocab.find(symbol.text);
        if (it == vocab.end())
            throw std::runtime_error("DeepSeek-V4 tokenizer produced an out-of-vocab symbol");
        if (out.size() >= max_tokens)
            throw too_many_tokens(max_tokens);
        out.push_back(it->second);
    }
}

void Tokenizer::State::encode_text(std::string_view text, std::vector<std::int32_t>& out,
                                   std::size_t max_tokens) const {
    for_each_word(text, [&](std::string_view word) {
        const std::size_t least = (word.size() + longest_token - 1) / longest_token;
        if (out.size() > max_tokens || least > max_tokens - out.size())
            throw too_many_tokens(max_tokens);
        encode_word(word, out, max_tokens);
    });
}

Tokenizer::Tokenizer(std::unique_ptr<State> state) : state_(std::move(state)) {}
Tokenizer::~Tokenizer() = default;

std::unique_ptr<Tokenizer> Tokenizer::create(std::string_view tokenizer_json) {
    if (tokenizer_json.find('\0') != std::string_view::npos)
        throw std::invalid_argument("DeepSeek-V4 tokenizer.json contains a NUL byte");
    nlohmann::json json;
    std::vector<std::unordered_set<std::string>> keys;
    const auto reject_repeated_keys = [&](int, nlohmann::json::parse_event_t event,
                                          nlohmann::json& parsed) {
        if (event == nlohmann::json::parse_event_t::object_start)
            keys.emplace_back();
        else if (event == nlohmann::json::parse_event_t::object_end)
            keys.pop_back();
        else if (event == nlohmann::json::parse_event_t::key &&
                 !keys.back().insert(parsed.get<std::string>()).second) {
            throw std::runtime_error("DeepSeek-V4 tokenizer.json repeats the key '" +
                                     parsed.get<std::string>() + "'");
        }
        return true;
    };
    try {
        json = nlohmann::json::parse(tokenizer_json.begin(), tokenizer_json.end(),
                                     reject_repeated_keys);
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error(std::string("DeepSeek-V4 cannot parse tokenizer.json: ") +
                                 error.what());
    }
    auto state = std::make_unique<State>();
    state->parse(json);
    return std::unique_ptr<Tokenizer>(new Tokenizer(std::move(state)));
}

std::int32_t Tokenizer::max_id() const {
    return state_->largest_id;
}

std::size_t Tokenizer::max_text_bytes(std::size_t max_tokens) const {
    return max_tokens < SIZE_MAX / state_->longest_token ? max_tokens * state_->longest_token
                                                         : SIZE_MAX;
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, bool /*add_special_tokens*/,
                                            std::size_t max_tokens) const {
    if (text.size() > INT32_MAX || text.size() > max_text_bytes(max_tokens))
        throw too_many_tokens(max_tokens);
    const auto length = static_cast<std::int32_t>(text.size());
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    for (std::int32_t offset = 0; offset < length;) {
        UChar32 value = 0;
        U8_NEXT(bytes, offset, length, value);
        if (value < 0)
            throw std::invalid_argument("DeepSeek-V4 prompt must be valid UTF-8");
    }
    // Stream added-token extraction in Hugging Face AddedVocabulary order (non-normalized
    // first, then normalized inside remaining spans) while enforcing max_tokens immediately
    // without pre-materializing unbounded segment vectors.
    std::vector<std::int32_t> ids;
    const auto emit_norm_span = [&](std::string_view span) {
        std::size_t plain = 0;
        for (std::size_t k = 0; k < span.size();) {
            const auto hit = std::find_if(
                state_->added_norm.begin(), state_->added_norm.end(),
                [&](const auto& a) { return span.compare(k, a.first.size(), a.first) == 0; });
            if (hit == state_->added_norm.end()) {
                ++k;
                continue;
            }
            if (k > plain)
                state_->encode_text(span.substr(plain, k - plain), ids, max_tokens);
            if (ids.size() >= max_tokens)
                throw too_many_tokens(max_tokens);
            ids.push_back(hit->second);
            k += hit->first.size();
            plain = k;
        }
        if (plain < span.size())
            state_->encode_text(span.substr(plain), ids, max_tokens);
    };
    std::size_t plain = 0;
    for (std::size_t k = 0; k < text.size();) {
        const auto hit =
            std::find_if(state_->added_raw.begin(), state_->added_raw.end(), [&](const auto& a) {
                return text.compare(k, a.first.size(), a.first) == 0;
            });
        if (hit == state_->added_raw.end()) {
            ++k;
            continue;
        }
        if (k > plain)
            emit_norm_span(text.substr(plain, k - plain));
        if (ids.size() >= max_tokens)
            throw too_many_tokens(max_tokens);
        ids.push_back(hit->second);
        k += hit->first.size();
        plain = k;
    }
    if (plain < text.size())
        emit_norm_span(text.substr(plain));
    return ids;
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    const auto& tables = byte_tables();
    std::string bytes;
    for (const std::int32_t id : ids) {
        if (state_->special.count(id) != 0)
            continue;
        const auto it = state_->id_to_token.find(id);
        if (it == state_->id_to_token.end())
            continue;
        std::string mapped;
        bool all_mapped = true;
        for (std::size_t k = 0; k < it->second.size() && all_mapped;) {
            std::size_t length = 0;
            const char32_t cp = decode_utf8(it->second, k, length);
            const auto byte = tables.decode.find(cp);
            all_mapped = byte != tables.decode.end();
            if (all_mapped)
                mapped.push_back(static_cast<char>(byte->second));
            k += length;
        }
        bytes += all_mapped ? mapped : it->second;
    }
    return utf8_lossy(bytes);
}

std::int32_t Tokenizer::id_for_token(std::string_view token) const {
    for (const auto& [content, id] : state_->added_raw) {
        if (content == token)
            return id;
    }
    for (const auto& [content, id] : state_->added_norm) {
        if (content == token)
            return id;
    }
    const auto it = state_->vocab.find(std::string(token));
    return it == state_->vocab.end() ? -1 : it->second;
}

std::vector<std::string> pre_tokenize(std::string_view text) {
    std::vector<std::string> words;
    for_each_word(text, [&](std::string_view word) { words.emplace_back(word); });
    return words;
}

} // namespace trtmc::deepseek_v4
