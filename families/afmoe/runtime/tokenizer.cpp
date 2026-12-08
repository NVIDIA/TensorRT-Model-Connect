/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/afmoe/runtime/tokenizer.h"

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

namespace trtmc::afmoe {

namespace {

// Split patterns from the public Trinity-Mini tokenizer.json.
constexpr std::string_view kPatterns[] = {
    "\\p{N}+",
    "\\p{Nd}{1,510}(?=(?>\\p{Nd}{510})*(?:\\P{Nd}|$))|\\G\\p{Nd}{510}",
    "\\A\\p{Nd}{1,2}(?=\\p{Nd}{3}+\\z)",
    "\\A\\p{Nd}{3}|\\G\\p{Nd}{3}",
    "(?:[\\u4E00-\\u9FFF\\u3040-\\u309F\\u30A0-\\u30FF\\u3400-\\u4DBF\\uf900-\\uFAFF\\uFF65-"
    "\\uFF9F\\u2F00-\\u2FDF]+|[\\u0E00-\\u0E7F]+|[\\u0E80-\\u0EFF]+|[\\u1780-\\u17FF]+|[\\u1000-"
    "\\u109F\\uAA60-\\uAA7F\\uA9E0-\\uA9FF]+|[\\uAC00-\\uD7AF\\u1100-\\u11FF]+)",
    "[!\"#$%&'()*+,\\-./"
    ":;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| "
    "?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
};

// ---- UTF-8 ----

// Decodes one code point; an invalid byte decodes as itself (length 1).
char32_t decode_utf8(std::string_view s, std::size_t i, std::size_t& length) {
    const auto b0 = static_cast<unsigned char>(s[i]);
    const auto continuation = [&](std::size_t k) {
        return i + k < s.size() && (static_cast<unsigned char>(s[i + k]) & 0xC0) == 0x80;
    };
    if (b0 < 0x80) {
        length = 1;
        return b0;
    }
    if ((b0 & 0xE0) == 0xC0 && continuation(1)) {
        length = 2;
        return ((b0 & 0x1FU) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3FU);
    }
    if ((b0 & 0xF0) == 0xE0 && continuation(1) && continuation(2)) {
        length = 3;
        return ((b0 & 0x0FU) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3FU) << 6) |
               (static_cast<unsigned char>(s[i + 2]) & 0x3FU);
    }
    if ((b0 & 0xF8) == 0xF0 && continuation(1) && continuation(2) && continuation(3)) {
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

// Replaces malformed UTF-8 with U+FFFD, as String::from_utf8_lossy.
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
            if (j == 1)
                ok = ok && !(lead == 0xE0 && byte < 0xA0) && !(lead == 0xED && byte >= 0xA0) &&
                     !(lead == 0xF0 && byte < 0x90) && !(lead == 0xF4 && byte >= 0x90);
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

// Apply each Isolated split to both matches and intervening spans from the previous split.
using Pieces = std::vector<icu::UnicodeString>;

const auto& patterns() {
    static const auto compiled = [] {
        std::array<std::unique_ptr<icu::RegexPattern>, std::size(kPatterns)> result;
        UErrorCode error = U_ZERO_ERROR;
        for (std::size_t i = 0; i < result.size(); ++i) {
            // Oniguruma's {3}+ repeats triples. ICU treats it as possessive {3}.
            constexpr std::string_view kLeadingDigits = R"(\A\p{Nd}{1,2}(?=(?:\p{Nd}{3})+\z))";
            const auto pattern =
                icu::UnicodeString::fromUTF8(i == 2 ? kLeadingDigits : kPatterns[i]);
            result[i].reset(icu::RegexPattern::compile(pattern, 0, error));
            if (U_FAILURE(error))
                throw std::runtime_error(std::string("AFMoE tokenizer regex: ") +
                                         u_errorName(error));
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
        if (U_FAILURE(error))
            throw std::runtime_error(std::string("AFMoE tokenizer matcher: ") + u_errorName(error));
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
        if (U_FAILURE(error))
            throw std::runtime_error(std::string("AFMoE tokenizer split: ") + u_errorName(error));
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
    return std::invalid_argument("AFMoE prompt has more than " + std::to_string(max_tokens) +
                                 " tokens");
}

template <class Visit>
void for_each_word(std::string_view text, Visit visit) {
    if (text.size() > static_cast<std::size_t>(INT32_MAX))
        throw std::invalid_argument("AFMoE tokenizer text exceeds ICU's length limit");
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
    if (!object.is_object() || !object.contains(key))
        throw std::runtime_error(std::string("afmoe tokenizer.json is missing '") + key + "'");
    return object.at(key);
}

void require_equal(const nlohmann::json& object, const char* key, const nlohmann::json& value) {
    if (require(object, key) != value)
        throw std::runtime_error(std::string("afmoe tokenizer.json has unsupported '") + key +
                                 "': " + object.at(key).dump());
}

// A token id is an integer in [0, INT32_MAX]: get<std::int32_t>() would truncate 1.5 and wrap 2^32.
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
    throw std::runtime_error("AFMoE tokenizer.json has an invalid token id: " + value.dump());
}

void validate_split(const nlohmann::json& split, std::string_view regex, const char* behavior) {
    require_equal(split, "type", "Split");
    require_equal(split, "behavior", behavior);
    require_equal(split, "invert", false);
    if (require(require(split, "pattern"), "Regex").get<std::string>() != regex)
        throw std::runtime_error("afmoe tokenizer.json has an unsupported Split pattern");
}

} // namespace

struct Tokenizer::State {
    std::unordered_map<std::string, std::int32_t> vocab;
    std::unordered_map<std::int32_t, std::string> id_to_token;
    std::unordered_map<std::pair<std::string, std::string>, int, PairHash> merge_rank;
    std::vector<std::pair<std::string, std::int32_t>> added;
    std::unordered_set<std::int32_t> special;
    std::vector<std::int32_t> prefix_ids;
    std::vector<std::int32_t> suffix_ids;
    // Bytes of the longest vocabulary or added token: no token covers more input bytes.
    std::size_t longest_token = 1;
    std::int32_t largest_id = -1;

    void parse(const nlohmann::json& json);
    void encode_word(std::string_view word, std::vector<std::int32_t>& out,
                     std::size_t max_tokens) const;
    void encode_text(std::string_view text, std::vector<std::int32_t>& out,
                     std::size_t max_tokens) const;
};

void Tokenizer::State::parse(const nlohmann::json& json) {
    const auto& model = require(json, "model");
    require_equal(model, "type", "BPE");
    require_equal(model, "byte_fallback", false);
    require_equal(model, "ignore_merges", false);
    require_equal(json, "version", "1.0");
    for (const char* name : {"truncation", "padding"}) {
        if (json.contains(name))
            require_equal(json, name, nullptr);
    }
    for (const char* option :
         {"continuing_subword_prefix", "end_of_word_suffix", "dropout", "unk_token"})
        require_equal(model, option, nullptr);
    require_equal(model, "fuse_unk", false);
    const auto& normalizer = require(json, "normalizer");
    require_equal(normalizer, "type", "Sequence");
    require_equal(normalizer, "normalizers", nlohmann::json::array());

    const auto& pre = require(json, "pre_tokenizer");
    require_equal(pre, "type", "Sequence");
    const auto& steps = require(pre, "pretokenizers");
    if (!steps.is_array() || steps.size() != std::size(kPatterns) + 1)
        throw std::runtime_error("AFMoE tokenizer.json has an unsupported pre-tokenizer sequence");
    require_equal(steps.front(), "type", "Digits");
    require_equal(steps.front(), "individual_digits", false);
    for (std::size_t i = 1; i < std::size(kPatterns); ++i)
        validate_split(steps[i], kPatterns[i], "Isolated");
    require_equal(steps.back(), "type", "ByteLevel");
    require_equal(steps.back(), "add_prefix_space", false);
    require_equal(steps.back(), "use_regex", false);
    require_equal(require(json, "decoder"), "type", "ByteLevel");

    const auto& vocabulary = require(model, "vocab");
    if (!vocabulary.is_object() || vocabulary.empty())
        throw std::runtime_error("AFMoE tokenizer.json must have a BPE vocabulary");
    for (const auto& [token, id] : vocabulary.items()) {
        const auto value = token_id(id);
        if (!id_to_token.emplace(value, token).second)
            throw std::runtime_error("afmoe tokenizer.json repeats vocab id " +
                                     std::to_string(value));
        vocab[token] = value;
        // Each ByteLevel code point represents one original input byte.
        const auto bytes = std::count_if(token.begin(), token.end(),
                                         [](unsigned char c) { return (c & 0xC0U) != 0x80U; });
        longest_token = std::max(longest_token, static_cast<std::size_t>(bytes));
        largest_id = std::max(largest_id, value);
    }
    if (static_cast<std::size_t>(largest_id) + 1 != vocab.size())
        throw std::runtime_error("AFMoE tokenizer vocabulary IDs must be contiguous");
    for (const auto& byte_token : byte_tables().encode) {
        if (vocab.count(byte_token) == 0)
            throw std::runtime_error("AFMoE tokenizer vocabulary is missing a byte token");
    }
    const auto& merges = require(model, "merges");
    if (!merges.is_array() || merges.size() > static_cast<std::size_t>(INT_MAX))
        throw std::runtime_error(
            "afmoe tokenizer.json merges must be a list of at most INT_MAX rules");
    for (std::size_t rank = 0; rank < merges.size(); ++rank) {
        const auto& merge = merges[rank];
        if (!merge.is_array() || merge.size() != 2 || !merge[0].is_string() ||
            !merge[1].is_string())
            throw std::runtime_error("afmoe tokenizer.json merges must be string pairs");
        auto first = merge[0].get<std::string>();
        auto second = merge[1].get<std::string>();
        // Both operands and their concatenation are vocabulary tokens, as tokenizers requires.
        if (vocab.count(first) == 0 || vocab.count(second) == 0 || vocab.count(first + second) == 0)
            throw std::runtime_error("afmoe tokenizer.json merge '" + first + " " + second +
                                     "' is not within the vocabulary");
        if (!merge_rank
                 .emplace(std::make_pair(std::move(first), std::move(second)),
                          static_cast<int>(rank))
                 .second)
            throw std::runtime_error("afmoe tokenizer.json repeats a merge rule");
    }
    // tokenizers keeps a vocabulary token's id for an added token and numbers the others from the
    // vocabulary size on (after the largest added id once that reaches it); a declared id must
    // equal that assignment.
    const auto vocab_size = static_cast<std::int64_t>(vocab.size());
    std::int64_t largest_added = -1;
    const auto& added_tokens = require(json, "added_tokens");
    if (!added_tokens.is_array())
        throw std::runtime_error("AFMoE tokenizer added_tokens must be an array");
    std::unordered_set<std::string> added_contents;
    for (const auto& token : added_tokens) {
        for (const char* flag : {"lstrip", "rstrip", "single_word", "normalized"})
            require_equal(token, flag, false);
        const auto content = require(token, "content").get<std::string>();
        // An empty added token would match at every position without advancing encode().
        if (content.empty() || !added_contents.insert(content).second)
            throw std::runtime_error("AFMoE tokenizer added token must be nonempty and unique");
        const auto id = token_id(require(token, "id"));
        const auto known_id = id_to_token.find(id);
        const auto known_content = vocab.find(content);
        const std::int64_t assigned = known_content != vocab.end()  ? known_content->second
                                      : largest_added >= vocab_size ? largest_added + 1
                                                                    : vocab_size;
        if (id != assigned || (known_id != id_to_token.end() && known_id->second != content))
            throw std::runtime_error("afmoe tokenizer.json added token '" + content + "' has id " +
                                     std::to_string(id) + "; tokenizers assigns " +
                                     std::to_string(assigned));
        largest_added = std::max<std::int64_t>(largest_added, id);
        added.emplace_back(content, id);
        id_to_token[id] = content;

        longest_token = std::max(longest_token, content.size());
        largest_id = std::max(largest_id, id);
        if (require(token, "special").get<bool>())
            special.insert(id);
    }
    // Longest content first: the first hit at a position is the longest match.
    std::stable_sort(added.begin(), added.end(),
                     [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    const auto& post_sequence = require(json, "post_processor");
    require_equal(post_sequence, "type", "Sequence");
    const auto& processors = require(post_sequence, "processors");
    if (!processors.is_array() || processors.size() != 2)
        throw std::runtime_error("AFMoE tokenizer post-processor must contain two operations");
    require_equal(processors[0], "type", "ByteLevel");
    const auto& post = processors[1];
    require_equal(post, "type", "TemplateProcessing");
    if (!require(post, "single").is_array())
        throw std::runtime_error("AFMoE tokenizer post-processor single must be an array");
    // Each item is one operation; the input is one Sequence A, with special tokens before or after
    // it.
    bool after_sequence = false;
    for (const auto& item : require(post, "single")) {
        if (!item.is_object() || item.size() != 1)
            throw std::runtime_error(
                "afmoe tokenizer.json post-processor items hold exactly one operation");
        if (item.contains("Sequence")) {
            if (after_sequence || require(item.at("Sequence"), "id") != "A")
                throw std::runtime_error(
                    "afmoe tokenizer.json post-processor needs exactly one Sequence A");
            after_sequence = true;
            continue;
        }
        const auto name = require(require(item, "SpecialToken"), "id").get<std::string>();
        const auto& ids = require(require(require(post, "special_tokens"), name.c_str()), "ids");
        for (const auto& id : ids) {
            const auto parsed_id = token_id(id);
            const auto literal = id_to_token.find(parsed_id);
            if (literal == id_to_token.end() || literal->second != name ||
                special.count(parsed_id) == 0)
                throw std::runtime_error(
                    "AFMoE tokenizer template references an invalid special ID");
            (after_sequence ? suffix_ids : prefix_ids).push_back(parsed_id);
        }
    }
    if (!after_sequence)
        throw std::runtime_error(
            "afmoe tokenizer.json post-processor needs exactly one Sequence A");
}

void Tokenizer::State::encode_word(std::string_view word, std::vector<std::int32_t>& out,
                                   std::size_t max_tokens) const {
    // tokenizers' BPE: merge one pair occurrence at a time, the lowest rank first and the leftmost
    // among equal ranks, then reconsider the merged symbol's neighbours. Merging every occurrence
    // of a pair at once gives other tokens when a merge creates a pair of lower rank.
    struct Symbol {
        std::string text; // empty once merged into its left neighbour
        std::ptrdiff_t prev;
        std::ptrdiff_t next;
    };
    const auto& tables = byte_tables();
    const auto length = static_cast<std::ptrdiff_t>(word.size());
    std::vector<Symbol> symbols;
    symbols.reserve(word.size());
    for (std::ptrdiff_t k = 0; k < length; ++k)
        symbols.push_back(
            {tables.encode[static_cast<unsigned char>(word[static_cast<std::size_t>(k)])], k - 1,
             k + 1 < length ? k + 1 : -1});
    using Candidate = std::pair<int, std::ptrdiff_t>; // (rank, left position)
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
        // A candidate is stale once either symbol changed: ranks identify rules, and rules are
        // unique.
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
            throw std::runtime_error("afmoe tokenizer produced a symbol outside its vocabulary");
        if (out.size() >= max_tokens)
            throw too_many_tokens(max_tokens);
        out.push_back(it->second);
    }
}

void Tokenizer::State::encode_text(std::string_view text, std::vector<std::int32_t>& out,
                                   std::size_t max_tokens) const {
    for_each_word(text, [&](std::string_view word) {
        // A word of n bytes has at least ceil(n / longest_token) tokens: reject it before merging.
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
        throw std::invalid_argument("AFMoE tokenizer.json contains a NUL byte");
    nlohmann::json json;
    // The parser keeps the last of repeated keys; a repeated key (for example a vocab entry) is
    // rejected.
    std::vector<std::unordered_set<std::string>> keys;
    const auto reject_repeated_keys = [&](int, nlohmann::json::parse_event_t event,
                                          nlohmann::json& parsed) {
        if (event == nlohmann::json::parse_event_t::object_start)
            keys.emplace_back();
        else if (event == nlohmann::json::parse_event_t::object_end)
            keys.pop_back();
        else if (event == nlohmann::json::parse_event_t::key &&
                 !keys.back().insert(parsed.get<std::string>()).second)
            throw std::runtime_error("afmoe tokenizer.json repeats the key '" +
                                     parsed.get<std::string>() + "'");
        return true;
    };
    try {
        json = nlohmann::json::parse(tokenizer_json.begin(), tokenizer_json.end(),
                                     reject_repeated_keys);
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error(std::string("afmoe cannot parse tokenizer.json: ") + error.what());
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

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, bool add_special_tokens,
                                            std::size_t max_tokens) const {
    // A text longer than max_text_bytes(max_tokens) has more tokens than the budget.
    if (text.size() > INT32_MAX || text.size() > max_text_bytes(max_tokens))
        throw too_many_tokens(max_tokens);
    const auto length = static_cast<std::int32_t>(text.size());
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    for (std::int32_t offset = 0; offset < length;) {
        UChar32 value = 0;
        U8_NEXT(bytes, offset, length, value);
        if (value < 0)
            throw std::invalid_argument("AFMoE prompt must be valid UTF-8");
    }
    std::vector<std::int32_t> ids;
    if (add_special_tokens) {
        if (state_->prefix_ids.size() > max_tokens)
            throw too_many_tokens(max_tokens);
        ids = state_->prefix_ids;
    }
    std::size_t plain = 0;
    for (std::size_t k = 0; k < text.size();) {
        const auto hit =
            std::find_if(state_->added.begin(), state_->added.end(), [&](const auto& a) {
                return text.compare(k, a.first.size(), a.first) == 0;
            });
        if (hit == state_->added.end()) {
            ++k;
            continue;
        }
        state_->encode_text(text.substr(plain, k - plain), ids, max_tokens);
        if (ids.size() >= max_tokens)
            throw too_many_tokens(max_tokens);
        ids.push_back(hit->second);
        k += hit->first.size();
        plain = k;
    }
    state_->encode_text(text.substr(plain), ids, max_tokens);
    if (add_special_tokens) {
        if (state_->suffix_ids.size() > max_tokens - ids.size())
            throw too_many_tokens(max_tokens);
        ids.insert(ids.end(), state_->suffix_ids.begin(), state_->suffix_ids.end());
    }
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
        // ByteLevel decoding maps a token's characters back to bytes; a token
        // with any character outside the byte alphabet is emitted verbatim.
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
    for (const auto& [content, id] : state_->added) {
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

} // namespace trtmc::afmoe
