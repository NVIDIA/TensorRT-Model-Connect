/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mpt/runtime/tokenizer.h"

#include "families/mpt/runtime/unicode_tables.h"

#include <algorithm>
#include <array>
#include <climits>
#include <functional>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <unicode/normalizer2.h>
#include <unicode/uniset.h>
#include <unicode/unistr.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace trtmc::mpt {

namespace {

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

// ---- Character classes of the pre-tokenizer regex ----

template <std::size_t N>
bool in_ranges(char32_t cp, const CodePointRange (&ranges)[N]) {
    const auto* it = std::upper_bound(
        std::begin(ranges), std::end(ranges), cp,
        [](char32_t value, const CodePointRange& range) { return value < range.lo; });
    return it != std::begin(ranges) && cp <= (it - 1)->hi;
}

bool is_letter(char32_t cp) {
    return in_ranges(cp, kLetterRanges);
}
bool is_number(char32_t cp) {
    return in_ranges(cp, kNumberRanges);
}
// Unicode White_Space, the meaning of \s.
bool is_space(char32_t cp) {
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F ||
           cp == 0x205F || cp == 0x3000;
}

// [^\s\p{L}\p{N}]
bool is_other(char32_t cp) {
    return !is_space(cp) && !is_letter(cp) && !is_number(cp);
}

char32_t peek(std::string_view s, std::size_t i, std::size_t& length) {
    if (i >= s.size()) {
        length = 0;
        return 0;
    }
    return decode_utf8(s, i, length);
}

template <class Predicate>
std::size_t scan_while(std::string_view s, std::size_t i, Predicate predicate) {
    while (i < s.size()) {
        std::size_t length = 0;
        if (!predicate(decode_utf8(s, i, length)))
            break;
        i += length;
    }
    return i;
}

// ByteLevel's GPT-2 pattern uses case-sensitive contractions and whole digit runs.
std::size_t word_match_end(std::string_view s, std::size_t i) {
    for (const std::string_view suffix : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}) {
        if (s.compare(i, suffix.size(), suffix) == 0)
            return i + suffix.size();
    }
    std::size_t length = 0;
    const auto cp = decode_utf8(s, i, length);
    std::size_t next_length = 0;
    peek(s, i + length, next_length);
    const auto start = cp == ' ' && next_length != 0 ? i + length : i;
    if (const auto end = scan_while(s, start, is_letter); end > start)
        return end;
    if (const auto end = scan_while(s, start, is_number); end > start)
        return end;
    if (const auto end = scan_while(s, start, is_other); end > start)
        return end;
    const auto end = scan_while(s, i, is_space);
    if (end == s.size() || end <= i + length)
        return std::max(end, i + length);
    // Backtrack one code point for the negative lookahead before a non-space.
    auto last = end - 1;
    while (last > i && (static_cast<unsigned char>(s[last]) & 0xc0) == 0x80)
        --last;
    return last;
}

// GPT-2 byte <-> printable code point mapping.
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

// Tokenizers 0.22.2 uses Unicode 9 NFC. Later characters are normalization boundaries.
const icu::Normalizer2& reference_nfc() {
    struct Nfc {
        icu::UnicodeSet assigned;
        std::unique_ptr<icu::FilteredNormalizer2> normalizer;

        Nfc() {
            UErrorCode status = U_ZERO_ERROR;
            assigned.applyPattern(UNICODE_STRING_SIMPLE("[:age=9.0:]"), status);
            const auto* nfc = icu::Normalizer2::getNFCInstance(status);
            if (U_FAILURE(status) || !nfc)
                throw std::runtime_error("MPT could not initialize ICU NFC");
            assigned.freeze();
            normalizer = std::make_unique<icu::FilteredNormalizer2>(*nfc, assigned);
        }
    };
    static const Nfc nfc;
    return *nfc.normalizer;
}

std::string normalize_nfc(std::string_view source) {
    UErrorCode status = U_ZERO_ERROR;
    if (source.size() > static_cast<std::size_t>(INT_MAX))
        throw std::invalid_argument("MPT NFC input exceeds ICU capacity");
    const auto input = icu::UnicodeString::fromUTF8(
        icu::StringPiece(source.data(), static_cast<std::int32_t>(source.size())));
    icu::UnicodeString normalized;
    reference_nfc().normalize(input, normalized, status);
    if (U_FAILURE(status))
        throw std::runtime_error("MPT could not normalize UTF-8 text");
    std::string bytes;
    normalized.toUTF8String(bytes);
    return bytes;
}

std::invalid_argument too_many_tokens(std::size_t max_tokens) {
    return std::invalid_argument("MPT prompt has more than " + std::to_string(max_tokens) +
                                 " tokens");
}

// Calls visit(word) for each pre-tokenizer piece of one segment without added tokens, in order.
template <class Visit>
void for_each_word(std::string_view text, Visit&& visit) {
    for (std::size_t offset = 0; offset < text.size();) {
        const auto end = word_match_end(text, offset);
        visit(text.substr(offset, end - offset));
        offset = end;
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
        throw std::runtime_error(std::string("mpt tokenizer.json is missing '") + key + "'");
    return object.at(key);
}

void require_equal(const nlohmann::json& object, const char* key, const nlohmann::json& value) {
    if (require(object, key) != value)
        throw std::runtime_error(std::string("mpt tokenizer.json has unsupported '") + key +
                                 "': " + object.at(key).dump());
}

// A token id is an integer in [0, INT32_MAX]: get<std::int32_t>() would truncate 1.5 and wrap 2^32.
std::int32_t token_id(const nlohmann::json& value) {
    if (!value.is_number_integer() || value.get<std::int64_t>() < 0 ||
        value.get<std::int64_t>() > INT32_MAX)
        throw std::runtime_error("mpt tokenizer.json has an invalid token id: " + value.dump());
    return static_cast<std::int32_t>(value.get<std::int64_t>());
}

} // namespace

struct Tokenizer::State {
    std::unordered_map<std::string, std::int32_t> vocab;
    std::unordered_map<std::int32_t, std::string> id_to_token;
    std::unordered_map<std::pair<std::string, std::string>, int, PairHash> merge_rank;
    using AddedTokens = std::vector<std::pair<std::string, std::int32_t>>;
    AddedTokens raw_added;
    AddedTokens normalized_added;
    std::unordered_set<std::int32_t> special;
    std::int32_t largest_id = -1;
    std::size_t longest_source_token = 0;
    std::size_t longest_raw_token = 0;

    void parse(const nlohmann::json& json);
    void encode_word(std::string_view word, std::vector<std::int32_t>& out,
                     std::size_t max_tokens) const;
    void encode_text(std::string_view text, std::vector<std::int32_t>& out,
                     std::size_t max_tokens) const;
};

void Tokenizer::State::parse(const nlohmann::json& json) {
    require_equal(json, "version", "1.0");
    require_equal(json, "truncation", nullptr);
    require_equal(json, "padding", nullptr);
    const auto& model = require(json, "model");
    require_equal(model, "type", "BPE");
    require_equal(model, "byte_fallback", false);
    if (model.contains("ignore_merges"))
        require_equal(model, "ignore_merges", false);
    require_equal(model, "continuing_subword_prefix", nullptr);
    require_equal(model, "end_of_word_suffix", nullptr);
    // BPE dropout skips merges at random; only deterministic merging (no or zero dropout) is
    // supported.
    if (model.contains("dropout")) {
        const auto& dropout = model.at("dropout");
        if (!dropout.is_null() && !(dropout.is_number() && dropout.get<double>() == 0.0))
            throw std::runtime_error("mpt tokenizer.json BPE dropout is not supported: " +
                                     dropout.dump());
    }
    require_equal(require(json, "normalizer"), "type", "NFC");

    require_equal(model, "unk_token", nullptr);
    require_equal(model, "fuse_unk", false);
    const auto& pre = require(json, "pre_tokenizer");
    require_equal(pre, "type", "ByteLevel");
    require_equal(pre, "add_prefix_space", false);
    require_equal(pre, "use_regex", true);
    require_equal(require(json, "decoder"), "type", "ByteLevel");
    require_equal(require(json, "post_processor"), "type", "ByteLevel");

    const auto& vocabulary = require(model, "vocab");
    if (!vocabulary.is_object())
        throw std::runtime_error("MPT BPE vocabulary must be an object");
    for (const auto& [token, id] : vocabulary.items()) {
        const auto value = token_id(id);
        if (token.empty() || !id_to_token.emplace(value, token).second)
            throw std::runtime_error("mpt tokenizer.json repeats vocab id " +
                                     std::to_string(value));
        vocab[token] = value;
        const auto byte_count = std::count_if(
            token.begin(), token.end(), [](unsigned char byte) { return (byte & 0xc0) != 0x80; });
        longest_source_token = std::max(longest_source_token, static_cast<std::size_t>(byte_count));
        largest_id = std::max(largest_id, value);
    }
    if (largest_id < 0 || static_cast<std::size_t>(largest_id) + 1 != vocab.size())
        throw std::runtime_error("MPT base vocabulary IDs must be contiguous");
    for (std::size_t byte = 0; byte <= 0xf4; ++byte) {
        // C0, C1, and F5–FF cannot occur in a well-formed UTF-8 string.
        if (byte != 0xc0 && byte != 0xc1 && vocab.count(byte_tables().encode[byte]) == 0)
            throw std::runtime_error("MPT base vocabulary lacks a UTF-8 ByteLevel symbol");
    }
    const auto& merges = require(model, "merges");
    if (!merges.is_array() || merges.size() > static_cast<std::size_t>(INT_MAX))
        throw std::runtime_error(
            "mpt tokenizer.json merges must be a list of at most INT_MAX rules");
    for (std::size_t rank = 0; rank < merges.size(); ++rank) {
        const auto& merge = merges[rank];
        std::string first;
        std::string second;
        if (merge.is_string() && merges.front().is_string()) {
            const auto pair = merge.get<std::string>();
            const auto separator = pair.find(' ');
            if (separator == 0 || separator == std::string::npos || separator + 1 == pair.size() ||
                pair.find(' ', separator + 1) != std::string::npos)
                throw std::runtime_error("MPT string merge must contain exactly two operands");
            first = pair.substr(0, separator);
            second = pair.substr(separator + 1);
        } else if (!merges.front().is_string() && merge.is_array() && merge.size() == 2 &&
                   merge[0].is_string() && merge[1].is_string()) {
            first = merge[0].get<std::string>();
            second = merge[1].get<std::string>();
        } else {
            throw std::runtime_error("MPT merges must uniformly contain string pairs");
        }
        // Both operands and their concatenation are vocabulary tokens, as tokenizers requires.
        if (vocab.count(first) == 0 || vocab.count(second) == 0 || vocab.count(first + second) == 0)
            throw std::runtime_error("mpt tokenizer.json merge '" + first + " " + second +
                                     "' is not within the vocabulary");
        if (!merge_rank
                 .emplace(std::make_pair(std::move(first), std::move(second)),
                          static_cast<int>(rank))
                 .second)
            throw std::runtime_error("mpt tokenizer.json repeats a merge rule");
    }
    // tokenizers keeps a vocabulary token's id for an added token and numbers the others from the
    // vocabulary size on (after the largest added id once that reaches it); a declared id must
    // equal that assignment.
    const auto vocab_size = static_cast<std::int64_t>(vocab.size());
    std::int64_t largest_added = -1;
    const auto& added_tokens = require(json, "added_tokens");
    if (!added_tokens.is_array())
        throw std::runtime_error("MPT added_tokens must be an array");
    std::unordered_set<std::string> added_content;
    for (const auto& token : added_tokens) {
        for (const char* flag : {"lstrip", "rstrip", "single_word"})
            require_equal(token, flag, false);
        const auto content = require(token, "content").get<std::string>();
        // An empty added token would match at every position without advancing encode().
        if (content.empty() || !added_content.insert(content).second)
            throw std::runtime_error("mpt tokenizer.json has an added token with empty content");
        const auto id = token_id(require(token, "id"));
        const auto known_id = id_to_token.find(id);
        const auto known_content = vocab.find(content);
        const std::int64_t assigned = known_content != vocab.end()  ? known_content->second
                                      : largest_added >= vocab_size ? largest_added + 1
                                                                    : vocab_size;
        if (id != assigned || (known_id != id_to_token.end() && known_id->second != content))
            throw std::runtime_error("mpt tokenizer.json added token '" + content + "' has id " +
                                     std::to_string(id) + "; tokenizers assigns " +
                                     std::to_string(assigned));
        largest_added = std::max<std::int64_t>(largest_added, id);
        const auto normalized = require(token, "normalized").get<bool>();
        if (normalized && normalize_nfc(content) != content)
            throw std::runtime_error("MPT normalized added token content must already be NFC");
        auto& tokens = normalized ? normalized_added : raw_added;
        tokens.emplace_back(content, id);
        longest_raw_token = std::max(longest_raw_token, content.size());
        id_to_token[id] = content;
        largest_id = std::max(largest_id, id);
        if (require(token, "special").get<bool>())
            special.insert(id);
    }
    // Longest content first: the first hit at a position is the longest match.
    for (auto* tokens : {&raw_added, &normalized_added}) {
        std::stable_sort(tokens->begin(), tokens->end(), [](const auto& a, const auto& b) {
            return a.first.size() > b.first.size();
        });
    }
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
    std::vector<Symbol> symbols;
    symbols.reserve(word.size());
    for (const unsigned char byte : word) {
        const auto& encoded = tables.encode[byte];
        const auto index = static_cast<std::ptrdiff_t>(symbols.size());
        if (index != 0)
            symbols.back().next = index;
        symbols.push_back({encoded, index - 1, -1});
    }
    const auto length = static_cast<std::ptrdiff_t>(symbols.size());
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
            throw std::runtime_error("mpt tokenizer produced a symbol outside its vocabulary");
        if (out.size() >= max_tokens)
            throw too_many_tokens(max_tokens);
        out.push_back(it->second);
    }
}

void Tokenizer::State::encode_text(std::string_view text, std::vector<std::int32_t>& out,
                                   std::size_t max_tokens) const {
    // Each ByteLevel glyph represents one source byte. Reject large normalized
    // segments before allocating BPE symbols.
    if (!text.empty() && 1 + (text.size() - 1) / longest_source_token > max_tokens - out.size())
        throw std::invalid_argument("MPT normalized prefix cannot fit the token budget");
    for_each_word(text, [&](std::string_view word) { encode_word(word, out, max_tokens); });
}

Tokenizer::Tokenizer(std::unique_ptr<State> state) : state_(std::move(state)) {}
Tokenizer::~Tokenizer() = default;

std::unique_ptr<Tokenizer> Tokenizer::create(std::string_view tokenizer_json) {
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
            throw std::runtime_error("mpt tokenizer.json repeats the key '" +
                                     parsed.get<std::string>() + "'");
        return true;
    };
    try {
        json = nlohmann::json::parse(tokenizer_json.begin(), tokenizer_json.end(),
                                     reject_repeated_keys);
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error(std::string("mpt cannot parse tokenizer.json: ") + error.what());
    }
    auto state = std::make_unique<State>();
    state->parse(json);
    return std::unique_ptr<Tokenizer>(new Tokenizer(std::move(state)));
}

std::int32_t Tokenizer::max_id() const {
    return state_->largest_id;
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, std::size_t max_tokens) const {
    // Bound the normalization and BPE work independently of the output budget.
    constexpr std::size_t kMaxInputBytes = 16 * 1024 * 1024;
    if (text.size() > kMaxInputBytes)
        throw too_many_tokens(max_tokens);
    // A normalized scalar can decompose into at most four scalars. Four
    // UTF-8 bytes per source scalar give a conservative inverse NFC bound.
    constexpr std::size_t kMaxNfcShrink = 16;
    const auto width = std::max(state_->longest_raw_token, state_->longest_source_token);
    if (!text.empty() && (text.size() - 1) / width >= max_tokens) {
        const auto minimum_normalized_bytes = 1 + (text.size() - 1) / kMaxNfcShrink;
        if ((minimum_normalized_bytes - 1) / width >= max_tokens ||
            std::all_of(text.begin(), text.end(), [](unsigned char byte) { return byte < 0x80; }))
            throw std::invalid_argument("MPT raw prefix cannot fit the token budget");
    }
    if (std::string_view(utf8_lossy(text)) != text)
        throw std::invalid_argument("MPT requires a valid UTF-8 prefix");
    std::vector<std::int32_t> ids;
    // HF extracts non-normalized tokens before running NFC, then matches
    // normalized added tokens (the run-of-space entries) on each NFC segment.
    const auto extract = [&](std::string_view input, const State::AddedTokens& added,
                             const auto& encode_plain) {
        std::size_t plain = 0;
        for (std::size_t k = 0; k < input.size();) {
            const auto hit = std::find_if(added.begin(), added.end(), [&](const auto& token) {
                return input.compare(k, token.first.size(), token.first) == 0;
            });
            if (hit == added.end()) {
                ++k;
                continue;
            }
            encode_plain(input.substr(plain, k - plain));
            if (ids.size() >= max_tokens)
                throw too_many_tokens(max_tokens);
            ids.push_back(hit->second);
            k += hit->first.size();
            plain = k;
        }
        encode_plain(input.substr(plain));
    };

    extract(text, state_->raw_added, [&](std::string_view plain) {
        if (plain.empty())
            return;
        const auto bytes = normalize_nfc(plain);
        extract(bytes, state_->normalized_added,
                [&](std::string_view segment) { state_->encode_text(segment, ids, max_tokens); });
    });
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

} // namespace trtmc::mpt
