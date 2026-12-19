/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/d1/runtime/tokenizer.h"

#include "families/d1/runtime/unicode_tables.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <functional>
#include <limits>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <unordered_set>

namespace trtmc::d1 {
namespace {
using Json = nlohmann::json;

constexpr std::string_view kSplitRegex =
    R"('(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s)";

struct Unit {
    char32_t codepoint;
    std::size_t size;
};

// Decode one UTF-8 scalar value; the tokenizer only accepts well-formed text.
Unit decode(std::string_view text, std::size_t offset) {
    const auto first = static_cast<unsigned char>(text[offset]);
    if (first < 0x80U)
        return {first, 1};
    std::size_t size = 0;
    char32_t value = 0;
    if (first >= 0xC2U && first <= 0xDFU) {
        size = 2;
        value = first & 0x1FU;
    } else if (first >= 0xE0U && first <= 0xEFU) {
        size = 3;
        value = first & 0x0FU;
    } else if (first >= 0xF0U && first <= 0xF4U) {
        size = 4;
        value = first & 0x07U;
    } else {
        throw std::invalid_argument("text is not valid UTF-8");
    }
    if (size > text.size() - offset)
        throw std::invalid_argument("text is not valid UTF-8");
    for (std::size_t i = 1; i < size; ++i) {
        const auto byte = static_cast<unsigned char>(text[offset + i]);
        if ((byte & 0xC0U) != 0x80U)
            throw std::invalid_argument("text is not valid UTF-8");
        value = (value << 6U) | (byte & 0x3FU);
    }
    const bool overlong = (size == 3 && value < 0x800) || (size == 4 && value < 0x10000);
    if (overlong || value > 0x10FFFF || (value >= 0xD800 && value <= 0xDFFF))
        throw std::invalid_argument("text is not valid UTF-8");
    return {value, size};
}

template <std::size_t N>
bool in_ranges(char32_t value, const std::array<unicode_data::Range, N>& ranges) {
    const auto end =
        std::upper_bound(ranges.begin(), ranges.end(), value,
                         [](char32_t v, const unicode_data::Range& r) { return v < r.first; });
    return end != ranges.begin() && value <= std::prev(end)->last;
}

bool is_letter(char32_t value) {
    return in_ranges(value, unicode_data::kLetters);
}
bool is_number(char32_t value) {
    return in_ranges(value, unicode_data::kNumbers);
}
// The White_Space property, which is what `\s` matches in the reference regex engine.
bool is_space(char32_t value) {
    return value == ' ' || (value >= 0x09 && value <= 0x0D) || value == 0x85 || value == 0xA0 ||
           value == 0x1680 || (value >= 0x2000 && value <= 0x200A) || value == 0x2028 ||
           value == 0x2029 || value == 0x202F || value == 0x205F || value == 0x3000;
}
bool is_newline(char32_t value) {
    return value == '\r' || value == '\n';
}
bool is_other(char32_t value) {
    return !is_space(value) && !is_letter(value) && !is_number(value);
}

// `'(?i:[sdmt]|ll|ve|re)`. Case-insensitive matching folds U+017F (long s) to `s`.
std::size_t contraction(std::string_view text, std::size_t at) {
    if (text[at] != '\'' || at + 1 >= text.size())
        return 0;
    const auto next = decode(text, at + 1);
    const char32_t lower =
        next.codepoint < 0x80
            ? static_cast<char32_t>(std::tolower(static_cast<int>(next.codepoint)))
            : next.codepoint;
    if (lower == 's' || lower == 'd' || lower == 'm' || lower == 't' || next.codepoint == 0x17F)
        return 1 + next.size;
    if (at + 2 >= text.size())
        return 0;
    const auto second = static_cast<unsigned char>(text[at + 2]);
    auto fold = [](unsigned char c) { return static_cast<char>(std::tolower(c)); };
    const std::string pair{static_cast<char>(lower), fold(second)};
    if (next.codepoint < 0x80 && second < 0x80 && (pair == "ll" || pair == "ve" || pair == "re"))
        return 3;
    return 0;
}

std::size_t run(std::string_view text, std::size_t at, bool (*keep)(char32_t),
                std::size_t limit = std::numeric_limits<std::size_t>::max()) {
    for (std::size_t count = 0; at < text.size() && count < limit; ++count) {
        const auto unit = decode(text, at);
        if (!keep(unit.codepoint))
            break;
        at += unit.size;
    }
    return at;
}

std::size_t next_piece(std::string_view text, std::size_t at) {
    if (const auto size = contraction(text, at))
        return at + size;
    const auto first = decode(text, at);
    // [^\r\n\p{L}\p{N}]?\p{L}+
    if (is_letter(first.codepoint))
        return run(text, at, is_letter);
    if (!is_newline(first.codepoint) && !is_number(first.codepoint) &&
        at + first.size < text.size() && is_letter(decode(text, at + first.size).codepoint))
        return run(text, at + first.size, is_letter);
    // \p{N}{1,3}
    if (is_number(first.codepoint))
        return run(text, at, is_number, 3);
    // ` ?[^\s\p{L}\p{N}]+[\r\n]*`
    const std::size_t other = first.codepoint == ' ' ? at + 1 : at;
    if (other < text.size() && is_other(decode(text, other).codepoint))
        return run(text, run(text, other, is_other), is_newline);
    // \s*[\r\n] | \s+(?!\S) | \s
    std::size_t end = at, last_newline = at, last_start = at;
    while (end < text.size()) {
        const auto unit = decode(text, end);
        if (!is_space(unit.codepoint))
            break;
        last_start = end;
        end += unit.size;
        if (is_newline(unit.codepoint))
            last_newline = end;
    }
    if (last_newline > at)
        return last_newline;
    if (end < text.size() && last_start > at)
        return last_start;
    return end;
}

// GPT-2's byte-to-character table: printable bytes map to themselves, the others to U+0100 on.
const std::array<std::string, 256>& byte_alphabet() {
    static const std::array<std::string, 256> table = [] {
        std::array<std::string, 256> result;
        int extra = 0;
        for (int byte = 0; byte < 256; ++byte) {
            const bool printable = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                                   (byte >= 174 && byte <= 255);
            const char32_t value = printable ? byte : 256 + extra++;
            std::string utf8;
            if (value < 0x80) {
                utf8.push_back(static_cast<char>(value));
            } else {
                utf8.push_back(static_cast<char>(0xC0 | (value >> 6)));
                utf8.push_back(static_cast<char>(0x80 | (value & 0x3F)));
            }
            result[byte] = utf8;
        }
        return result;
    }();
    return table;
}

std::uint64_t pair_key(std::int32_t left, std::int32_t right) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32U) |
           static_cast<std::uint32_t>(right);
}

const Json& field(const Json& object, const char* name) {
    const auto found = object.find(name);
    if (found == object.end())
        throw std::invalid_argument(std::string("tokenizer.json lacks ") + name);
    return *found;
}

bool is_false(const Json& object, const char* name) {
    const auto found = object.find(name);
    return found != object.end() && found->is_boolean() && !found->get<bool>();
}

void check_pre_tokenizer(const Json& pre) {
    const auto& parts = field(pre, "pretokenizers");
    if (field(pre, "type") != "Sequence" || !parts.is_array() || parts.size() != 2)
        throw std::invalid_argument(
            "unsupported pre_tokenizer: expected Sequence[Split, ByteLevel]");
    const auto& split = parts[0];
    const auto& pattern = field(split, "pattern");
    if (field(split, "type") != "Split" || field(split, "behavior") != "Isolated" ||
        !is_false(split, "invert") || !pattern.is_object() || pattern.size() != 1 ||
        !pattern.contains("Regex") || pattern["Regex"] != kSplitRegex)
        throw std::invalid_argument("unsupported Split pre-tokenizer pattern or behavior");
    const auto& bytes = parts[1];
    if (!bytes.is_object() || bytes.size() != 4 || field(bytes, "type") != "ByteLevel" ||
        !is_false(bytes, "add_prefix_space") || !is_false(bytes, "use_regex") ||
        !field(bytes, "trim_offsets").is_boolean())
        throw std::invalid_argument("unsupported ByteLevel pre-tokenizer options");
}

} // namespace

std::vector<std::string_view> split_pretokens(std::string_view text) {
    std::vector<std::string_view> pieces;
    for (std::size_t at = 0; at < text.size();) {
        const auto end = next_piece(text, at);
        pieces.push_back(text.substr(at, end - at));
        at = end;
    }
    return pieces;
}

Tokenizer::Tokenizer(std::string_view tokenizer_json) {
    if (tokenizer_json.find('\0') != std::string_view::npos)
        throw std::invalid_argument("invalid tokenizer.json: raw NUL byte");
    const auto root = Json::parse(tokenizer_json.begin(), tokenizer_json.end());
    if (!root.is_object())
        throw std::invalid_argument("tokenizer.json must be an object");
    for (const char* absent : {"normalizer", "truncation"}) {
        if (!field(root, absent).is_null())
            throw std::invalid_argument(std::string("unsupported tokenizer.json ") + absent);
    }
    // Padding to the longest sequence of a batch leaves a single sequence unchanged.
    const auto& padding = field(root, "padding");
    if (!padding.is_null()) {
        if (!padding.is_object() || padding.size() != 6 ||
            field(padding, "strategy") != "BatchLongest" ||
            !field(padding, "pad_to_multiple_of").is_null() ||
            !field(padding, "direction").is_string() ||
            (padding["direction"] != "Left" && padding["direction"] != "Right") ||
            !field(padding, "pad_id").is_number_unsigned() ||
            padding["pad_id"].get<std::uint64_t>() > std::numeric_limits<std::uint32_t>::max() ||
            !field(padding, "pad_type_id").is_number_unsigned() ||
            padding["pad_type_id"].get<std::uint64_t>() >
                std::numeric_limits<std::uint32_t>::max() ||
            !field(padding, "pad_token").is_string())
            throw std::invalid_argument("unsupported tokenizer.json padding");
    }
    check_pre_tokenizer(field(root, "pre_tokenizer"));
    const auto& post = field(root, "post_processor");
    if (!post.is_null() &&
        (!post.is_object() || post.size() != 4 || field(post, "type") != "ByteLevel" ||
         !field(post, "add_prefix_space").is_boolean() ||
         !field(post, "trim_offsets").is_boolean() || !field(post, "use_regex").is_boolean()))
        throw std::invalid_argument("unsupported tokenizer.json post_processor");

    const auto& model = field(root, "model");
    if (field(model, "type") != "BPE" || !field(model, "dropout").is_null() ||
        !field(model, "unk_token").is_null() ||
        !field(model, "continuing_subword_prefix").is_null() ||
        !field(model, "end_of_word_suffix").is_null() || !is_false(model, "fuse_unk") ||
        !is_false(model, "byte_fallback") || !field(model, "ignore_merges").is_boolean() ||
        !field(model, "ignore_merges").get<bool>())
        throw std::invalid_argument("unsupported BPE model options");

    const auto& vocab = field(model, "vocab");
    if (!vocab.is_object() || vocab.empty())
        throw std::invalid_argument("tokenizer.json vocab must be a non-empty object");
    std::unordered_set<std::int32_t> ids;
    for (const auto& [token, id] : vocab.items()) {
        if (!id.is_number_unsigned() || id.get<std::uint64_t>() >= vocab.size())
            throw std::invalid_argument("vocabulary ids must be 0..N-1");
        const auto value = id.get<std::int32_t>();
        if (!ids.insert(value).second)
            throw std::invalid_argument("vocabulary id given to two tokens");
        vocab_.emplace(token, value);
    }
    id_limit_ = static_cast<std::int32_t>(vocab.size());
    for (const auto& entry : vocab_) {
        // A vocabulary entry spells bytes in the byte-level alphabet, one character per byte.
        std::size_t characters = 0;
        for (const char c : entry.first)
            characters += (static_cast<unsigned char>(c) & 0xC0U) != 0x80U;
        longest_token_bytes_ = std::max(longest_token_bytes_, characters);
    }
    for (const auto& symbol : byte_alphabet()) {
        if (!vocab_.count(symbol))
            throw std::invalid_argument("vocabulary lacks a byte-level symbol");
    }

    const auto& merges = field(model, "merges");
    if (!merges.is_array())
        throw std::invalid_argument("tokenizer.json merges must be an array");
    std::int32_t rank = 0;
    int merge_kind = 0; // 1 = string, 2 = 2-element array
    for (const auto& rule : merges) {
        std::string left, right;
        if (rule.is_array() && rule.size() == 2 && rule[0].is_string() && rule[1].is_string()) {
            if (merge_kind == 1)
                throw std::invalid_argument("BPE merges must not mix string and array rules");
            merge_kind = 2;
            left = rule[0].get<std::string>();
            right = rule[1].get<std::string>();
        } else if (rule.is_string()) {
            if (merge_kind == 2)
                throw std::invalid_argument("BPE merges must not mix string and array rules");
            merge_kind = 1;
            const auto text = rule.get<std::string>();
            const auto space = text.find(' ');
            if (space == std::string::npos || text.find(' ', space + 1) != std::string::npos)
                throw std::invalid_argument("a merge rule must name exactly one pair");
            left = text.substr(0, space);
            right = text.substr(space + 1);
        } else {
            throw std::invalid_argument("a merge rule must name exactly one pair");
        }
        const auto a = vocab_.find(left), b = vocab_.find(right), c = vocab_.find(left + right);
        if (a == vocab_.end() || b == vocab_.end() || c == vocab_.end())
            throw std::invalid_argument("a merge rule names a symbol outside the vocabulary");
        if (!merges_.emplace(pair_key(a->second, b->second), Merge{rank++, c->second}).second)
            throw std::invalid_argument("a merge rule repeats a pair");
    }

    const auto& added = field(root, "added_tokens");
    if (!added.is_array())
        throw std::invalid_argument("tokenizer.json added_tokens must be an array");
    for (const auto& entry : added) {
        const auto& content = field(entry, "content");
        const auto& id = field(entry, "id");
        if (!content.is_string() || content.get<std::string>().empty() ||
            !id.is_number_unsigned() ||
            id.get<std::uint64_t>() >
                static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max() - 1))
            throw std::invalid_argument("an added token needs non-empty content and an id");
        for (const char* option : {"single_word", "lstrip", "rstrip", "normalized"}) {
            if (!is_false(entry, option))
                throw std::invalid_argument(std::string("unsupported added-token option ") +
                                            option);
        }
        const auto text = content.get<std::string>();
        const auto value = id.get<std::int32_t>();
        const auto in_vocab = vocab_.find(text);
        // The reference numbers new added tokens consecutively after the vocabulary.
        if ((in_vocab != vocab_.end() && in_vocab->second != value) ||
            (in_vocab == vocab_.end() && value != id_limit_))
            throw std::invalid_argument(
                "an added token's id disagrees with the reference numbering");
        if (!added_ids_.emplace(text, value).second)
            throw std::invalid_argument("an added token is listed twice");
        if (in_vocab == vocab_.end() && !ids.insert(value).second)
            throw std::invalid_argument("an added token reuses another token's id");
        added_.push_back({text, value});
        added_first_bytes_[static_cast<unsigned char>(text.front())] = true;
        longest_token_bytes_ = std::max(longest_token_bytes_, text.size());
        id_limit_ = std::max(id_limit_, value + 1);
    }
    std::stable_sort(added_.begin(), added_.end(), [](const AddedToken& a, const AddedToken& b) {
        return a.content.size() > b.content.size();
    });
}

std::int32_t Tokenizer::token_id(std::string_view token) const {
    const std::string key(token);
    if (const auto found = added_ids_.find(key); found != added_ids_.end())
        return found->second;
    if (const auto found = vocab_.find(key); found != vocab_.end())
        return found->second;
    return -1;
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text) const {
    return encode(text, std::numeric_limits<std::size_t>::max());
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, std::size_t limit) const {
    // No token covers more than longest_token_bytes_ bytes: refuse a text that cannot fit
    // before scanning it.
    const std::size_t fewest =
        text.size() / longest_token_bytes_ + (text.size() % longest_token_bytes_ != 0);
    if (fewest > limit)
        throw TokenBudgetExceeded("the text needs more tokens than allowed");
    std::vector<std::int32_t> ids;
    std::size_t plain = 0;
    for (std::size_t at = 0; at < text.size();) {
        if (!added_first_bytes_[static_cast<unsigned char>(text[at])]) {
            ++at;
            continue;
        }
        const AddedToken* match = nullptr;
        for (const auto& token : added_) {
            if (text.compare(at, token.content.size(), token.content) == 0) {
                match = &token;
                break;
            }
        }
        if (match == nullptr) {
            ++at;
            continue;
        }
        encode_segment(text.substr(plain, at - plain), ids, limit);
        if (ids.size() >= limit)
            throw TokenBudgetExceeded("the text needs more tokens than allowed");
        ids.push_back(match->id);
        at += match->content.size();
        plain = at;
    }
    encode_segment(text.substr(plain), ids, limit);
    return ids;
}

void Tokenizer::encode_segment(std::string_view text, std::vector<std::int32_t>& ids,
                               std::size_t limit) const {
    for (std::size_t at = 0; at < text.size();) {
        const auto end = next_piece(text, at);
        // A piece needs at least one token per longest-token length of bytes: refuse one that
        // cannot fit before allocating its symbols.
        const std::size_t room = limit - std::min(limit, ids.size());
        if ((end - at + longest_token_bytes_ - 1) / longest_token_bytes_ > room)
            throw TokenBudgetExceeded("the text needs more tokens than allowed");
        encode_piece(text.substr(at, end - at), ids, limit);
        at = end;
    }
}

void Tokenizer::encode_piece(std::string_view piece, std::vector<std::int32_t>& ids,
                             std::size_t limit) const {
    const auto& alphabet = byte_alphabet();
    std::string mapped;
    std::vector<std::int32_t> symbols;
    for (const char byte : piece) {
        const auto& symbol = alphabet[static_cast<unsigned char>(byte)];
        mapped += symbol;
        symbols.push_back(vocab_.at(symbol));
    }
    if (const auto whole = vocab_.find(mapped); whole != vocab_.end()) { // ignore_merges
        if (ids.size() >= limit)
            throw TokenBudgetExceeded("the text needs more tokens than allowed");
        ids.push_back(whole->second);
        return;
    }
    // Lowest rank first, then the leftmost position, re-ranked after every merge.
    struct Candidate {
        std::int32_t rank;
        std::size_t position;
        std::int32_t result;
        bool operator>(const Candidate& other) const {
            return rank != other.rank ? rank > other.rank : position > other.position;
        }
    };
    const std::size_t count = symbols.size();
    std::size_t remaining = count;
    std::vector<std::size_t> next(count), previous(count);
    std::vector<bool> alive(count, true);
    for (std::size_t i = 0; i < count; ++i) {
        next[i] = i + 1;
        previous[i] = i == 0 ? count : i - 1;
    }
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
    auto offer = [&](std::size_t left) {
        if (left >= count || next[left] >= count)
            return;
        const auto found = merges_.find(pair_key(symbols[left], symbols[next[left]]));
        if (found != merges_.end())
            queue.push({found->second.rank, left, found->second.result});
    };
    for (std::size_t i = 0; i + 1 < count; ++i)
        offer(i);
    while (!queue.empty()) {
        const auto top = queue.top();
        queue.pop();
        const auto left = top.position;
        if (!alive[left] || next[left] >= count)
            continue;
        const auto found = merges_.find(pair_key(symbols[left], symbols[next[left]]));
        if (found == merges_.end() || found->second.result != top.result)
            continue;
        const auto right = next[left];
        symbols[left] = top.result;
        alive[right] = false;
        --remaining;
        next[left] = next[right];
        if (next[left] < count)
            previous[next[left]] = left;
        if (previous[left] < count)
            offer(previous[left]);
        offer(left);
    }
    if (remaining > limit - std::min(limit, ids.size()))
        throw TokenBudgetExceeded("the text needs more tokens than allowed");
    for (std::size_t i = 0; i < count; i = next[i]) {
        if (ids.size() >= limit)
            throw TokenBudgetExceeded("the text needs more tokens than allowed");
        ids.push_back(symbols[i]);
    }
}

} // namespace trtmc::d1
