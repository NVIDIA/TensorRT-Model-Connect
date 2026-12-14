/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "tokenizer.h"

#include "json.h"

#include <algorithm>
#include <array>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unicode/regex.h>
#include <unicode/unistr.h>
#include <unordered_map>
#include <unordered_set>

namespace trtmc::dbrx {
namespace {

using Id = std::int32_t;
using Json = nlohmann::json;

std::string utf8(const icu::UnicodeString& text) {
    std::string bytes;
    text.toUTF8String(bytes);
    return bytes;
}

std::uint64_t pair_key(Id first, Id second) {
    return (static_cast<std::uint64_t>(first) << 32) | static_cast<std::uint32_t>(second);
}

void require_field(const Json& object, const char* key, const Json& expected) {
    if (object.at(key) != expected)
        throw std::invalid_argument(std::string("Unsupported DBRX tokenizer field ") + key);
}

void require_bool(const Json& object, const char* key) {
    if (!object.at(key).is_boolean())
        throw std::invalid_argument(std::string("Expected boolean DBRX tokenizer field ") + key);
}

void require_empty_or_null(const Json& object, const char* key) {
    const auto& val = object.at(key);
    if (!val.is_null() && !(val.is_string() && val.get_ref<const std::string&>().empty()))
        throw std::invalid_argument(std::string("Unsupported DBRX tokenizer field ") + key);
}

Id read_id(const Json& value, Id limit) {
    if (!value.is_number_unsigned() ||
        value.get<std::uint64_t>() >= static_cast<std::uint64_t>(limit))
        throw std::invalid_argument("DBRX tokenizer ID is outside the model vocabulary");
    return value.get<Id>();
}

void append(std::vector<Id>& ids, Id value, std::size_t budget) {
    if (ids.size() == budget)
        throw std::invalid_argument("DBRX prefix exceeds the token budget");
    ids.push_back(value);
}

} // namespace

struct Tokenizer::State {
    struct Merge {
        std::size_t rank;
        Id token;
    };

    struct TrieNode {
        std::vector<std::pair<unsigned char, std::size_t>> next;
        Id token{-1};
    };

    std::unique_ptr<icu::RegexPattern> pattern;
    std::vector<std::string> inverse;
    std::vector<TrieNode> added_trie{1};
    std::array<bool, 256> added_first_byte{};
    std::unordered_set<Id> special;
    std::array<Id, 256> byte_encoder{};
    std::unordered_map<UChar32, unsigned char> byte_decoder;
    std::unordered_map<std::uint64_t, Merge> merges;
    std::size_t max_raw_token_bytes{1};
    Id vocab_size{};

    State(std::string_view serialized, Id limit) : inverse(static_cast<std::size_t>(limit)) {
        if (limit <= 0)
            throw std::invalid_argument("DBRX tokenizer vocabulary limit must be positive");
        const auto tokenizer = parse_no_duplicates(serialized);
        if (!tokenizer.is_object())
            throw std::invalid_argument("DBRX tokenizer.json must be an object");
        require_field(tokenizer, "version", "1.0");
        require_field(tokenizer, "truncation", nullptr);
        require_field(tokenizer, "padding", nullptr);
        require_field(tokenizer, "normalizer", nullptr);
        require_field(tokenizer, "post_processor", nullptr);

        const auto& model = tokenizer.at("model");
        if (!model.is_object())
            throw std::invalid_argument("DBRX tokenizer model must be an object");
        require_field(model, "type", "BPE");
        require_field(model, "dropout", nullptr);
        require_field(model, "unk_token", nullptr);
        require_empty_or_null(model, "end_of_word_suffix");
        require_empty_or_null(model, "continuing_subword_prefix");
        for (const auto* key : {"byte_fallback", "fuse_unk", "ignore_merges"})
            require_field(model, key, false);

        const auto& pre = tokenizer.at("pre_tokenizer");
        if (!pre.is_object())
            throw std::invalid_argument("DBRX pre_tokenizer must be an object");
        require_field(pre, "type", "Sequence");
        const auto& parts = pre.at("pretokenizers");
        if (!parts.is_array() || parts.size() != 2 || !parts[0].is_object() ||
            !parts[1].is_object())
            throw std::invalid_argument("DBRX requires Split followed by ByteLevel");
        require_field(parts[0], "type", "Split");
        require_field(parts[0], "behavior", "Removed");
        require_field(parts[0], "invert", true);
        require_field(parts[1], "type", "ByteLevel");
        require_field(parts[1], "add_prefix_space", false);
        require_field(parts[1], "use_regex", false);
        require_bool(parts[1], "trim_offsets");

        const auto& decoder = tokenizer.at("decoder");
        if (!decoder.is_object())
            throw std::invalid_argument("DBRX decoder must be an object");
        require_field(decoder, "type", "ByteLevel");
        for (const auto* key : {"add_prefix_space", "trim_offsets", "use_regex"})
            require_bool(decoder, key);

        const auto& pat = parts[0].at("pattern");
        if (!pat.is_object() || !pat.at("Regex").is_string())
            throw std::invalid_argument("DBRX split pattern must declare a Regex string");
        const auto& expression = pat.at("Regex").get_ref<const std::string&>();
        if (expression.empty())
            throw std::invalid_argument("DBRX split regex must be non-empty");
        UErrorCode status = U_ZERO_ERROR;
        pattern.reset(
            icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(expression), 0, status));
        if (U_FAILURE(status) || !pattern)
            throw std::invalid_argument("DBRX split regex is invalid");

        std::unordered_map<std::string, Id> vocab;
        const auto& vocabulary = model.at("vocab");
        if (!vocabulary.is_object() || vocabulary.size() > inverse.size())
            throw std::invalid_argument("Invalid DBRX tokenizer vocabulary");
        for (const auto& [word, value] : vocabulary.items()) {
            const Id id = read_id(value, limit);
            if (word.empty() || !inverse[id].empty() ||
                static_cast<std::size_t>(id) >= vocabulary.size())
                throw std::invalid_argument("DBRX base vocabulary IDs must be contiguous");
            inverse[id] = word;
            const auto scalars =
                static_cast<std::size_t>(icu::UnicodeString::fromUTF8(word).countChar32());
            max_raw_token_bytes = std::max(max_raw_token_bytes, scalars);
            vocab.emplace(word, id);
        }

        const auto& rules = model.at("merges");
        if (!rules.is_array())
            throw std::invalid_argument("DBRX tokenizer merges must be an array");
        for (std::size_t rank = 0; rank < rules.size(); ++rank) {
            const auto& rule = rules[rank];
            if (!rule.is_array() || rule.size() != 2 || !rule[0].is_string() ||
                !rule[1].is_string())
                throw std::invalid_argument("DBRX tokenizer expects pairs of merge operands");
            const auto& first = rule[0].get_ref<const std::string&>();
            const auto& second = rule[1].get_ref<const std::string&>();
            const auto left = vocab.find(first), right = vocab.find(second);
            const auto merged = vocab.find(first + second);
            if (left == vocab.end() || right == vocab.end() || merged == vocab.end() ||
                !merges.emplace(pair_key(left->second, right->second), Merge{rank, merged->second})
                     .second)
                throw std::invalid_argument("Invalid or repeated DBRX BPE merge");
        }

        int extra = 256;
        for (int byte = 0; byte < 256; ++byte) {
            const bool literal =
                (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
            const UChar32 point = literal ? byte : extra++;
            byte_decoder.emplace(point, static_cast<unsigned char>(byte));
            const auto it = vocab.find(utf8(icu::UnicodeString(point)));
            if (it == vocab.end())
                throw std::invalid_argument("DBRX vocabulary must cover all 256 ByteLevel tokens");
            byte_encoder[static_cast<std::size_t>(byte)] = it->second;
        }

        std::unordered_set<std::string> added_words;
        const auto& entries = tokenizer.at("added_tokens");
        if (!entries.is_array())
            throw std::invalid_argument("DBRX added_tokens must be an array");
        std::size_t next_new_id = vocabulary.size();
        for (const auto& item : entries) {
            if (!item.is_object())
                throw std::invalid_argument("DBRX added_tokens entries must be objects");
            for (const auto* key : {"single_word", "lstrip", "rstrip", "normalized"})
                require_field(item, key, false);
            require_bool(item, "special");
            const Id id = read_id(item.at("id"), limit);
            if (!item.at("content").is_string())
                throw std::invalid_argument("DBRX added_token content must be a string");
            const auto word = item.at("content").get<std::string>();
            if (word.empty() || !added_words.insert(word).second ||
                (!inverse[id].empty() && inverse[id] != word))
                throw std::invalid_argument("Invalid DBRX added-token identity");
            if (inverse[id].empty()) {
                if (static_cast<std::size_t>(id) != next_new_id || vocab.find(word) != vocab.end())
                    throw std::invalid_argument("DBRX added token IDs must be contiguous");
                ++next_new_id;
                inverse[id] = word;
            }
            insert_added(word, id);
            if (item.at("special").get<bool>())
                special.insert(id);
        }
        vocab_size = static_cast<Id>(next_new_id);
    }

    void insert_added(std::string_view word, Id id) {
        added_first_byte[static_cast<unsigned char>(word[0])] = true;
        std::size_t node = 0;
        for (const char ch : word) {
            const auto byte = static_cast<unsigned char>(ch);
            std::size_t child = 0;
            for (const auto& [edge, target] : added_trie[node].next) {
                if (edge == byte) {
                    child = target;
                    break;
                }
            }
            if (child == 0) {
                child = added_trie.size();
                added_trie.push_back(TrieNode{});
                added_trie[node].next.emplace_back(byte, child);
            }
            node = child;
        }
        added_trie[node].token = id;
    }

    bool match_added_at(std::string_view text, std::size_t pos, std::size_t& length, Id& id) const {
        if (!added_first_byte[static_cast<unsigned char>(text[pos])])
            return false;
        std::size_t node = 0;
        bool matched = false;
        for (std::size_t i = pos; i < text.size(); ++i) {
            const auto byte = static_cast<unsigned char>(text[i]);
            std::size_t child = 0;
            for (const auto& [edge, target] : added_trie[node].next) {
                if (edge == byte) {
                    child = target;
                    break;
                }
            }
            if (child == 0)
                break;
            node = child;
            if (added_trie[node].token >= 0) {
                matched = true;
                length = i - pos + 1;
                id = added_trie[node].token;
            }
        }
        return matched;
    }

    void piece(std::string_view bytes, std::vector<Id>& ids, std::size_t budget) const {
        if (bytes.empty())
            return;
        const std::size_t remaining = budget > ids.size() ? budget - ids.size() : 0;
        if (remaining == 0 || (bytes.size() - 1) / max_raw_token_bytes >= remaining)
            throw std::invalid_argument("DBRX prefix exceeds the token budget");
        struct Node {
            std::size_t previous, next;
            Id token;
        };
        using Candidate = std::tuple<std::size_t, std::size_t, Id, Id>;
        const auto end = bytes.size();
        std::vector<Node> nodes;
        nodes.reserve(end);
        for (std::size_t i = 0; i < end; ++i) {
            nodes.push_back(
                {i == 0 ? end : i - 1, i + 1, byte_encoder[static_cast<unsigned char>(bytes[i])]});
        }
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
        const auto add_candidate = [&](std::size_t index) {
            if (index == end || nodes[index].next == end)
                return;
            const auto first = nodes[index].token, second = nodes[nodes[index].next].token;
            const auto it = merges.find(pair_key(first, second));
            if (it != merges.end())
                queue.emplace(it->second.rank, index, first, second);
        };
        for (std::size_t i = 0; i < end; ++i)
            add_candidate(i);
        while (!queue.empty()) {
            const auto [rank, left, first, second] = queue.top();
            queue.pop();
            auto& current = nodes[left];
            const auto right = current.next;
            if (current.token != first || right == end || nodes[right].token != second)
                continue;
            current.token = merges.at(pair_key(first, second)).token;
            current.next = nodes[right].next;
            nodes[right].token = -1;
            if (current.next != end)
                nodes[current.next].previous = left;
            add_candidate(current.previous);
            add_candidate(left);
        }
        for (std::size_t i = 0; i != end; i = nodes[i].next)
            append(ids, nodes[i].token, budget);
    }

    void ordinary(std::string_view bytes, std::vector<Id>& ids, std::size_t budget) const {
        if (bytes.empty())
            return;
        UErrorCode status = U_ZERO_ERROR;
        const auto input = icu::UnicodeString::fromUTF8(
            icu::StringPiece(bytes.data(), static_cast<std::int32_t>(bytes.size())));
        auto matcher = std::unique_ptr<icu::RegexMatcher>(pattern->matcher(input, status));
        if (U_FAILURE(status) || !matcher)
            throw std::runtime_error("DBRX tokenizer could not compile regex matcher");
        // Split(behavior="Removed", invert=true) emits only regex matches and drops non-matches.
        while (matcher->find(status)) {
            const auto start = matcher->start(status);
            const auto end = matcher->end(status);
            if (U_FAILURE(status))
                throw std::runtime_error("DBRX tokenizer split failed");
            if (end > start)
                piece(utf8(input.tempSubStringBetween(start, end)), ids, budget);
        }
        if (U_FAILURE(status))
            throw std::runtime_error("DBRX tokenizer split failed");
    }
};

Tokenizer::Tokenizer(std::string_view json, Id limit)
    : state_(std::make_unique<State>(json, limit)) {}
Tokenizer::~Tokenizer() = default;

Id Tokenizer::vocab_size() const {
    return state_->vocab_size;
}

constexpr std::size_t kMaxInputBytes = 16ULL << 20;

std::vector<Id> Tokenizer::encode(std::string_view text, std::size_t budget) const {
    if (text.size() > kMaxInputBytes)
        throw std::invalid_argument("DBRX tokenizer input exceeds maximum byte length");
    std::vector<Id> ids;
    std::size_t segment_start = 0;
    std::size_t pos = 0;
    while (pos < text.size()) {
        std::size_t length = 0;
        Id id = 0;
        if (state_->match_added_at(text, pos, length, id)) {
            if (pos > segment_start)
                state_->ordinary(text.substr(segment_start, pos - segment_start), ids, budget);
            append(ids, id, budget);
            pos += length;
            segment_start = pos;
        } else {
            ++pos;
        }
    }
    if (segment_start < text.size())
        state_->ordinary(text.substr(segment_start), ids, budget);
    return ids;
}

std::string Tokenizer::decode(const std::vector<Id>& ids) const {
    std::string bytes;
    for (const Id id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= state_->inverse.size())
            throw std::invalid_argument("DBRX output contains an out-of-range tokenizer ID");
        if (state_->inverse[id].empty() || state_->special.count(id) != 0)
            continue;
        const auto& encoded = state_->inverse[id];
        const auto word = icu::UnicodeString::fromUTF8(encoded);
        const auto start = bytes.size();
        for (std::int32_t pos = 0; pos < word.length();) {
            const UChar32 point = word.char32At(pos);
            pos += U16_LENGTH(point);
            const auto it = state_->byte_decoder.find(point);
            if (it == state_->byte_decoder.end()) {
                // ByteLevel preserves the original token if any scalar lacks a byte mapping.
                bytes.resize(start);
                bytes += encoded;
                break;
            }
            bytes.push_back(static_cast<char>(it->second));
        }
    }
    return utf8(icu::UnicodeString::fromUTF8(bytes));
}

} // namespace trtmc::dbrx
