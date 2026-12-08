/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "tokenizer.h"

#include "json.h"

#include <algorithm>
#include <array>
#include <limits>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/unistr.h>
#include <unordered_map>
#include <unordered_set>

namespace trtmc::seed_oss {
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
        throw std::invalid_argument(std::string("Unsupported Seed-OSS tokenizer field ") + key);
}

Id read_id(const Json& value, Id limit) {
    if (!value.is_number_unsigned() ||
        value.get<std::uint64_t>() >= static_cast<std::uint64_t>(limit))
        throw std::invalid_argument("Seed-OSS tokenizer ID is outside the model vocabulary");
    return value.get<Id>();
}

void append(std::vector<Id>& ids, Id value, std::size_t budget) {
    if (ids.size() == budget)
        throw std::invalid_argument("Seed-OSS prefix exceeds the token budget");
    ids.push_back(value);
}

} // namespace

struct Tokenizer::State {
    struct Merge {
        std::size_t rank;
        Id token;
    };

    const icu::Normalizer2* nfc{};
    std::unique_ptr<icu::RegexPattern> pattern;
    std::vector<std::string> inverse;
    std::vector<std::pair<std::string, Id>> added;
    std::unordered_set<Id> special;
    std::array<Id, 256> byte_encoder;
    std::unordered_map<UChar32, unsigned char> byte_decoder;
    std::unordered_map<std::uint64_t, Merge> merges;
    std::size_t max_token_bytes{1};
    Id vocab_size{};

    State(std::string_view serialized, Id limit) : inverse(static_cast<std::size_t>(limit)) {
        const auto tokenizer = parse_no_duplicates(serialized);
        require_field(tokenizer, "truncation", nullptr);
        require_field(tokenizer, "padding", nullptr);
        const auto& model = tokenizer.at("model");
        require_field(model, "type", "BPE");
        for (const auto* key :
             {"dropout", "unk_token", "end_of_word_suffix", "continuing_subword_prefix"})
            require_field(model, key, nullptr);
        for (const auto* key : {"byte_fallback", "fuse_unk", "ignore_merges"})
            require_field(model, key, false);
        require_field(tokenizer.at("normalizer"), "type", "NFC");
        const auto& pre = tokenizer.at("pre_tokenizer");
        require_field(pre, "type", "Sequence");
        const auto& parts = pre.at("pretokenizers");
        if (!parts.is_array() || parts.size() != 2)
            throw std::invalid_argument("Seed-OSS requires Split followed by ByteLevel");
        require_field(parts[0], "type", "Split");
        require_field(parts[0], "behavior", "Isolated");
        require_field(parts[0], "invert", false);
        require_field(parts[1], "type", "ByteLevel");
        require_field(parts[1], "add_prefix_space", false);
        require_field(parts[1], "use_regex", false);
        require_field(tokenizer.at("post_processor"), "type", "ByteLevel");
        require_field(tokenizer.at("decoder"), "type", "ByteLevel");

        UErrorCode status = U_ZERO_ERROR;
        nfc = icu::Normalizer2::getNFCInstance(status);
        if (U_FAILURE(status) || nfc == nullptr)
            throw std::runtime_error("Seed-OSS NFC initialization failed");
        const auto& expression = parts[0].at("pattern").at("Regex").get_ref<const std::string&>();
        pattern.reset(
            icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(expression), 0, status));
        if (U_FAILURE(status) || !pattern)
            throw std::invalid_argument("Seed-OSS split regex is invalid");

        std::unordered_map<std::string, Id> vocab;
        const auto& vocabulary = model.at("vocab");
        if (!vocabulary.is_object() || vocabulary.size() > inverse.size())
            throw std::invalid_argument("Invalid Seed-OSS tokenizer vocabulary");
        for (const auto& [word, value] : vocabulary.items()) {
            const Id id = read_id(value, limit);
            if (word.empty() || !inverse[id].empty() ||
                static_cast<std::size_t>(id) >= vocabulary.size())
                throw std::invalid_argument("Seed-OSS base vocabulary IDs must be contiguous");
            inverse[id] = word;
            max_token_bytes = std::max(max_token_bytes, word.size());
            vocab.emplace(word, id);
        }

        const auto& rules = model.at("merges");
        if (!rules.is_array())
            throw std::invalid_argument("Seed-OSS tokenizer merges must be an array");
        for (std::size_t rank = 0; rank < rules.size(); ++rank) {
            const auto& rule = rules[rank];
            if (!rule.is_array() || rule.size() != 2)
                throw std::invalid_argument("Seed-OSS tokenizer expects pairs of merge operands");
            const auto first = rule[0].get<std::string>(), second = rule[1].get<std::string>();
            const auto left = vocab.find(first), right = vocab.find(second);
            const auto merged = vocab.find(first + second);
            if (left == vocab.end() || right == vocab.end() || merged == vocab.end() ||
                !merges.emplace(pair_key(left->second, right->second), Merge{rank, merged->second})
                     .second)
                throw std::invalid_argument("Invalid or repeated Seed-OSS BPE merge");
        }
        int extra = 256;
        for (int byte = 0; byte < 256; ++byte) {
            const bool literal =
                (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
            const UChar32 point = literal ? byte : extra++;
            byte_decoder.emplace(point, static_cast<unsigned char>(byte));
            byte_encoder[byte] = vocab.at(utf8(icu::UnicodeString(point)));
        }
        std::unordered_set<std::string> added_words;
        const auto& entries = tokenizer.at("added_tokens");
        if (!entries.is_array())
            throw std::invalid_argument("Seed-OSS added_tokens must be an array");
        std::size_t next_new_id = vocabulary.size();
        for (const auto& item : entries) {
            for (const auto* key : {"single_word", "lstrip", "rstrip", "normalized"})
                require_field(item, key, false);
            const Id id = read_id(item.at("id"), limit);
            const auto word = item.at("content").get<std::string>();
            if (word.empty() || !added_words.insert(word).second ||
                (!inverse[id].empty() && inverse[id] != word))
                throw std::invalid_argument("Invalid Seed-OSS added-token identity");
            if (inverse[id].empty()) {
                if (static_cast<std::size_t>(id) != next_new_id || vocab.find(word) != vocab.end())
                    throw std::invalid_argument("Seed-OSS added token IDs must be contiguous");
                ++next_new_id;
                inverse[id] = word;
            }
            added.emplace_back(word, id);
            max_token_bytes = std::max(max_token_bytes, word.size());
            if (item.at("special").get<bool>())
                special.insert(id);
        }
        vocab_size = static_cast<Id>(next_new_id);
    }

    void piece(std::string_view bytes, std::vector<Id>& ids, std::size_t budget) const {
        if (bytes.empty())
            return;
        struct Node {
            std::size_t previous, next;
            Id token;
        };
        using Candidate = std::tuple<std::size_t, std::size_t, Id, Id>;
        const auto end = bytes.size();
        std::vector<Node> nodes;
        nodes.reserve(end);
        for (std::size_t i = 0; i < end; ++i)
            nodes.push_back(
                {i == 0 ? end : i - 1, i + 1, byte_encoder[static_cast<unsigned char>(bytes[i])]});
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
        icu::UnicodeString normalized;
        nfc->normalize(input, normalized, status);
        auto matcher = std::unique_ptr<icu::RegexMatcher>(pattern->matcher(normalized, status));
        if (U_FAILURE(status) || !matcher)
            throw std::runtime_error("Seed-OSS tokenizer could not normalize and split input");
        std::int32_t end = 0;
        while (matcher->find(status)) {
            const auto start = matcher->start(status);
            if (start > end)
                piece(utf8(normalized.tempSubStringBetween(end, start)), ids, budget);
            end = matcher->end(status);
            piece(utf8(normalized.tempSubStringBetween(start, end)), ids, budget);
        }
        if (U_FAILURE(status))
            throw std::runtime_error("Seed-OSS tokenizer split failed");
        piece(utf8(normalized.tempSubString(end)), ids, budget);
    }
};

Tokenizer::Tokenizer(std::string_view json, Id limit)
    : state_(std::make_unique<State>(json, limit)) {}
Tokenizer::~Tokenizer() = default;

Id Tokenizer::vocab_size() const {
    return state_->vocab_size;
}

std::vector<Id> Tokenizer::encode(std::string_view text, std::size_t budget) const {
    // Bound work before normalizing. Each NFC scalar can decompose to at most
    // four source scalars. Four UTF-8 bytes per scalar gives a conservative bound.
    if (text.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
        (text.size() + 15) / 16 / state_->max_token_bytes > budget)
        throw std::invalid_argument("Seed-OSS tokenizer input is too long");
    std::vector<Id> ids;
    std::size_t offset = 0;
    std::vector<std::size_t> next;
    for (const auto& [token, id] : state_->added)
        next.push_back(text.find(token));
    while (offset < text.size()) {
        auto found = std::string_view::npos;
        std::size_t length = 0;
        Id id = 0;
        for (std::size_t i = 0; i < next.size(); ++i) {
            const auto& [word, candidate] = state_->added[i];
            if (next[i] < offset)
                next[i] = text.find(word, offset);
            if (next[i] != std::string_view::npos &&
                (next[i] < found || (next[i] == found && word.size() > length))) {
                found = next[i];
                length = word.size();
                id = candidate;
            }
        }
        state_->ordinary(
            text.substr(offset, found == std::string_view::npos ? found : found - offset), ids,
            budget);
        if (found == std::string_view::npos)
            break;
        append(ids, id, budget);
        offset = found + length;
    }
    return ids;
}

std::string Tokenizer::decode(const std::vector<Id>& ids) const {
    std::string bytes;
    for (const Id id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= state_->inverse.size())
            throw std::invalid_argument("Seed-OSS output contains an out-of-range tokenizer ID");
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

} // namespace trtmc::seed_oss
