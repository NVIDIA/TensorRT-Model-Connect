/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "tokenizer.h"

#include "json.h"
#include "unicode_categories.h"

#include <algorithm>
#include <array>
#include <limits>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unicode/regex.h>
#include <unicode/uniset.h>
#include <unicode/unistr.h>
#include <unicode/utf8.h>
#include <unordered_map>
#include <unordered_set>

namespace trtmc::arcee {
namespace {

using Id = std::int32_t;
using Json = nlohmann::json;

constexpr auto kSourceSplit =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
std::string utf8(const icu::UnicodeString& text) {
    std::string bytes;
    text.toUTF8String(bytes);
    return bytes;
}

template <std::size_t N>
std::string category_pattern(const std::array<unicode::CodePointRange, N>& ranges) {
    icu::UnicodeSet category;
    for (const auto& range : ranges)
        category.add(static_cast<UChar32>(range.first), static_cast<UChar32>(range.last));
    icu::UnicodeString pattern;
    category.toPattern(pattern, true);
    return utf8(pattern);
}

std::string split_pattern() {
    const auto letters = category_pattern(unicode::kLetterRanges);
    const auto numbers = category_pattern(unicode::kNumberRanges);
    // The reference uses Unicode 16 categories and an explicit whitespace property.
    return R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n)" + letters + numbers + "]?" + letters + "+|" +
           numbers + R"({1,3}| ?[^\p{White_Space})" + letters + numbers +
           R"(]+[\r\n]*|\p{White_Space}*[\r\n]+|\p{White_Space}+(?![^\p{White_Space}])|\p{White_Space}+)";
}

std::uint64_t pair_key(Id first, Id second) {
    return (static_cast<std::uint64_t>(first) << 32) | static_cast<std::uint32_t>(second);
}

void require_field(const Json& object, const char* key, const Json& expected) {
    if (object.at(key) != expected)
        throw std::invalid_argument(std::string("Unsupported Arcee tokenizer field ") + key);
}

Id read_id(const Json& value, Id limit) {
    if (!value.is_number_unsigned() ||
        value.get<std::uint64_t>() >= static_cast<std::uint64_t>(limit))
        throw std::invalid_argument("Arcee tokenizer ID is outside the model vocabulary");
    return value.get<Id>();
}

void append(std::vector<Id>& ids, Id value, std::size_t budget) {
    if (ids.size() == budget)
        throw std::invalid_argument("Arcee prefix exceeds the token budget");
    ids.push_back(value);
}

} // namespace

struct Tokenizer::State {
    struct Merge {
        std::size_t rank;
        Id token;
    };

    Id bos{};
    std::unordered_map<std::string, Id> vocab;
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
        require_field(tokenizer, "version", "1.0");
        require_field(tokenizer, "truncation", nullptr);
        require_field(tokenizer, "padding", nullptr);
        const auto& model = tokenizer.at("model");
        require_field(model, "type", "BPE");
        for (const auto* key :
             {"dropout", "unk_token", "end_of_word_suffix", "continuing_subword_prefix"})
            require_field(model, key, nullptr);
        for (const auto* key : {"byte_fallback", "fuse_unk"})
            require_field(model, key, false);
        require_field(model, "ignore_merges", true);
        require_field(tokenizer, "normalizer", nullptr);
        const auto& pre = tokenizer.at("pre_tokenizer");
        require_field(pre, "type", "Sequence");
        const auto& parts = pre.at("pretokenizers");
        if (!parts.is_array() || parts.size() != 2)
            throw std::invalid_argument("Arcee requires Split followed by ByteLevel");
        require_field(parts[0], "type", "Split");
        require_field(parts[0], "behavior", "Isolated");
        require_field(parts[0], "invert", false);
        require_field(parts[1], "type", "ByteLevel");
        require_field(parts[1], "add_prefix_space", false);
        require_field(parts[1], "use_regex", false);
        require_field(tokenizer.at("decoder"), "type", "ByteLevel");

        UErrorCode status = U_ZERO_ERROR;
        require_field(parts[0].at("pattern"), "Regex", kSourceSplit);
        pattern.reset(
            icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(split_pattern()), 0, status));
        if (U_FAILURE(status) || !pattern)
            throw std::invalid_argument("Arcee split regex is invalid");

        const auto& vocabulary = model.at("vocab");
        if (!vocabulary.is_object() || vocabulary.size() > inverse.size())
            throw std::invalid_argument("Invalid Arcee tokenizer vocabulary");
        for (const auto& [word, value] : vocabulary.items()) {
            const Id id = read_id(value, limit);
            if (word.empty() || !inverse[id].empty() ||
                static_cast<std::size_t>(id) >= vocabulary.size())
                throw std::invalid_argument("Arcee base vocabulary IDs must be contiguous");
            inverse[id] = word;
            max_token_bytes = std::max(max_token_bytes, word.size());
            vocab.emplace(word, id);
        }

        const auto& rules = model.at("merges");
        if (!rules.is_array())
            throw std::invalid_argument("Arcee tokenizer merges must be an array");
        for (std::size_t rank = 0; rank < rules.size(); ++rank) {
            const auto& rule = rules[rank];
            if (!rule.is_array() || rule.size() != 2)
                throw std::invalid_argument("Arcee tokenizer expects pairs of merge operands");
            const auto first = rule[0].get<std::string>(), second = rule[1].get<std::string>();
            const auto left = vocab.find(first), right = vocab.find(second);
            const auto merged = vocab.find(first + second);
            if (left == vocab.end() || right == vocab.end() || merged == vocab.end() ||
                !merges.emplace(pair_key(left->second, right->second), Merge{rank, merged->second})
                     .second)
                throw std::invalid_argument("Invalid or repeated Arcee BPE merge");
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
            throw std::invalid_argument("Arcee added_tokens must be an array");
        std::size_t next_new_id = vocabulary.size();
        for (const auto& item : entries) {
            for (const auto* key : {"single_word", "lstrip", "rstrip", "normalized"})
                require_field(item, key, false);
            const Id id = read_id(item.at("id"), limit);
            const auto word = item.at("content").get<std::string>();
            if (word.empty() || !added_words.insert(word).second ||
                (!inverse[id].empty() && inverse[id] != word))
                throw std::invalid_argument("Invalid Arcee added-token identity");
            if (inverse[id].empty()) {
                if (static_cast<std::size_t>(id) != next_new_id || vocab.find(word) != vocab.end())
                    throw std::invalid_argument("Arcee added token IDs must be contiguous");
                ++next_new_id;
                inverse[id] = word;
            }
            added.emplace_back(word, id);
            max_token_bytes = std::max(max_token_bytes, word.size());
            if (!item.at("special").is_boolean())
                throw std::invalid_argument("Arcee added-token special flag must be boolean");
            if (item.at("special").get<bool>())
                special.insert(id);
        }
        vocab_size = static_cast<Id>(next_new_id);
        if (vocab_size != limit)
            throw std::invalid_argument("Arcee tokenizer must map every model token ID");

        const auto& post = tokenizer.at("post_processor");
        require_field(post, "type", "Sequence");
        const auto& processors = post.at("processors");
        if (!processors.is_array() || processors.size() != 2)
            throw std::invalid_argument("Arcee requires ByteLevel and a BOS template");
        require_field(processors[0], "type", "ByteLevel");
        const auto& layout = processors[1];
        require_field(layout, "type", "TemplateProcessing");
        const auto& special_tokens = layout.at("special_tokens");
        if (!special_tokens.is_object() || special_tokens.size() != 1)
            throw std::invalid_argument("Invalid Arcee template special tokens");
        const auto item = special_tokens.begin();
        const auto& symbol = item.key();
        const auto& ids = item.value().at("ids");
        if (!ids.is_array() || ids.size() != 1)
            throw std::invalid_argument("Invalid Arcee template BOS ID");
        bos = read_id(ids[0], limit);
        require_field(item.value(), "id", symbol);
        require_field(item.value(), "tokens", Json::array({symbol}));
        require_field(layout, "single",
                      Json::array({{{"SpecialToken", {{"id", symbol}, {"type_id", 0}}}},
                                   {{"Sequence", {{"id", "A"}, {"type_id", 0}}}}}));
        if (inverse[bos] != symbol || special.count(bos) == 0)
            throw std::invalid_argument("Arcee template BOS does not match an added special token");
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
        std::string encoded;
        for (const unsigned char byte : bytes)
            encoded += inverse[byte_encoder[byte]];
        if (const auto match = vocab.find(encoded); match != vocab.end()) {
            append(ids, match->second, budget);
            return;
        }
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
        const auto length = static_cast<std::int32_t>(bytes.size());
        for (std::int32_t offset = 0; offset < length;) {
            UChar32 point;
            U8_NEXT(bytes.data(), offset, length, point);
            if (point < 0)
                throw std::invalid_argument("Arcee input is not valid UTF-8");
        }
        UErrorCode status = U_ZERO_ERROR;
        const auto input = icu::UnicodeString::fromUTF8(
            icu::StringPiece(bytes.data(), static_cast<std::int32_t>(bytes.size())));
        auto matcher = std::unique_ptr<icu::RegexMatcher>(pattern->matcher(input, status));
        if (U_FAILURE(status) || !matcher)
            throw std::runtime_error("Arcee tokenizer could not split input");
        std::int32_t end = 0;
        while (matcher->find(status)) {
            const auto start = matcher->start(status);
            if (start > end)
                piece(utf8(input.tempSubStringBetween(end, start)), ids, budget);
            end = matcher->end(status);
            piece(utf8(input.tempSubStringBetween(start, end)), ids, budget);
        }
        if (U_FAILURE(status))
            throw std::runtime_error("Arcee tokenizer split failed");
        piece(utf8(input.tempSubString(end)), ids, budget);
    }
};

Tokenizer::Tokenizer(std::string_view json, Id limit)
    : state_(std::make_unique<State>(json, limit)) {}
Tokenizer::~Tokenizer() = default;

Id Tokenizer::vocab_size() const {
    return state_->vocab_size;
}

Id Tokenizer::bos_id() const {
    return state_->bos;
}

std::vector<Id> Tokenizer::encode(std::string_view text, std::size_t budget) const {
    // Every input byte contributes to a token and no token exceeds this bound.
    if (text.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
        budget == 0 || (!text.empty() && (text.size() - 1) / state_->max_token_bytes >= budget - 1))
        throw std::invalid_argument("Arcee tokenizer input is too long");
    std::vector<Id> ids;
    append(ids, state_->bos, budget);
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
            throw std::invalid_argument("Arcee output contains an out-of-range tokenizer ID");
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

} // namespace trtmc::arcee
