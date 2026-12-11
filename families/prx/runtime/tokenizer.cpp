/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/prx/runtime/tokenizer.h"

#include "families/prx/runtime/json.h"

#include <algorithm>
#include <limits>
#include <queue>
#include <stdexcept>
#include <tuple>

namespace trtmc::prx {
namespace {

using Json = nlohmann::json;
constexpr std::string_view kSpace = "▁";
constexpr std::size_t kEnd = std::numeric_limits<std::size_t>::max();

std::uint64_t merge_key(std::int32_t left, std::int32_t right) {
    return (static_cast<std::uint64_t>(left) << 32) | static_cast<std::uint32_t>(right);
}

std::string byte_token(unsigned value) {
    constexpr std::string_view hex = "0123456789ABCDEF";
    std::string token = "<0x00>";
    token[3] = hex[value >> 4];
    token[4] = hex[value & 15];
    return token;
}

std::size_t utf8_unit(std::string_view text) {
    if (text.empty())
        return 0;
    const auto lead = static_cast<unsigned char>(text.front());
    if (lead < 0x80)
        return 1;
    const std::size_t count = lead >= 0xc2 && lead <= 0xdf   ? 2
                              : lead >= 0xe0 && lead <= 0xef ? 3
                              : lead >= 0xf0 && lead <= 0xf4 ? 4
                                                             : 0;
    if (count == 0 || count > text.size())
        return 0;
    const auto second = static_cast<unsigned char>(text[1]);
    if ((lead == 0xe0 && second < 0xa0) || (lead == 0xed && second >= 0xa0) ||
        (lead == 0xf0 && second < 0x90) || (lead == 0xf4 && second >= 0x90))
        return 0;
    for (const auto byte : text.substr(1, count - 1)) {
        if ((static_cast<unsigned char>(byte) & 0xc0) != 0x80)
            return 0;
    }
    return count;
}

void validate_format(const Json& root) {
    const auto& model = root.at("model");
    if (model.at("type") != "BPE" || model.at("byte_fallback") != true ||
        !model.at("dropout").is_null() || model.value("ignore_merges", false) ||
        !model.at("continuing_subword_prefix").is_null() ||
        !model.at("end_of_word_suffix").is_null())
        throw std::invalid_argument("Unsupported PRX BPE model");
    const Json normalizer = {
        {"type", "Replace"}, {"pattern", {{"String", " "}}}, {"content", kSpace}};
    const Json decoder = {
        {"type", "Sequence"},
        {"decoders",
         Json::array({{{"type", "Replace"}, {"pattern", {{"String", kSpace}}}, {"content", " "}},
                      {{"type", "ByteFallback"}},
                      {{"type", "Fuse"}}})}};
    const auto& post = root.at("post_processor");
    const Json single = Json::array({{{"Sequence", {{"id", "A"}, {"type_id", 0}}}}});
    if (root.at("normalizer") != normalizer || !root.at("pre_tokenizer").is_null() ||
        root.at("decoder") != decoder || post.at("type") != "TemplateProcessing" ||
        post.at("single") != single || !root.at("truncation").is_null() ||
        !root.at("padding").is_null())
        throw std::invalid_argument("Unsupported PRX tokenizer processing");
}

std::int32_t vocabulary_id(const Json& value, std::int32_t vocab_size) {
    if (!value.is_number_unsigned())
        throw std::invalid_argument("Invalid PRX vocabulary ID");
    const auto id = value.get<std::uint64_t>();
    if (id >= static_cast<std::uint64_t>(vocab_size))
        throw std::invalid_argument("Invalid PRX vocabulary ID");
    return static_cast<std::int32_t>(id);
}

std::unordered_map<std::string, std::int32_t> parse_vocabulary(const Json& raw,
                                                               std::int32_t vocab_size) {
    if (vocab_size <= 0 || !raw.is_object() || raw.size() != static_cast<std::size_t>(vocab_size))
        throw std::invalid_argument("PRX tokenizer vocabulary size does not match the engine");
    std::unordered_map<std::string, std::int32_t> vocab;
    vocab.reserve(raw.size());
    for (const auto& [token, id] : raw.items())
        vocab.emplace(token, vocabulary_id(id, vocab_size));
    return vocab;
}

struct Symbol {
    std::int32_t token;
    std::size_t previous;
    std::size_t next;
    bool active = true;
};

struct Candidate {
    std::size_t rank;
    std::size_t left;
    std::size_t right;
    std::int32_t token;

    bool operator>(const Candidate& other) const {
        return std::tie(rank, left) > std::tie(other.rank, other.left);
    }
};

} // namespace

Tokenizer::Tokenizer(std::string_view json, std::int32_t vocab_size) {
    const auto root = parse_unique_json(json);
    validate_format(root);
    const auto& model = root.at("model");
    vocab_ = parse_vocabulary(model.at("vocab"), vocab_size);
    tokens_.resize(vocab_.size());
    read_vocabulary(vocab_);
    for (unsigned byte = 0; byte < byte_ids_.size(); ++byte) {
        if (const auto raw = vocab_.find(byte_token(byte)); raw != vocab_.end()) {
            byte_ids_[byte] = raw->second;
            continue;
        }
        // A directly represented ASCII character never needs byte fallback.
        const auto literal = vocab_.find(std::string(1, static_cast<char>(byte)));
        if (byte >= 0x80 || literal == vocab_.end())
            throw std::invalid_argument("Incomplete PRX byte-fallback vocabulary");
        byte_ids_[byte] = literal->second;
    }
    const auto& added_tokens = root.at("added_tokens");
    if (!added_tokens.is_array())
        throw std::invalid_argument("PRX added_tokens must be an array");
    for (const auto& token : added_tokens) {
        if (token.at("single_word") != false || token.at("lstrip") != false ||
            token.at("rstrip") != false || token.at("normalized") != false)
            throw std::invalid_argument("Unsupported PRX added token flags");
        auto value = token.at("content").get<std::string>();
        const auto id = vocab_.at(value);
        if (vocabulary_id(token.at("id"), vocab_size) != id)
            throw std::invalid_argument("PRX tokenizer added token ID does not match");
        added_[static_cast<unsigned char>(value.front())].push_back(std::move(value));
    }
    for (auto& bucket : added_) {
        std::sort(bucket.begin(), bucket.end(),
                  [](const auto& a, const auto& b) { return a.size() > b.size(); });
    }
    const auto& merges = model.at("merges");
    if (!merges.is_array())
        throw std::invalid_argument("PRX merges must be an array");
    merges_.reserve(merges.size());
    for (const auto& pair : merges) {
        if (!pair.is_array() || pair.size() != 2)
            throw std::invalid_argument("PRX BPE merges must be token pairs");
        const auto left = pair.at(0).get<std::string>();
        const auto right = pair.at(1).get<std::string>();
        const auto inserted = merges_.emplace(merge_key(vocab_.at(left), vocab_.at(right)),
                                              Merge{merges_.size(), vocab_.at(left + right)});
        if (!inserted.second)
            throw std::invalid_argument("Duplicate PRX BPE merge");
    }
}

void Tokenizer::read_vocabulary(const std::unordered_map<std::string, std::int32_t>& vocab) {
    for (const auto& [value, id] : vocab) {
        if (value.empty() || id < 0 || static_cast<std::size_t>(id) >= tokens_.size() ||
            !tokens_[static_cast<std::size_t>(id)].empty())
            throw std::invalid_argument("PRX tokenizer vocabulary IDs must be unique and dense");
        tokens_[static_cast<std::size_t>(id)] = value;
    }
}

std::string_view Tokenizer::added_at(std::string_view remaining) const {
    for (const auto& token : added_[static_cast<unsigned char>(remaining.front())]) {
        if (remaining.substr(0, token.size()) == token)
            return token;
    }
    return {};
}

void Tokenizer::encode_segment(std::string_view text, std::vector<std::int32_t>& output) const {
    std::vector<Symbol> nodes;
    const auto push = [&nodes](std::int32_t token) {
        const auto index = nodes.size();
        if (index != 0)
            nodes.back().next = index;
        nodes.push_back({token, index == 0 ? kEnd : index - 1, kEnd});
    };
    while (!text.empty()) {
        const auto count = utf8_unit(text);
        if (count == 0)
            throw std::invalid_argument("PRX requires UTF-8 source text");
        const auto unit = text.substr(0, count);
        const auto normalized = unit == " " ? kSpace : unit;
        if (auto it = vocab_.find(std::string(normalized)); it != vocab_.end()) {
            push(it->second);
        } else {
            for (const auto byte : normalized)
                push(byte_ids_[static_cast<unsigned char>(byte)]);
        }
        text.remove_prefix(count);
    }
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> pending;
    const auto propose = [&](std::size_t left) {
        if (left == kEnd || nodes[left].next == kEnd)
            return;
        const auto right = nodes[left].next;
        const auto it = merges_.find(merge_key(nodes[left].token, nodes[right].token));
        if (it != merges_.end())
            pending.push({it->second.rank, left, right, it->second.token});
    };
    for (std::size_t left = 0; left < nodes.size(); ++left)
        propose(left);
    while (!pending.empty()) {
        const auto item = pending.top();
        pending.pop();
        auto& left = nodes[item.left];
        auto& right = nodes[item.right];
        if (!left.active || !right.active || left.next != item.right)
            continue;
        const auto match = merges_.find(merge_key(left.token, right.token));
        if (match == merges_.end() || match->second.rank != item.rank)
            continue;
        left.token = item.token;
        left.next = right.next;
        if (left.next != kEnd)
            nodes[left.next].previous = item.left;
        right.active = false;
        propose(left.previous);
        propose(item.left);
    }
    for (const auto& node : nodes) {
        if (node.active)
            output.push_back(node.token);
    }
}

static void validate_prompt(std::string_view text) {
    constexpr std::size_t max_prompt_bytes = 65536;
    if (text.size() > max_prompt_bytes)
        throw std::invalid_argument("PRX prompt exceeds 65536 UTF-8 bytes");
    while (!text.empty()) {
        const auto length = utf8_unit(text);
        if (length == 0)
            throw std::invalid_argument("PRX prompt must contain valid UTF-8");
        text.remove_prefix(length);
    }
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, std::size_t limit) const {
    validate_prompt(text);
    std::vector<std::int32_t> output;
    std::size_t start = 0;
    std::size_t cursor = 0;
    while (cursor < text.size()) {
        const auto added = added_at(text.substr(cursor));
        if (added.empty()) {
            ++cursor;
            continue;
        }
        encode_segment(text.substr(start, cursor - start), output);
        output.push_back(vocab_.at(std::string(added)));
        cursor += added.size();
        start = cursor;
        if (output.size() >= limit) {
            output.resize(limit);
            return output;
        }
    }
    encode_segment(text.substr(start), output);
    if (output.size() > limit)
        output.resize(limit);
    return output;
}

PromptTokens Tokenizer::encode_prompts(std::string_view positive, std::string_view negative,
                                       bool guided, std::size_t limit) const {
    PromptTokens tokens;
    if (!guided)
        validate_prompt(negative);
    tokens.positive = encode(positive, limit);
    if (guided)
        tokens.negative = encode(negative, limit);
    return tokens;
}

} // namespace trtmc::prx
