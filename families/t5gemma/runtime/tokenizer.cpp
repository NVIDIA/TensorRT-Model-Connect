/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/t5gemma/runtime/tokenizer.h"

#include <algorithm>
#include <limits>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <tuple>

namespace trtmc::t5gemma {
namespace {

using Json = nlohmann::json;
constexpr std::string_view kSpace = "▁";
constexpr std::string_view kReplacement = "\xef\xbf\xbd";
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

bool valid_utf8(std::string_view text) {
    while (!text.empty()) {
        const auto count = utf8_unit(text);
        if (count == 0)
            return false;
        text.remove_prefix(count);
    }
    return true;
}

void validate_format(const Json& root) {
    const auto& model = root.at("model");
    if (model.at("type") != "BPE" || model.at("byte_fallback") != true ||
        !model.at("dropout").is_null() || model.value("ignore_merges", false) ||
        !model.at("continuing_subword_prefix").is_null() ||
        !model.at("end_of_word_suffix").is_null())
        throw std::invalid_argument("Unsupported T5Gemma BPE model");
    const Json normalizer = {
        {"type", "Replace"}, {"pattern", {{"String", " "}}}, {"content", kSpace}};
    const Json splitter = {{"type", "Split"},
                           {"pattern", {{"String", " "}}},
                           {"behavior", "MergedWithPrevious"},
                           {"invert", false}};
    const Json decoder = {
        {"type", "Sequence"},
        {"decoders",
         Json::array({{{"type", "Replace"}, {"pattern", {{"String", kSpace}}}, {"content", " "}},
                      {{"type", "ByteFallback"}},
                      {{"type", "Fuse"}}})}};
    const auto& post = root.at("post_processor");
    const Json single = Json::array({{{"Sequence", {{"id", "A"}, {"type_id", 0}}}}});
    if (root.at("normalizer") != normalizer || root.at("pre_tokenizer") != splitter ||
        root.at("decoder") != decoder || post.at("type") != "TemplateProcessing" ||
        post.at("single") != single || !root.at("truncation").is_null() ||
        !root.at("padding").is_null())
        throw std::invalid_argument("Unsupported T5Gemma tokenizer processing");
}

std::int32_t vocabulary_id(const Json& value, std::int32_t vocab_size) {
    if (!value.is_number_unsigned())
        throw std::invalid_argument("Invalid T5Gemma vocabulary ID");
    const auto id = value.get<std::uint64_t>();
    if (id >= static_cast<std::uint64_t>(vocab_size))
        throw std::invalid_argument("Invalid T5Gemma vocabulary ID");
    return static_cast<std::int32_t>(id);
}

std::unordered_map<std::string, std::int32_t> parse_vocabulary(const Json& raw,
                                                               std::int32_t vocab_size) {
    if (vocab_size <= 0 || !raw.is_object() || raw.size() != static_cast<std::size_t>(vocab_size))
        throw std::invalid_argument("T5Gemma tokenizer vocabulary size does not match the engine");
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

void flush_bytes(std::string& output, std::string& bytes) {
    if (valid_utf8(bytes)) {
        output += bytes;
    } else {
        for (std::size_t i = 0; i < bytes.size(); ++i)
            output += kReplacement;
    }
    bytes.clear();
}

} // namespace

Tokenizer::Tokenizer(std::string_view json, std::int32_t vocab_size) {
    const auto root = Json::parse(json.begin(), json.end());
    validate_format(root);
    const auto& model = root.at("model");
    vocab_ = parse_vocabulary(model.at("vocab"), vocab_size);
    tokens_.resize(vocab_.size());
    special_.resize(vocab_.size());
    token_bytes_.resize(vocab_.size(), -1);
    read_vocabulary(vocab_);
    for (unsigned byte = 0; byte < byte_ids_.size(); ++byte) {
        if (const auto raw = vocab_.find(byte_token(byte)); raw != vocab_.end()) {
            byte_ids_[byte] = raw->second;
            token_bytes_[static_cast<std::size_t>(raw->second)] = static_cast<int>(byte);
            continue;
        }
        // A directly represented ASCII character never needs byte fallback.
        const auto literal = vocab_.find(std::string(1, static_cast<char>(byte)));
        if (byte >= 0x80 || literal == vocab_.end())
            throw std::invalid_argument("Incomplete T5Gemma byte-fallback vocabulary");
        byte_ids_[byte] = literal->second;
    }
    const auto& added_tokens = root.at("added_tokens");
    if (!added_tokens.is_array())
        throw std::invalid_argument("T5Gemma added_tokens must be an array");
    for (const auto& token : added_tokens) {
        if (token.at("single_word") != false || token.at("lstrip") != false ||
            token.at("rstrip") != false || token.at("normalized") != false)
            throw std::invalid_argument("Unsupported T5Gemma added token flags");
        auto value = token.at("content").get<std::string>();
        const auto id = vocab_.at(value);
        if (vocabulary_id(token.at("id"), vocab_size) != id)
            throw std::invalid_argument("T5Gemma tokenizer added token ID does not match");
        const auto index = static_cast<std::size_t>(id);
        const bool special = token.at("special").get<bool>();
        special_[index] = special_[index] || special;
        added_[static_cast<unsigned char>(value.front())].push_back(std::move(value));
    }
    for (auto& bucket : added_) {
        std::sort(bucket.begin(), bucket.end(),
                  [](const auto& a, const auto& b) { return a.size() > b.size(); });
    }
    const auto& merges = model.at("merges");
    if (!merges.is_array())
        throw std::invalid_argument("T5Gemma merges must be an array");
    merges_.reserve(merges.size());
    for (const auto& pair : merges) {
        if (!pair.is_array() || pair.size() != 2)
            throw std::invalid_argument("T5Gemma BPE merges must be token pairs");
        const auto left = pair.at(0).get<std::string>();
        const auto right = pair.at(1).get<std::string>();
        const auto inserted = merges_.emplace(merge_key(vocab_.at(left), vocab_.at(right)),
                                              Merge{merges_.size(), vocab_.at(left + right)});
        if (!inserted.second)
            throw std::invalid_argument("Duplicate T5Gemma BPE merge");
    }
}

void Tokenizer::read_vocabulary(const std::unordered_map<std::string, std::int32_t>& vocab) {
    for (const auto& [value, id] : vocab) {
        if (value.empty() || id < 0 || static_cast<std::size_t>(id) >= tokens_.size() ||
            !tokens_[static_cast<std::size_t>(id)].empty())
            throw std::invalid_argument(
                "T5Gemma tokenizer vocabulary IDs must be unique and dense");
        tokens_[static_cast<std::size_t>(id)] = value;
        longest_token_ = std::max(longest_token_, value.size());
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
            throw std::invalid_argument("T5Gemma requires UTF-8 source text");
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

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, std::size_t limit) const {
    // Every emitted token can account for at most its vocabulary entry's byte length.
    if (text.empty() || (text.size() - 1) / longest_token_ >= limit)
        throw std::invalid_argument("T5Gemma source text is outside the encoder capacity");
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
        if (output.size() > limit)
            throw std::invalid_argument("T5Gemma source exceeds the encoder capacity");
    }
    encode_segment(text.substr(start), output);
    if (output.empty() || output.size() > limit)
        throw std::invalid_argument("T5Gemma source token count is outside the encoder capacity");
    return output;
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::string output;
    std::string bytes;
    for (const auto id : ids) {
        const auto index = static_cast<std::size_t>(id);
        if (index >= tokens_.size())
            throw std::invalid_argument("T5Gemma decoder token ID is outside the vocabulary");
        if (special_[index])
            continue;
        const auto byte = token_bytes_[index];
        if (byte >= 0) {
            bytes.push_back(static_cast<char>(byte));
            continue;
        }
        flush_bytes(output, bytes);
        std::string_view token = tokens_[index];
        for (auto position = token.find(kSpace); position != std::string_view::npos;
             position = token.find(kSpace)) {
            output.append(token.substr(0, position));
            output += ' ';
            token.remove_prefix(position + kSpace.size());
        }
        output.append(token);
    }
    flush_bytes(output, bytes);
    return output;
}

} // namespace trtmc::t5gemma
