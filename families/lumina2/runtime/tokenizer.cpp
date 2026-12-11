/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lumina2/runtime/tokenizer.h"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <tuple>

namespace trtmc::lumina2 {
namespace {

constexpr std::int32_t kVocabulary = 256000;
constexpr std::string_view kSpace = "▁";

std::uint64_t pair_key(std::int32_t first, std::int32_t second) {
    return (static_cast<std::uint64_t>(first) << 32) | static_cast<std::uint32_t>(second);
}

std::int32_t token_id(const nlohmann::json& value) {
    if (!value.is_number_integer() ||
        (value.is_number_unsigned() && value.get<std::uint64_t>() >= kVocabulary))
        throw std::invalid_argument("invalid Gemma tokenizer ID");
    const auto id = value.get<std::int64_t>();
    if (id < 0 || id >= kVocabulary)
        throw std::invalid_argument("invalid Gemma tokenizer ID");
    return static_cast<std::int32_t>(id);
}

std::size_t utf8_width(std::string_view text, std::size_t i) {
    const auto lead = static_cast<unsigned char>(text[i]);
    if (lead < 0x80)
        return 1;
    const std::size_t width = lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
    if (lead < 0xC2 || lead > 0xF4 || width > text.size() - i)
        throw std::invalid_argument("invalid UTF-8 in Lumina 2 prompt");
    for (std::size_t j = 1; j < width; ++j) {
        const auto byte = static_cast<unsigned char>(text[i + j]);
        if (byte < 0x80 || byte >= 0xC0 ||
            (j == 1 && ((lead == 0xE0 && byte < 0xA0) || (lead == 0xED && byte >= 0xA0) ||
                        (lead == 0xF0 && byte < 0x90) || (lead == 0xF4 && byte >= 0x90))))
            throw std::invalid_argument("invalid UTF-8 in Lumina 2 prompt");
    }
    return width;
}

} // namespace

Tokenizer::Tokenizer(std::string_view json) {
    if (json.size() > 24 * 1024 * 1024 || json.find('\0') != std::string_view::npos)
        throw std::invalid_argument("invalid Gemma tokenizer section size or contents");
    auto root = nlohmann::json::parse(json);
    const auto& model = root.at("model");
    const auto& vocab = model.at("vocab");
    if (model.at("type") != "BPE" || !vocab.is_object() || vocab.size() != kVocabulary ||
        vocab.at("<pad>") != 0 || vocab.at("<bos>") != 2)
        throw std::invalid_argument("invalid Gemma vocabulary");
    std::vector<bool> seen(kVocabulary);
    vocab_.reserve(kVocabulary);
    for (const auto& [piece, value] : vocab.items()) {
        const auto id = token_id(value);
        if (piece.empty() || seen[id])
            throw std::invalid_argument("empty Gemma vocabulary piece or duplicate ID");
        seen[id] = true;
        vocab_.emplace(piece, id);
    }
    constexpr char hex[] = "0123456789ABCDEF";
    for (std::size_t i = 0; i < bytes_.size(); ++i) {
        const std::string piece{'<', '0', 'x', hex[i / 16], hex[i % 16], '>'};
        bytes_[i] = vocab_.at(i == 9 ? "\t" : piece);
    }
    const auto& rules = model.at("merges");
    if (!rules.is_array() || rules.empty() || rules.size() > 1000000)
        throw std::invalid_argument("invalid Gemma merge list");
    merges_.reserve(rules.size());
    for (std::size_t i = 0; i < rules.size(); ++i) {
        const auto& rule = rules[i].get_ref<const std::string&>();
        const auto sep = rule.find(' ');
        if (sep == std::string::npos || sep == 0 || sep + 1 == rule.size())
            throw std::invalid_argument("invalid Gemma merge rule");
        const auto left = rule.substr(0, sep);
        const auto right = rule.substr(sep + 1);
        const auto key = pair_key(vocab_.at(left), vocab_.at(right));
        if (!merges_.emplace(key, Merge{i, vocab_.at(left + right)}).second)
            throw std::invalid_argument("duplicate Gemma merge rule");
    }
    const auto& added = root.at("added_tokens");
    if (!added.is_array() || added.size() > 256)
        throw std::invalid_argument("invalid Gemma added tokens");
    for (const auto& token : added) {
        const auto& text = token.at("content").get_ref<const std::string&>();
        const auto id = token_id(token.at("id"));
        if (text.empty() || vocab_.at(text) != id || token.at("single_word") != false ||
            token.at("lstrip") != false || token.at("rstrip") != false ||
            token.at("normalized") != false)
            throw std::invalid_argument("invalid Gemma added token");
        auto& bucket = added_[static_cast<unsigned char>(text.front())];
        if (std::any_of(bucket.begin(), bucket.end(),
                        [&](const auto& x) { return x.first == text; }))
            throw std::invalid_argument("duplicate Gemma added token");
        bucket.emplace_back(text, id);
    }
    for (auto& bucket : added_)
        std::sort(bucket.begin(), bucket.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
}

void Tokenizer::append_segment(std::string_view text, std::vector<std::int32_t>& ids,
                               std::size_t limit) const {
    struct Node {
        std::int32_t id;
        std::size_t previous;
        std::size_t next;
    };
    constexpr auto kEnd = static_cast<std::size_t>(-1);
    std::vector<Node> nodes;
    const auto append = [&](std::int32_t id) {
        const auto i = nodes.size();
        nodes.push_back({id, i == 0 ? kEnd : i - 1, i + 1});
    };
    for (std::size_t i = 0; i < text.size();) {
        const auto width = utf8_width(text, i);
        const auto raw = text.substr(i, width);
        const auto normalized = raw == " " ? kSpace : raw;
        const auto found = vocab_.find(std::string(normalized));
        if (found != vocab_.end())
            append(found->second);
        else
            for (const unsigned char byte : normalized)
                append(bytes_[byte]);
        i += width;
    }
    if (nodes.empty())
        return;
    nodes.back().next = kEnd;
    using Candidate = std::tuple<std::size_t, std::size_t, std::size_t>;
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
    const auto schedule = [&](std::size_t left) {
        if (left == kEnd || nodes[left].next == kEnd)
            return;
        const auto right = nodes[left].next;
        const auto found = merges_.find(pair_key(nodes[left].id, nodes[right].id));
        if (found != merges_.end())
            queue.emplace(found->second.rank, left, right);
    };
    for (std::size_t i = 0; i < nodes.size(); ++i)
        schedule(i);
    while (!queue.empty()) {
        const auto [rank, left, right] = queue.top();
        queue.pop();
        if (nodes[left].next != right)
            continue;
        const auto match = merges_.find(pair_key(nodes[left].id, nodes[right].id));
        if (match == merges_.end() || match->second.rank != rank)
            continue;
        const auto next = nodes[right].next;
        nodes[left].id = match->second.result;
        nodes[left].next = next;
        nodes[right].next = kEnd;
        if (next != kEnd)
            nodes[next].previous = left;
        schedule(nodes[left].previous);
        schedule(left);
    }
    for (std::size_t i = 0; i != kEnd && ids.size() < limit; i = nodes[i].next)
        ids.push_back(nodes[i].id);
}

TokenizedPrompt Tokenizer::encode(std::string_view prompt, std::size_t length) const {
    if (length < 1 || length > 256 || prompt.size() > 65536)
        throw std::invalid_argument("Lumina 2 prompt or token limit is out of range");
    TokenizedPrompt result{{2}, 0};
    result.ids.reserve(length);
    std::size_t start = 0;
    std::size_t i = 0;
    while (i < prompt.size() && result.ids.size() < length) {
        const auto& bucket = added_[static_cast<unsigned char>(prompt[i])];
        const auto rest = prompt.substr(i);
        const auto match = std::find_if(bucket.begin(), bucket.end(), [&](const auto& x) {
            return rest.compare(0, x.first.size(), x.first) == 0;
        });
        if (match == bucket.end()) {
            i += utf8_width(prompt, i);
            continue;
        }
        append_segment(prompt.substr(start, i - start), result.ids, length);
        if (result.ids.size() < length)
            result.ids.push_back(match->second);
        i += match->first.size();
        start = i;
    }
    if (result.ids.size() < length)
        append_segment(prompt.substr(start), result.ids, length);
    result.length = static_cast<std::int32_t>(result.ids.size());
    result.ids.resize(length, 0);
    return result;
}

} // namespace trtmc::lumina2
