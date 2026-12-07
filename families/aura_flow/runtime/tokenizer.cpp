/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/aura_flow/runtime/tokenizer.h"

#include <algorithm>
#include <limits>
#include <nlohmann/json.hpp>
#include <queue>
#include <set>
#include <stdexcept>
#include <tuple>

namespace trtmc::aura_flow {
namespace {

constexpr std::string_view kMarker = "\xe2\x96\x81";
constexpr std::int32_t kEos = 2;
constexpr std::int32_t kPad = 1;
constexpr auto kEnd = std::numeric_limits<std::size_t>::max();

std::size_t utf8_width(std::string_view text) {
    const auto first = static_cast<unsigned char>(text.front());
    const std::size_t width = first < 0x80   ? 1
                              : first < 0xc2 ? 0
                              : first < 0xe0 ? 2
                              : first < 0xf0 ? 3
                              : first < 0xf5 ? 4
                                             : 0;
    if (width == 0 || text.size() < width)
        throw std::invalid_argument("AuraFlow prompt must be valid UTF-8");
    for (std::size_t i = 1; i < width; ++i) {
        if ((static_cast<unsigned char>(text[i]) & 0xc0) != 0x80)
            throw std::invalid_argument("AuraFlow prompt must be valid UTF-8");
    }
    if (width >= 3) {
        const auto second = static_cast<unsigned char>(text[1]);
        if ((first == 0xe0 && second < 0xa0) || (first == 0xed && second >= 0xa0) ||
            (first == 0xf0 && second < 0x90) || (first == 0xf4 && second >= 0x90))
            throw std::invalid_argument("AuraFlow prompt must be valid UTF-8");
    }
    return width;
}

std::int32_t checked_id(const nlohmann::json& value, std::int32_t rows) {
    if (!value.is_number_integer())
        throw std::invalid_argument("AuraFlow tokenizer ID must be an integer");
    const auto id = value.get<std::int64_t>();
    if (id < 0 || id >= rows)
        throw std::invalid_argument("AuraFlow tokenizer ID is outside the embedding table");
    return static_cast<std::int32_t>(id);
}

} // namespace

Tokenizer::Tokenizer(std::string_view json, std::int32_t embedding_rows) {
    using Json = nlohmann::json;
    std::vector<std::set<std::string>> object_keys;
    const auto reject_duplicate_keys = [&](int, Json::parse_event_t event, Json& value) {
        if (event == Json::parse_event_t::object_start)
            object_keys.emplace_back();
        else if (event == Json::parse_event_t::object_end)
            object_keys.pop_back();
        else if (event == Json::parse_event_t::key &&
                 !object_keys.back().insert(value.get<std::string>()).second)
            throw std::invalid_argument("duplicate AuraFlow tokenizer object key");
        return true;
    };
    const auto document = Json::parse(json, reject_duplicate_keys);
    const Json metaspace = {{"type", "Metaspace"},
                            {"replacement", kMarker},
                            {"prepend_scheme", "first"},
                            {"split", false}};
    const Json sequence = Json::parse(R"([{"Sequence":{"id":"A","type_id":0}},
        {"SpecialToken":{"id":"</s>","type_id":0}}])");
    const auto& post = document.at("post_processor");
    const auto& model = document.at("model");
    if (!document.at("normalizer").is_null() || document.at("pre_tokenizer") != metaspace ||
        post.at("type") != "TemplateProcessing" || post.at("single") != sequence ||
        post.at("special_tokens").at("</s>").at("ids") != Json::array({kEos}) ||
        model.at("type") != "BPE" || !model.at("byte_fallback").get<bool>() ||
        !model.at("dropout").is_null() || !model.at("continuing_subword_prefix").is_null() ||
        !model.at("end_of_word_suffix").is_null() || model.value("ignore_merges", false))
        throw std::invalid_argument("unsupported AuraFlow tokenizer layout");

    if (!model.at("vocab").is_object())
        throw std::invalid_argument("AuraFlow vocabulary must be a JSON object");
    std::set<std::int32_t> occupied;
    for (const auto& [token, value] : model.at("vocab").items()) {
        const auto id = checked_id(value, embedding_rows);
        if (token.empty() || !occupied.insert(id).second)
            throw std::invalid_argument("invalid AuraFlow vocabulary entry");
        vocabulary_.emplace(token, id);
    }
    if (vocabulary_.at("<s>") != kPad || vocabulary_.at("</s>") != kEos)
        throw std::invalid_argument(
            "AuraFlow tokenizer must use the checkpoint's padding and EOS IDs");
    const auto& added_tokens = document.at("added_tokens");
    if (!added_tokens.is_array())
        throw std::invalid_argument("AuraFlow added_tokens must be a JSON array");
    for (const auto& added : added_tokens) {
        const auto content = added.at("content").get<std::string>();
        const auto id = checked_id(added.at("id"), embedding_rows);
        const auto known = vocabulary_.find(content);
        const bool correct_id =
            known != vocabulary_.end() ? known->second == id : occupied.insert(id).second;
        if (!correct_id || content.empty() || added.at("lstrip").get<bool>() ||
            added.at("rstrip").get<bool>() || added.at("single_word").get<bool>() ||
            added.at("normalized").get<bool>() || !added.at("special").get<bool>() ||
            !special_.emplace(content, id).second)
            throw std::invalid_argument("unsupported AuraFlow added token");
    }

    constexpr char hex[] = "0123456789ABCDEF";
    for (std::size_t i = 0; i < bytes_.size(); ++i) {
        const char symbol[] = {'<', '0', 'x', hex[i >> 4], hex[i & 15], '>'};
        bytes_[i] = vocabulary_.at(std::string(symbol, sizeof(symbol)));
    }
    std::size_t rank = 0;
    const auto& merges = model.at("merges");
    if (!merges.is_array())
        throw std::invalid_argument("AuraFlow merges must be a JSON array");
    const bool string_form = merges.empty() || merges.front().is_string();
    for (const auto& merge : merges) {
        if (merge.is_string() != string_form)
            throw std::invalid_argument("mixed AuraFlow tokenizer merge formats");
        std::string left;
        std::string right;
        if (merge.is_array() && merge.size() == 2) {
            left = merge[0].get<std::string>();
            right = merge[1].get<std::string>();
        } else {
            const auto pair = merge.get<std::string>();
            const auto space = pair.find(' ');
            if (space == std::string::npos)
                throw std::invalid_argument("invalid AuraFlow BPE merge");
            left = pair.substr(0, space);
            right = pair.substr(space + 1);
        }
        const auto key = std::pair{vocabulary_.at(left), vocabulary_.at(right)};
        if (!merges_.emplace(key, Merge{rank++, vocabulary_.at(left + right)}).second)
            throw std::invalid_argument("duplicate AuraFlow BPE merge");
    }
}

void Tokenizer::encode_segment(std::string_view text, bool at_start,
                               std::vector<std::int32_t>& ids) const {
    if (text.empty())
        return;
    std::string marked;
    if (at_start && text.front() != ' ' && text.substr(0, kMarker.size()) != kMarker)
        marked.append(kMarker);
    for (const char byte : text) {
        if (byte == ' ')
            marked.append(kMarker);
        else
            marked.push_back(byte);
    }

    struct Symbol {
        std::int32_t id;
        std::size_t previous;
        std::size_t next;
        bool active{true};
    };
    std::vector<Symbol> symbols;
    auto append = [&](std::int32_t id) {
        const auto index = symbols.size();
        if (index != 0)
            symbols.back().next = index;
        symbols.push_back({id, index == 0 ? kEnd : index - 1, kEnd});
    };
    std::string_view rest(marked);
    while (!rest.empty()) {
        const auto symbol = rest.substr(0, utf8_width(rest));
        const auto found = vocabulary_.find(symbol);
        if (found != vocabulary_.end())
            append(found->second);
        else
            for (const char byte : symbol)
                append(bytes_[static_cast<unsigned char>(byte)]);
        rest.remove_prefix(symbol.size());
    }

    using Candidate = std::tuple<std::size_t, std::size_t, std::size_t, std::int32_t>;
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
    auto enqueue = [&](std::size_t left) {
        if (left == kEnd || symbols[left].next == kEnd)
            return;
        const auto right = symbols[left].next;
        const auto match = merges_.find({symbols[left].id, symbols[right].id});
        if (match != merges_.end())
            queue.emplace(match->second.rank, left, right, match->second.id);
    };
    for (std::size_t i = 0; i < symbols.size(); ++i)
        enqueue(i);

    while (!queue.empty()) {
        const auto [rank, left, right, id] = queue.top();
        queue.pop();
        auto& a = symbols[left];
        auto& b = symbols[right];
        if (!a.active || a.next != right)
            continue;
        const auto match = merges_.find({a.id, b.id});
        if (match == merges_.end() || match->second.rank != rank)
            continue;
        a.id = id;
        b.active = false;
        a.next = b.next;
        if (a.next != kEnd)
            symbols[a.next].previous = left;
        enqueue(a.previous);
        enqueue(left);
    }
    for (auto i = std::size_t{0}; i != kEnd; i = symbols[i].next)
        ids.push_back(symbols[i].id);
}

TokenizedPrompt Tokenizer::encode(std::string_view text, std::size_t length) const {
    if (text.size() > 65536)
        throw std::invalid_argument("AuraFlow prompt exceeds 65536 UTF-8 bytes");
    if (length == 0)
        throw std::invalid_argument("AuraFlow text length must be positive");
    TokenizedPrompt prompt;
    std::size_t start = 0;
    while (start < text.size() && prompt.ids.size() < length - 1) {
        auto position = std::string_view::npos;
        std::string_view selected;
        std::int32_t id = 0;
        for (const auto& [token, token_id] : special_) {
            const auto candidate = text.find(token, start);
            if (candidate != std::string_view::npos &&
                (candidate < position ||
                 (candidate == position && token.size() > selected.size()))) {
                position = candidate;
                selected = token;
                id = token_id;
            }
        }
        encode_segment(
            text.substr(start, position == std::string_view::npos ? position : position - start),
            start == 0, prompt.ids);
        if (selected.empty())
            break;
        prompt.ids.push_back(id);
        start = position + selected.size();
    }
    prompt.ids.resize(std::min(length - 1, prompt.ids.size()));
    prompt.ids.push_back(kEos);
    prompt.mask.assign(prompt.ids.size(), 1);
    prompt.ids.resize(length, kPad);
    prompt.mask.resize(length, 0);
    return prompt;
}

} // namespace trtmc::aura_flow
