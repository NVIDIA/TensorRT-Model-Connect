/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/udop/runtime/tokenizer.h"

#include "families/udop/runtime/layout.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unordered_map>

namespace trtmc::udop {
namespace {

using nlohmann::json;
constexpr std::string_view kSpace = "\xe2\x96\x81";

std::uint32_t next_utf8(std::string_view text, std::size_t& position) {
    const auto first = static_cast<unsigned char>(text[position++]);
    if (first < 0x80)
        return first;
    std::uint32_t codepoint = 0, minimum = 0;
    std::size_t continuation = 0;
    if (first >= 0xc2 && first <= 0xdf) {
        codepoint = first & 0x1f;
        minimum = 0x80;
        continuation = 1;
    } else if (first >= 0xe0 && first <= 0xef) {
        codepoint = first & 0x0f;
        minimum = 0x800;
        continuation = 2;
    } else if (first >= 0xf0 && first <= 0xf4) {
        codepoint = first & 0x07;
        minimum = 0x10000;
        continuation = 3;
    }
    if (continuation == 0 || continuation > text.size() - position)
        throw std::invalid_argument("UDOP text contains invalid UTF-8");
    for (std::size_t index = 0; index < continuation; ++index) {
        const auto byte = static_cast<unsigned char>(text[position++]);
        if ((byte & 0xc0) != 0x80)
            throw std::invalid_argument("UDOP text contains invalid UTF-8");
        codepoint = (codepoint << 6) | (byte & 0x3f);
    }
    if (codepoint < minimum || codepoint > 0x10ffff || (codepoint >= 0xd800 && codepoint <= 0xdfff))
        throw std::invalid_argument("UDOP text contains invalid UTF-8");
    return codepoint;
}

bool is_space(std::uint32_t point) {
    return (point >= 0x09 && point <= 0x0d) || point == 0x20 || point == 0x85 || point == 0xa0 ||
           point == 0x1680 || (point >= 0x2000 && point <= 0x200a) || point == 0x2028 ||
           point == 0x2029 || point == 0x202f || point == 0x205f || point == 0x3000;
}

std::size_t token_id(const json& value) {
    if (!value.is_number_unsigned() || value.get<std::uint64_t>() >= kVocabulary)
        throw std::invalid_argument("UDOP tokenizer id is outside the model's vocabulary");
    return value.get<std::size_t>();
}

void validate_pipeline(const json& data) {
    const json metaspace = {{"type", "Metaspace"},
                            {"replacement", kSpace},
                            {"prepend_scheme", "always"},
                            {"split", true}};
    const json expected_pre = {
        {"type", "Sequence"},
        {"pretokenizers", json::array({json{{"type", "WhitespaceSplit"}}, metaspace})}};
    const auto expected_post = json::parse(R"({
        "type":"TemplateProcessing",
        "single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"</s>","type_id":0}}],
        "pair":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"</s>","type_id":0}},
                {"Sequence":{"id":"B","type_id":0}},{"SpecialToken":{"id":"</s>","type_id":0}}],
        "special_tokens":{"</s>":{"id":"</s>","ids":[1],"tokens":["</s>"]}}
    })");
    if (data.value("version", "") != "1.0" || !data.at("truncation").is_null() ||
        !data.at("padding").is_null() || !data.at("normalizer").is_null() ||
        data.at("pre_tokenizer") != expected_pre || data.at("decoder") != metaspace ||
        data.at("post_processor") != expected_post)
        throw std::invalid_argument("unsupported UDOP tokenizer pipeline");
}

} // namespace

Tokenizer::Tokenizer(std::string_view serialized) {
    if (serialized.empty() || serialized.size() > (8U << 20) ||
        serialized.find('\0') != std::string_view::npos)
        throw std::invalid_argument("invalid UDOP tokenizer section");
    const auto data = json::parse(serialized);
    validate_pipeline(data);
    const auto& model = data.at("model");
    const auto& vocab = model.at("vocab");
    if (!vocab.is_array() || vocab.empty() || vocab.size() > kVocabulary ||
        model.at("type") != "Unigram" || model.value("byte_fallback", false))
        throw std::invalid_argument("unsupported UDOP tokenizer");
    vocabulary_.resize(kVocabulary);
    scores_.reserve(vocab.size());
    special_.resize(kVocabulary);
    unknown_id_ = static_cast<std::int32_t>(token_id(model.at("unk_id")));
    if (static_cast<std::size_t>(unknown_id_) >= vocab.size())
        throw std::invalid_argument("invalid UDOP unknown token");
    std::unordered_map<std::string, std::size_t> unique;
    for (std::size_t id = 0; id < vocab.size(); ++id) {
        const auto& row = vocab[id];
        if (!row.is_array() || row.size() != 2 || !row[0].is_string() || !row[1].is_number())
            throw std::invalid_argument("invalid UDOP Unigram vocabulary row");
        auto piece = row[0].get<std::string>();
        const double score = row[1].get<double>();
        if (piece.empty() || !std::isfinite(score) || !unique.emplace(piece, id).second)
            throw std::invalid_argument("invalid or duplicate UDOP Unigram vocabulary token");
        vocabulary_[id] = std::move(piece);
        scores_.push_back(score);
    }
    unknown_score_ = *std::min_element(scores_.begin(), scores_.end()) - 10.0;
    std::vector<bool> seen_added(kVocabulary);
    for (const auto& entry : data.at("added_tokens")) {
        const auto id = token_id(entry.at("id"));
        auto piece = entry.at("content").get<std::string>();
        if (piece.empty() || seen_added[id] ||
            (!vocabulary_[id].empty() && vocabulary_[id] != piece))
            throw std::invalid_argument("invalid or duplicate UDOP added token");
        const auto [existing, inserted] = unique.emplace(piece, id);
        if (!inserted && existing->second != id)
            throw std::invalid_argument("duplicate UDOP token content");
        if (!entry.at("special").is_boolean() || !entry.at("special").get<bool>())
            throw std::invalid_argument("unsupported nonspecial UDOP added token");
        seen_added[id] = true;
        vocabulary_[id] = std::move(piece);
        special_[id] = true;
    }
    if (std::any_of(vocabulary_.begin(), vocabulary_.end(),
                    [](const std::string& piece) { return piece.empty(); }))
        throw std::invalid_argument("UDOP tokenizer does not cover the decoder vocabulary");
    if (vocabulary_[0] != "<pad>" || vocabulary_[1] != "</s>" ||
        vocabulary_[unknown_id_] != "<unk>" || !special_[0] || !special_[1])
        throw std::invalid_argument("UDOP tokenizer has unexpected checkpoint control tokens");
    for (std::size_t id = 0; id < scores_.size(); ++id) {
        if (!special_[id] && id != static_cast<std::size_t>(unknown_id_))
            add_piece(vocabulary_[id], static_cast<std::int32_t>(id));
    }
}

void Tokenizer::add_piece(std::string_view token, std::int32_t id) {
    std::size_t node = 0;
    for (unsigned char character : token) {
        const auto [entry, created] = trie_[node].children.emplace(character, trie_.size());
        node = entry->second;
        if (created)
            trie_.emplace_back();
    }
    trie_[node].token = id;
}

void Tokenizer::encode_piece(std::string_view piece, std::vector<std::int32_t>& ids) const {
    struct Path {
        double score{-std::numeric_limits<double>::infinity()};
        std::size_t previous{0};
        std::int32_t token{-1};
    };
    std::vector<Path> best(piece.size() + 1);
    best[0].score = 0.0;
    for (std::size_t start = 0; start < piece.size();) {
        auto next = start;
        next_utf8(piece, next);
        std::size_t node = 0;
        bool single_character = false;
        for (std::size_t end = start; end < piece.size(); ++end) {
            const auto child = trie_[node].children.find(static_cast<unsigned char>(piece[end]));
            if (child == trie_[node].children.end())
                break;
            node = child->second;
            const auto token = trie_[node].token;
            if (token < 0)
                continue;
            if (end + 1 == next)
                single_character = true;
            const auto score = best[start].score + scores_[token];
            if (score > best[end + 1].score)
                best[end + 1] = {score, start, token};
        }
        const auto score = best[start].score + unknown_score_;
        if (!single_character && score > best[next].score)
            best[next] = {score, start, unknown_id_};
        start = next;
    }
    std::vector<std::int32_t> reverse;
    for (std::size_t end = piece.size(); end != 0;) {
        const auto& path = best[end];
        if (path.token < 0 || path.previous >= end)
            throw std::runtime_error("UDOP tokenizer could not find a valid path");
        if (path.token != unknown_id_ || reverse.empty() || reverse.back() != unknown_id_)
            reverse.push_back(path.token);
        end = path.previous;
    }
    if (reverse.size() > kTextCapacity - ids.size())
        throw std::invalid_argument("UDOP token input exceeds the 512-token encoder capacity");
    ids.insert(ids.end(), reverse.rbegin(), reverse.rend());
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text) const {
    constexpr std::size_t kTextBytes = 16 * 1024;
    if (text.size() > kTextBytes || text.find('\0') != std::string_view::npos)
        throw std::invalid_argument("UDOP text must fit in 16 KiB and contain no NUL");
    // The supported document path accepts ordinary prompt/word text.
    // UDOP task-control and box tokens are owned by preprocessing.
    for (std::size_t id = 0; id < vocabulary_.size(); ++id) {
        if (special_[id] && !vocabulary_[id].empty() &&
            text.find(vocabulary_[id]) != std::string_view::npos)
            throw std::invalid_argument("UDOP prompt or OCR word contains a reserved token");
    }
    std::vector<std::int32_t> ids;
    std::string piece;
    auto flush = [&]() {
        if (!piece.empty()) {
            encode_piece(piece, ids);
            piece.clear();
        }
    };
    for (std::size_t position = 0; position < text.size();) {
        const auto start = position;
        const auto point = next_utf8(text, position);
        if (is_space(point)) {
            flush();
        } else if (point == 0x2581) {
            flush();
            piece = kSpace;
        } else {
            if (piece.empty())
                piece = kSpace;
            piece += text.substr(start, position - start);
        }
    }
    flush();
    return ids;
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::string text;
    bool first = true;
    for (const auto id : ids) {
        if (id < 0 || id >= kVocabulary || vocabulary_[id].empty())
            throw std::runtime_error("UDOP decoder generated an invalid token id");
        if (special_[id])
            continue;
        std::string_view piece = vocabulary_[id];
        if (first && piece.substr(0, kSpace.size()) == kSpace)
            piece.remove_prefix(kSpace.size());
        first = false;
        for (;;) {
            const auto space = piece.find(kSpace);
            text += piece.substr(0, space);
            if (space == std::string_view::npos)
                break;
            text += ' ';
            piece.remove_prefix(space + kSpace.size());
        }
    }
    return text;
}

} // namespace trtmc::udop
