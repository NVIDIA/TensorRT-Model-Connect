/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/luke/runtime/relation_input.h"

#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <stdexcept>
namespace trtmc::luke {
EncodedRelation encode_relation(const ITokenizer& tokenizer,
                                const internal::TextEntityPairToRelationScoresRequest& input,
                                const nlohmann::json& cfg) {
    const std::string text(input.text);
    const std::array<internal::EntityByteSpan, 2> entities{input.subject, input.object};
    std::set<size_t> boundaries;
    for (const auto span : entities) {
        if (span.begin >= span.end || span.end > text.size())
            throw std::invalid_argument("Invalid LUKE entity byte span");
        boundaries.insert(span.begin);
        boundaries.insert(span.end);
    }
    if (!(input.subject.end <= input.object.begin || input.object.end <= input.subject.begin))
        throw std::invalid_argument("LUKE entity pair spans must be disjoint");
    std::vector<int32_t> body;
    std::map<size_t, size_t> mapping;
    size_t current = 0;
    for (const auto original : boundaries) {
        auto boundary = original;
        // The published tokenizer leaves a preceding ASCII space with the next
        // segment, then independently runs ByteLevel BPE on each segment.
        if (boundary && text[boundary - 1] == ' ')
            --boundary;
        if (current != boundary) {
            const auto chunk = tokenizer.encode(text.substr(current, boundary - current));
            body.insert(body.end(), chunk.begin(), chunk.end());
            current = boundary;
        }
        mapping[original] = body.size();
    }
    const auto tail = tokenizer.encode(text.substr(current));
    body.insert(body.end(), tail.begin(), tail.end());
    std::array<std::pair<size_t, size_t>, 2> spans;
    for (size_t i = 0; i < 2; ++i)
        spans[i] = {mapping.at(entities[i].begin), mapping.at(entities[i].end)};
    for (const auto span : spans)
        if (span.first == span.second)
            throw std::invalid_argument("LUKE entity spans must contain at least one token");
    // Emit closing markers before opening markers at a shared token boundary.
    // Compute positions from the final sequence, including its leading BOS.
    const auto original = spans;
    std::vector<int32_t> marked;
    for (size_t position = 0; position <= body.size(); ++position) {
        for (size_t i = 0; i < 2; ++i)
            if (original[i].second == position) {
                marked.push_back(cfg.at("entity_markers").at(i));
                spans[i].second = marked.size() + 1;
            }
        for (size_t i = 0; i < 2; ++i)
            if (original[i].first == position) {
                spans[i].first = marked.size() + 1;
                marked.push_back(cfg.at("entity_markers").at(i));
            }
        if (position < body.size())
            marked.push_back(body[position]);
    }
    body = std::move(marked);
    EncodedRelation result;
    result.ids.push_back(cfg.at("bos_token_id"));
    result.ids.insert(result.ids.end(), body.begin(), body.end());
    result.ids.push_back(cfg.at("eos_token_id"));
    const size_t length = cfg.at("sequence_length"), mention = cfg.at("max_mention_length");
    if (result.ids.size() > length)
        throw std::invalid_argument("LUKE text exceeds its built word profile");
    const int32_t vocab = cfg.at("vocab_size"), pad = cfg.at("pad_token_id");
    for (const auto id : result.ids)
        if (id < 0 || id >= vocab)
            throw std::runtime_error("Invalid LUKE tokenizer ID");
    result.valid.assign(length, 0);
    std::fill(result.valid.begin(), result.valid.begin() + result.ids.size(), 1);
    result.ids.resize(length, pad);
    result.positions.assign(length, pad);
    int32_t position = pad;
    for (size_t i = 0; i < length; ++i)
        if (result.ids[i] != pad)
            result.positions[i] = ++position;
    result.entity_positions.assign(2 * mention, -1);
    for (size_t i = 0; i < 2; ++i)
        for (size_t j = 0; j < std::min(mention, spans[i].second - spans[i].first); ++j)
            result.entity_positions[i * mention + j] = spans[i].first + j;
    return result;
}
} // namespace trtmc::luke
