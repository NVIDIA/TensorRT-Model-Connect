/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/anima/runtime/t5.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace trtmc::anima {
namespace {
constexpr std::int32_t kUnknownId = 2;
constexpr std::int32_t kEndId = 1;
constexpr std::size_t kVocabularySize = 32100;
constexpr std::string_view kWhitespace = " \t\n\r\f\v";
} // namespace

T5Tokenizer::T5Tokenizer(const nlohmann::json& description) {
    const auto& model = description.at("model");
    const auto& normalizer = description.at("normalizer");
    const auto& vocabulary = model.at("vocab");
    if (model.at("type") != "Unigram" || model.at("unk_id") != kUnknownId ||
        model.at("byte_fallback") != false || vocabulary.size() != kVocabularySize ||
        vocabulary.at(0).at(0) != "<pad>" || vocabulary.at(kEndId).at(0) != "</s>" ||
        vocabulary.at(kUnknownId).at(0) != "<unk>" || normalizer.at("type") != "Precompiled")
        throw std::invalid_argument("anima requires the published T5 Unigram model");
    chars_map_.load(normalizer.at("precompiled_charsmap").get<std::string>());

    float minimum_score = 0.0F;
    for (std::size_t id = 3; id < vocabulary.size(); ++id) {
        const auto token = vocabulary[id].at(0).get<std::string>();
        const auto score = vocabulary[id].at(1).get<float>();
        if (token.empty() || !std::isfinite(score))
            throw std::invalid_argument("anima invalid T5 vocabulary entry");
        minimum_score = std::min(minimum_score, score);
        std::size_t node = 0;
        for (const char byte : token) {
            const auto [next, inserted] =
                vocabulary_[node].children.try_emplace(byte, vocabulary_.size());
            node = next->second;
            if (inserted)
                vocabulary_.emplace_back();
        }
        vocabulary_[node].id = static_cast<std::int32_t>(id);
        vocabulary_[node].score = score;
    }
    unknown_score_ = minimum_score - 10.0F;
    for (const auto& token : description.at("added_tokens")) {
        if (token.at("single_word").get<bool>() || token.at("lstrip").get<bool>() ||
            token.at("rstrip").get<bool>())
            throw std::invalid_argument("anima unsupported T5 added-token policy");
        const int id = token.at("id");
        if (id < 0 || id >= 32128)
            throw std::invalid_argument("anima T5 added token outside vocabulary");
        const auto content = token.at("content").get<std::string>();
        if (content.empty() || !added_.emplace(content, id).second)
            throw std::invalid_argument("anima invalid T5 added token");
    }
}
std::vector<std::int32_t> T5Tokenizer::encode_piece(const std::string& piece) const {
    struct Path {
        float score{-std::numeric_limits<float>::infinity()};
        std::size_t previous{0};
        std::int32_t id{-1};
    };

    std::vector<Path> best(piece.size() + 1);
    best.front().score = 0.0F;
    for (std::size_t start = 0; start < piece.size(); ++start) {
        if (best[start].id < 0 && start != 0)
            continue;
        std::size_t node = 0;
        for (std::size_t position = start; position < piece.size(); ++position) {
            const auto edge = vocabulary_[node].children.find(piece[position]);
            if (edge == vocabulary_[node].children.end())
                break;
            node = edge->second;
            const auto& candidate = vocabulary_[node];
            const auto score = best[start].score + candidate.score;
            if (candidate.id >= 0 && score > best[position + 1].score)
                best[position + 1] = {score, start, candidate.id};
        }

        const auto first = static_cast<unsigned char>(piece[start]);
        const std::size_t length = first < 0x80 ? 1 : first < 0xE0 ? 2 : first < 0xF0 ? 3 : 4;
        if (length > piece.size() - start)
            throw std::invalid_argument("anima truncated T5 input");
        const auto score = best[start].score + unknown_score_;
        if (score > best[start + length].score)
            best[start + length] = {score, start, kUnknownId};
    }

    std::vector<std::int32_t> ids;
    for (std::size_t at = piece.size(); at != 0; at = best[at].previous) {
        const auto id = best[at].id;
        if (id != kUnknownId || ids.empty() || ids.back() != kUnknownId)
            ids.push_back(id);
    }
    std::reverse(ids.begin(), ids.end());
    return ids;
}

std::vector<std::int32_t> T5Tokenizer::encode(const std::string& text) const {
    std::vector<std::int32_t> result;
    auto ordinary = [&](const std::string& chunk) {
        const auto normalized = chars_map_.normalize(chunk);
        std::size_t start = normalized.find_first_not_of(kWhitespace);
        while (start != std::string::npos) {
            const auto end = normalized.find_first_of(kWhitespace, start);
            const auto ids = encode_piece("▁" + normalized.substr(start, end - start));
            result.insert(result.end(), ids.begin(), ids.end());
            if (end == std::string::npos)
                break;
            start = normalized.find_first_not_of(kWhitespace, end);
        }
    };
    std::size_t offset = 0;
    while (offset < text.size()) {
        std::size_t first = std::string::npos;
        const std::pair<const std::string, std::int32_t>* selected = nullptr;
        for (const auto& token : added_) {
            const auto found = text.find(token.first, offset);
            if (found < first ||
                (found == first && selected && token.first.size() > selected->first.size())) {
                first = found;
                selected = &token;
            }
        }
        if (!selected) {
            ordinary(text.substr(offset));
            break;
        }
        ordinary(text.substr(offset, first - offset));
        result.push_back(selected->second);
        offset = first + selected->first.size();
    }
    result.push_back(kEndId);
    return result;
}
} // namespace trtmc::anima
