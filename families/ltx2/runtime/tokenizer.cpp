/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ltx2/runtime/tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::ltx2 {
namespace {
std::uint64_t pair_key(std::int32_t first, std::int32_t second) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(first)) << 32) |
           static_cast<std::uint32_t>(second);
}
} // namespace

Tokenizer::Tokenizer(const std::string& json) {
    const auto doc = nlohmann::json::parse(json);
    const auto& model = doc.at("model");
    if (model.at("type") != "BPE" || !model.at("byte_fallback").get<bool>() ||
        model.value("ignore_merges", false))
        throw std::invalid_argument("LTX-2 requires its original Gemma byte-fallback BPE");
    const auto& normalizer = doc.at("normalizer");
    if (normalizer.at("type") != "Replace" || normalizer.at("pattern").at("String") != " " ||
        normalizer.at("content") != "\xe2\x96\x81")
        throw std::invalid_argument("LTX-2 tokenizer space normalization changed");
    for (auto it = model.at("vocab").begin(); it != model.at("vocab").end(); ++it)
        vocab_.emplace(it.key(), it.value().get<std::int32_t>());
    if (vocab_.at("<pad>") != 0 || vocab_.at("<bos>") != 2)
        throw std::invalid_argument("LTX-2 tokenizer BOS/padding IDs changed");
    std::size_t rank = 0;
    for (const auto& merge : model.at("merges")) {
        if (!merge.is_array() || merge.size() != 2)
            throw std::invalid_argument("LTX-2 requires pair-array tokenizer merges");
        const auto first = merge.at(0).get<std::string>();
        const auto second = merge.at(1).get<std::string>();
        merges_.emplace(pair_key(vocab_.at(first), vocab_.at(second)),
                        std::pair{rank++, vocab_.at(first + second)});
    }
}

TextInput Tokenizer::encode(std::string_view text, std::size_t length) const {
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front())))
        text.remove_prefix(1);
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back())))
        text.remove_suffix(1);
    std::vector<std::int32_t> pieces;
    for (const unsigned char c : text) {
        if (c >= 128 || c == 127 || (c < 32 && c != '\n' && c != '\r' && c != '\t') || c == '<' ||
            c == '>')
            throw std::invalid_argument(
                "LTX-2 initial text path accepts ASCII text without control/special-token markup");
        const auto piece = c == ' ' ? std::string("\xe2\x96\x81") : std::string(1, c);
        const auto found = vocab_.find(piece);
        if (found != vocab_.end()) {
            pieces.push_back(found->second);
        } else {
            char fallback[7];
            std::snprintf(fallback, sizeof(fallback), "<0x%02X>", static_cast<unsigned>(c));
            pieces.push_back(vocab_.at(fallback));
        }
    }
    while (pieces.size() > 1) {
        std::size_t best_rank = std::numeric_limits<std::size_t>::max(), best_position = 0;
        std::int32_t best_token = -1;
        for (std::size_t i = 0; i + 1 < pieces.size(); ++i) {
            const auto found = merges_.find(pair_key(pieces[i], pieces[i + 1]));
            if (found != merges_.end() && found->second.first < best_rank) {
                best_rank = found->second.first;
                best_position = i;
                best_token = found->second.second;
            }
        }
        if (best_token < 0)
            break;
        pieces[best_position] = best_token;
        pieces.erase(pieces.begin() + static_cast<std::ptrdiff_t>(best_position + 1));
    }
    pieces.insert(pieces.begin(), 2);
    if (pieces.size() > length)
        throw std::invalid_argument("LTX-2 prompt exceeds this bundle's text token budget");
    TextInput result;
    result.ids.assign(length, 0);
    result.mask.assign(length, 0);
    const auto first = length - pieces.size();
    std::copy(pieces.begin(), pieces.end(),
              result.ids.begin() + static_cast<std::ptrdiff_t>(first));
    std::fill(result.mask.begin() + static_cast<std::ptrdiff_t>(first), result.mask.end(), 1);
    return result;
}

} // namespace trtmc::ltx2
