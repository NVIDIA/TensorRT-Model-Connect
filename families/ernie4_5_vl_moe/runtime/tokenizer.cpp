/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/ernie4_5_vl_moe/runtime/tokenizer.h"

#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>

namespace trtmc::ernie4_5_vl_moe {
namespace {
constexpr std::string_view kSpace = "\xE2\x96\x81";
constexpr std::size_t kBase = 100295;
constexpr std::size_t kSize = 101310;

struct Utf8Prefix {
    std::size_t length;
    bool valid;
};

Utf8Prefix utf8_prefix(std::string_view bytes) {
    const auto first = static_cast<uint8_t>(bytes.front());
    if (first < 0x80)
        return {1, true};
    if (first < 0xC2 || first > 0xF4)
        return {1, false};
    const std::size_t expected = first < 0xE0 ? 2 : first < 0xF0 ? 3 : 4;
    for (std::size_t i = 1; i < expected; ++i) {
        if (i >= bytes.size())
            return {i, false};
        const auto byte = static_cast<uint8_t>(bytes[i]);
        if (byte < 0x80 || byte > 0xBF)
            return {i, false};
        if (i == 1 && ((first == 0xE0 && byte < 0xA0) || (first == 0xED && byte >= 0xA0) ||
                       (first == 0xF0 && byte < 0x90) || (first == 0xF4 && byte >= 0x90)))
            return {1, false};
    }
    return {expected, true};
}

std::string valid_utf8(std::string_view bytes) {
    std::string result;
    result.reserve(bytes.size());
    while (!bytes.empty()) {
        const auto prefix = utf8_prefix(bytes);
        result += prefix.valid ? bytes.substr(0, prefix.length) : "\xEF\xBF\xBD";
        bytes.remove_prefix(prefix.length);
    }
    return result;
}

int32_t parse_byte(std::string_view piece) {
    constexpr std::string_view hex = "0123456789ABCDEF";
    if (piece.size() != 6 || piece.substr(0, 3) != "<0x" || piece.back() != '>')
        throw std::invalid_argument("Invalid ERNIE VL byte token");
    const auto high = hex.find(piece[3]);
    const auto low = hex.find(piece[4]);
    if (high == hex.npos || low == hex.npos)
        throw std::invalid_argument("Invalid ERNIE VL byte token");
    return static_cast<int32_t>(high * 16 + low);
}
} // namespace

Tokenizer::Tokenizer(std::string_view json) {
    const auto document = nlohmann::json::parse(json);
    const auto& vocabulary = document.at("pieces");
    const auto& added = document.at("added");
    if (!vocabulary.is_array() || vocabulary.size() != kBase || !added.is_object() ||
        added.size() != kSize - kBase)
        throw std::invalid_argument("Invalid ERNIE VL tokenizer size");
    pieces_.resize(kSize);
    byte_ids_.fill(-1);
    const auto insert = [&](int32_t id, std::string symbol, float score, Kind kind) {
        if (symbol.empty() || !std::isfinite(score) || !pieces_[id].bytes.empty() ||
            !ids_.emplace(symbol, id).second)
            throw std::invalid_argument("Invalid ERNIE VL vocabulary symbol");
        if (kind == Kind::UserDefined || kind == Kind::Added)
            specials_[static_cast<uint8_t>(symbol.front())].push_back(id);
        if (kind == Kind::Byte) {
            auto& byte_id = byte_ids_[parse_byte(symbol)];
            if (byte_id != -1)
                throw std::invalid_argument("Duplicate ERNIE VL tokenizer byte");
            byte_id = id;
        }
        pieces_[id] = {std::move(symbol), score, kind};
    };
    for (std::size_t i = 0; i < vocabulary.size(); ++i) {
        const auto& token = vocabulary.at(i);
        if (!token.is_array() || token.size() != 3 || !token.at(2).is_number_integer())
            throw std::invalid_argument("Invalid ERNIE VL tokenizer piece");
        const auto value = token.at(2).get<int64_t>();
        if (value < 1 || value > 6 || value == 5)
            throw std::invalid_argument("Invalid ERNIE VL tokenizer piece kind");
        insert(static_cast<int32_t>(i), token.at(0).get<std::string>(), token.at(1).get<float>(),
               static_cast<Kind>(value));
    }
    for (auto entry = added.begin(); entry != added.end(); ++entry) {
        const auto& id = entry.value();
        if (!id.is_number_unsigned() || id.get<uint64_t>() < kBase || id.get<uint64_t>() >= kSize)
            throw std::invalid_argument("Invalid ERNIE VL added-token ID");
        insert(id.get<int32_t>(), entry.key(), 0, Kind::Added);
    }
    if (std::find(byte_ids_.begin(), byte_ids_.end(), -1) != byte_ids_.end())
        throw std::invalid_argument("Incomplete ERNIE VL byte fallback");
    for (auto& bucket : specials_)
        std::sort(bucket.begin(), bucket.end(), [&](int32_t a, int32_t b) {
            return pieces_[a].bytes.size() > pieces_[b].bytes.size();
        });
}

std::vector<int32_t> Tokenizer::encode(std::string_view text) const {
    struct Node {
        std::string symbol;
        int32_t id;
        int32_t prev;
        int32_t next;
        uint32_t generation{};
        bool fixed{};
    };
    struct Merge {
        int32_t left;
        int32_t right;
        int32_t id;
        uint32_t left_generation;
        uint32_t right_generation;
        float score;
    };
    if (text.size() > (1U << 20))
        throw std::invalid_argument("ERNIE VL prompt exceeds the byte limit");
    const auto valid = valid_utf8(text);
    std::vector<Node> nodes;
    for (std::size_t offset = 0; offset < valid.size();) {
        const auto remaining = std::string_view(valid).substr(offset);
        int32_t special = -1;
        for (const auto id : specials_[static_cast<uint8_t>(remaining.front())]) {
            const auto& special_bytes = pieces_[id].bytes;
            if (remaining.substr(0, special_bytes.size()) == special_bytes) {
                special = id;
                break;
            }
        }
        std::string symbol;
        if (special >= 0) {
            symbol = pieces_[special].bytes;
            offset += symbol.size();
        } else {
            const auto length = utf8_prefix(remaining).length;
            symbol = remaining.front() == ' ' ? std::string(kSpace) : valid.substr(offset, length);
            offset += length;
        }
        const auto at = static_cast<int32_t>(nodes.size());
        nodes.push_back({std::move(symbol), special, at - 1, at + 1, 0, special >= 0});
    }
    if (nodes.empty())
        return {};
    nodes.back().next = -1;

    const auto lower_priority = [](const Merge& a, const Merge& b) {
        return a.score != b.score ? a.score < b.score : a.left > b.left;
    };
    std::priority_queue<Merge, std::vector<Merge>, decltype(lower_priority)> pending(
        lower_priority);
    const auto enqueue = [&](int32_t left) {
        if (left < 0 || nodes[left].fixed || nodes[left].next < 0)
            return;
        const auto right = nodes[left].next;
        if (nodes[right].fixed)
            return;
        const auto match = ids_.find(nodes[left].symbol + nodes[right].symbol);
        if (match != ids_.end() && pieces_[match->second].kind == Kind::Normal)
            pending.push({left, right, match->second, nodes[left].generation,
                          nodes[right].generation, pieces_[match->second].score});
    };
    for (std::size_t i = 0; i < nodes.size(); ++i)
        enqueue(static_cast<int32_t>(i));
    while (!pending.empty()) {
        const auto item = pending.top();
        pending.pop();
        auto& left = nodes[item.left];
        auto& right = nodes[item.right];
        if (left.next != item.right || left.generation != item.left_generation ||
            right.generation != item.right_generation)
            continue;
        ++left.generation;
        ++right.generation;
        left.symbol = pieces_[item.id].bytes;
        left.id = item.id;
        left.next = right.next;
        if (left.next >= 0)
            nodes[left.next].prev = item.left;
        enqueue(left.prev);
        enqueue(item.left);
    }

    std::vector<int32_t> result;
    for (int32_t index = 0; index >= 0; index = nodes[index].next) {
        const auto& node = nodes[index];
        if (node.id >= 0) {
            result.push_back(node.id);
            continue;
        }
        const auto found = ids_.find(node.symbol);
        if (found != ids_.end() && pieces_[found->second].kind == Kind::Normal)
            result.push_back(found->second);
        else
            for (uint8_t byte : node.symbol)
                result.push_back(byte_ids_[byte]);
    }
    return result;
}

std::string Tokenizer::decode(const std::vector<int32_t>& tokens) const {
    std::string result;
    for (const auto id : tokens) {
        if (id < 0 || static_cast<std::size_t>(id) >= pieces_.size())
            throw std::runtime_error("ERNIE VL generated an out-of-vocabulary ID");
        const auto& piece = pieces_[id];
        if (piece.kind == Kind::Control || piece.kind == Kind::Added ||
            piece.kind == Kind::Unknown || id == 100272 || id == 100273)
            continue;
        if (piece.kind == Kind::Byte)
            result.push_back(static_cast<char>(parse_byte(piece.bytes)));
        else
            result += piece.bytes;
    }
    result = valid_utf8(result);
    for (std::size_t at = 0; (at = result.find(kSpace, at)) != std::string::npos; ++at)
        result.replace(at, kSpace.size(), 1, ' ');
    return result;
}

} // namespace trtmc::ernie4_5_vl_moe
