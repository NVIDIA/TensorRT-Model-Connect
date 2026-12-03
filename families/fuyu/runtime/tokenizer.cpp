/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/fuyu/runtime/tokenizer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::fuyu {
namespace {
constexpr std::string_view kSpace = "\xe2\x96\x81";
constexpr std::string_view kUnknown = "<unk>";
constexpr std::string_view kEnd = "|ENDOFTEXT|";
constexpr std::string_view kReplacement = "\xef\xbf\xbd";

size_t utf8_width(std::string_view input) {
    const auto first = static_cast<unsigned char>(input.front());
    if (first < 0x80)
        return 1;
    const size_t width = first < 0xe0 ? 2 : first < 0xf0 ? 3 : 4;
    if (first < 0xc2 || first > 0xf4 || input.size() < width)
        throw std::invalid_argument("Fuyu text must be valid UTF-8");
    unsigned codepoint = first & (0x7fU >> width);
    for (size_t i = 1; i < width; ++i) {
        const auto next = static_cast<unsigned char>(input[i]);
        if ((next & 0xc0U) != 0x80U)
            throw std::invalid_argument("Fuyu text must be valid UTF-8");
        codepoint = (codepoint << 6U) | (next & 0x3fU);
    }
    constexpr std::array<unsigned, 5> minimum{0, 0, 0x80, 0x800, 0x10000};
    if (codepoint < minimum[width] || codepoint > 0x10ffff ||
        (codepoint >= 0xd800 && codepoint <= 0xdfff))
        throw std::invalid_argument("Fuyu text must be valid UTF-8");
    return width;
}

int decode_byte(std::string_view piece) {
    if (piece.size() != 6 || piece.substr(0, 3) != "<0x" || piece.back() != '>')
        return -1;
    constexpr std::string_view hex = "0123456789ABCDEF";
    const auto a = hex.find(piece[3]);
    const auto b = hex.find(piece[4]);
    return a == hex.npos || b == hex.npos ? -1 : int(a * 16 + b);
}
} // namespace

Tokenizer::Tokenizer(std::string_view asset, int vocab_size, int eos) : eos_(eos) {
    if (asset.size() > 64 * 1024 * 1024 || vocab_size < 1 || vocab_size > 262144 || eos <= 0 ||
        eos >= vocab_size)
        throw std::invalid_argument("Invalid Fuyu tokenizer dimensions");
    const auto vocab = nlohmann::json::parse(asset);
    if (!vocab.is_array() || vocab.size() != size_t(vocab_size))
        throw std::invalid_argument("Invalid Fuyu tokenizer vocabulary");
    byte_ids_.fill(-1);
    pieces_.reserve(vocab.size());
    scores_.reserve(vocab.size());
    byte_values_.reserve(vocab.size());
    double minimum = std::numeric_limits<double>::infinity();
    for (const auto& item : vocab) {
        if (!item.is_array() || item.size() != 2 || !item[0].is_string() || !item[1].is_number())
            throw std::invalid_argument("Invalid Fuyu tokenizer piece");
        auto piece = item[0].get<std::string>();
        const double score = item[1].get<double>();
        if (piece.empty() || piece.size() > 256 || !std::isfinite(score) || std::abs(score) > 1e6)
            throw std::invalid_argument("Invalid Fuyu tokenizer piece or score");
        int node = 0;
        for (const unsigned char c : piece) {
            auto& children = trie_[node].children;
            const auto found = std::find_if(children.begin(), children.end(),
                                            [c](const auto& item) { return item.first == c; });
            if (found != children.end()) {
                node = found->second;
            } else {
                node = int(trie_.size());
                children.emplace_back(c, node);
                trie_.emplace_back();
            }
        }
        if (trie_[node].id != -1)
            throw std::invalid_argument("Duplicate Fuyu tokenizer piece");
        const int id = int(pieces_.size());
        trie_[node].id = id;
        const int byte = decode_byte(piece);
        if (byte >= 0)
            byte_ids_[byte] = id;
        longest_piece_ = std::max(longest_piece_, piece.size());
        pieces_.push_back(std::move(piece));
        scores_.push_back(score);
        byte_values_.push_back(byte);
        minimum = std::min(minimum, score);
    }
    if (pieces_[0] != kUnknown || pieces_[eos_] != kEnd ||
        std::find(byte_ids_.begin(), byte_ids_.end(), -1) != byte_ids_.end())
        throw std::invalid_argument("Missing Fuyu tokenizer special or fallback byte pieces");
    unknown_score_ = minimum - 10.0;
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, size_t budget) const {
    if (budget > 16384 || text.size() > budget * longest_piece_)
        throw std::invalid_argument("Fuyu prompt exceeds the token budget");
    std::vector<int32_t> output;
    while (!text.empty()) {
        const auto offset = std::min(text.find(kUnknown), text.find(kEnd));
        encode_normalized(text.substr(0, offset), budget, output);
        if (offset == text.npos)
            break;
        if (output.size() == budget)
            throw std::invalid_argument("Fuyu prompt exceeds the token budget");
        text.remove_prefix(offset);
        const bool unknown = text.substr(0, kUnknown.size()) == kUnknown;
        output.push_back(unknown ? 0 : eos_);
        text.remove_prefix(unknown ? kUnknown.size() : kEnd.size());
    }
    return output;
}

void Tokenizer::encode_normalized(std::string_view text, size_t budget,
                                  std::vector<int32_t>& output) const {
    if (text.empty())
        return;
    std::string normalized(kSpace);
    for (const char c : text) {
        if (c == ' ')
            normalized.append(kSpace);
        else
            normalized.push_back(c);
    }
    struct Best {
        double score{-std::numeric_limits<double>::infinity()};
        size_t start{0};
        int id{-1};
    };
    std::vector<Best> best(normalized.size() + 1);
    best[0].score = 0.0;
    for (size_t start = 0; start < normalized.size();) {
        const size_t width = utf8_width(std::string_view(normalized).substr(start));
        bool single = false;
        int node = 0;
        const auto update = [&](size_t end, int id, double score) {
            score += best[start].score;
            if (score > best[end].score)
                best[end] = {score, start, id};
        };
        for (size_t end = start; end < normalized.size(); ++end) {
            const auto byte = static_cast<unsigned char>(normalized[end]);
            const auto& children = trie_[node].children;
            const auto found =
                std::find_if(children.begin(), children.end(),
                             [byte](const auto& item) { return item.first == byte; });
            if (found == children.end())
                break;
            node = found->second;
            const int id = trie_[node].id;
            if (id >= 0) {
                single |= end + 1 == start + width;
                update(end + 1, id, scores_[id]);
            }
        }
        if (!single)
            update(start + width, -1, unknown_score_);
        start += width;
    }
    std::vector<int32_t> reversed;
    for (size_t end = normalized.size(); end != 0;) {
        const auto& piece = best[end];
        if (piece.id >= 0) {
            reversed.push_back(piece.id);
        } else {
            for (size_t pos = end; pos > piece.start; --pos)
                reversed.push_back(byte_ids_[static_cast<unsigned char>(normalized[pos - 1])]);
        }
        if (reversed.size() > budget - output.size())
            throw std::invalid_argument("Fuyu prompt exceeds the token budget");
        end = piece.start;
    }
    output.insert(output.end(), reversed.rbegin(), reversed.rend());
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string result, bytes;
    const auto flush = [&] {
        try {
            const std::string_view pending(bytes);
            for (size_t i = 0; i < pending.size();)
                i += utf8_width(pending.substr(i));
            result += bytes;
        } catch (const std::invalid_argument&) {
            for (size_t i = 0; i < bytes.size(); ++i)
                result.append(kReplacement);
        }
        bytes.clear();
    };
    for (const int id : ids) {
        if (id < 0 || size_t(id) >= pieces_.size())
            throw std::invalid_argument("Fuyu generated token id is outside the vocabulary");
        if (id == 0 || id == eos_)
            continue;
        if (byte_values_[id] >= 0) {
            bytes.push_back(char(byte_values_[id]));
            continue;
        }
        flush();
        std::string_view piece(pieces_[id]);
        for (size_t offset; (offset = piece.find(kSpace)) != piece.npos;) {
            result.append(piece.substr(0, offset));
            result.push_back(' ');
            piece.remove_prefix(offset + kSpace.size());
        }
        result.append(piece);
    }
    flush();
    if (!result.empty() && result.front() == ' ')
        result.erase(0, 1);
    return result;
}

} // namespace trtmc::fuyu
