/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "tokenizer.h"

#include "json.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <functional>
#include <limits>
#include <optional>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace trtmc::jetmoe {
namespace {

using Id = std::int32_t;
using Json = nlohmann::json;
constexpr std::string_view kSpace = "▁";
constexpr std::array<std::string_view, 3> kSpecial{"<unk>", "<s>", "</s>"};
constexpr std::string_view kReplacement = "\xEF\xBF\xBD";

std::optional<char> fallback_byte(std::string_view piece) {
    if (piece.size() != 6 || piece.substr(0, 3) != "<0x" || piece.back() != '>')
        return std::nullopt;
    const char* end = piece.data() + 5;
    const char* start = piece.data() + (piece[3] == '+' ? 4 : 3);
    unsigned value = 0;
    const auto parsed = std::from_chars(start, end, value, 16);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        return std::nullopt;
    return static_cast<char>(value);
}

std::uint64_t pair_key(Id left, Id right) {
    return (static_cast<std::uint64_t>(left) << 32) | static_cast<std::uint32_t>(right);
}

std::size_t utf8_width(std::string_view text) {
    const auto first = static_cast<unsigned char>(text.front());
    if (first < 0x80)
        return 1;
    if (first < 0xc2 || first > 0xf4)
        return 0;
    const std::size_t width = first < 0xe0 ? 2 : first < 0xf0 ? 3 : 4;
    if (width > text.size())
        return 0;
    const auto next = static_cast<unsigned char>(text[1]);
    if ((first == 0xe0 && next < 0xa0) || (first == 0xed && next >= 0xa0) ||
        (first == 0xf0 && next < 0x90) || (first == 0xf4 && next >= 0x90))
        return 0;
    for (std::size_t offset = 1; offset < width; ++offset) {
        if ((static_cast<unsigned char>(text[offset]) & 0xc0) != 0x80)
            return 0;
    }
    return width;
}

bool valid_utf8(std::string_view text) {
    while (!text.empty()) {
        const auto width = utf8_width(text);
        if (!width)
            return false;
        text.remove_prefix(width);
    }
    return true;
}

void append(std::vector<Id>& ids, Id token, std::size_t budget) {
    if (ids.size() >= budget)
        throw std::invalid_argument("JetMoE prefix exceeds the token budget");
    ids.push_back(token);
}

} // namespace

struct Tokenizer::State {
    struct Merge {
        std::size_t rank;
        Id result;
    };

    std::vector<std::string> tokens;
    std::unordered_map<std::string, Id> vocab;
    std::unordered_map<std::uint64_t, Merge> merges;
    std::array<Id, 256> byte_encoder{};
    std::unordered_map<Id, char> byte_decoder;
    std::size_t max_piece_bytes = 1;

    std::vector<Id> merge(const std::vector<Id>& initial) const {
        struct Node {
            std::size_t previous, next;
            Id token;
        };
        using Candidate = std::tuple<std::size_t, std::size_t, Id, Id>;
        const auto end = initial.size();
        std::vector<Node> nodes;
        nodes.reserve(end);
        for (std::size_t i = 0; i < end; ++i)
            nodes.push_back({i == 0 ? end : i - 1, i + 1, initial[i]});
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
        const auto enqueue = [&](std::size_t left) {
            if (left == end || nodes[left].next == end)
                return;
            const auto first = nodes[left].token;
            const auto second = nodes[nodes[left].next].token;
            const auto item = merges.find(pair_key(first, second));
            if (item != merges.end())
                queue.emplace(item->second.rank, left, first, second);
        };
        for (std::size_t i = 0; i < end; ++i)
            enqueue(i);
        while (!queue.empty()) {
            const auto [rank, left, first, second] = queue.top();
            queue.pop();
            auto& node = nodes[left];
            const auto right = node.next;
            if (node.token != first || right == end || nodes[right].token != second)
                continue;
            node.token = merges.at(pair_key(first, second)).result;
            node.next = nodes[right].next;
            nodes[right].token = -1;
            if (node.next != end)
                nodes[node.next].previous = left;
            enqueue(node.previous);
            enqueue(left);
        }
        std::vector<Id> result;
        for (std::size_t i = 0; i != end; i = nodes[i].next)
            result.push_back(nodes[i].token);
        return result;
    }

    void encode_span(std::string_view text, std::vector<Id>& ids, std::size_t budget) const {
        if (text.empty())
            return;
        if (ids.size() >= budget || (text.size() - 1) / max_piece_bytes >= budget - ids.size())
            throw std::invalid_argument("JetMoE prefix exceeds the token budget");
        std::vector<Id> initial{vocab.at(std::string(kSpace))};
        while (!text.empty()) {
            const auto width = utf8_width(text);
            if (!width)
                throw std::invalid_argument("JetMoE text must be valid UTF-8");
            const auto piece = text.substr(0, width);
            const auto key = piece == " " ? kSpace : piece;
            const auto found = vocab.find(std::string(key));
            if (found != vocab.end()) {
                initial.push_back(found->second);
            } else {
                for (const unsigned char byte : piece)
                    initial.push_back(byte_encoder[byte]);
            }
            text.remove_prefix(width);
        }
        for (const auto token : merge(initial))
            append(ids, token, budget);
    }
};

Tokenizer::Tokenizer(std::string_view json, std::int32_t vocab_limit)
    : state_(std::make_unique<State>()) {
    const auto value = parse_no_duplicates(json);
    const auto& model = value.at("model");
    const auto& vocab = model.at("vocab");
    const auto& merges = model.at("merges");
    if (!vocab.is_object() || vocab.size() != static_cast<std::size_t>(vocab_limit) ||
        !merges.is_array())
        throw std::invalid_argument("Invalid JetMoE tokenizer inventory");
    state_->tokens.resize(vocab.size());
    for (const auto& [piece, field] : vocab.items()) {
        if (piece.empty() || !field.is_number_unsigned() ||
            field.get<std::uint64_t>() >= vocab.size())
            throw std::invalid_argument("Invalid JetMoE vocabulary entry");
        const auto id = field.get<Id>();
        auto& token = state_->tokens[id];
        if (!token.empty())
            throw std::invalid_argument("Repeated JetMoE vocabulary ID");
        token = piece;
        state_->vocab.emplace(piece, id);
        if (const auto byte = fallback_byte(piece))
            state_->byte_decoder.emplace(id, *byte);
        state_->max_piece_bytes = std::max(state_->max_piece_bytes, piece.size());
    }
    for (std::size_t i = 0; i < kSpecial.size(); ++i) {
        if (state_->tokens.at(i) != kSpecial[i])
            throw std::invalid_argument("JetMoE requires its standard special token IDs");
    }
    if (state_->vocab.find(std::string(kSpace)) == state_->vocab.end())
        throw std::invalid_argument("JetMoE vocabulary has no space character");
    constexpr std::string_view hex = "0123456789ABCDEF";
    for (int i = 0; i < 256; ++i) {
        const std::string key{'<', '0', 'x', hex[i / 16], hex[i % 16], '>'};
        const auto id = state_->vocab.at(key);
        state_->byte_encoder[i] = id;
    }
    const bool string_form = !merges.empty() && merges.front().is_string();
    for (std::size_t rank = 0; rank < merges.size(); ++rank) {
        const auto& pair = merges[rank];
        std::string first, second;
        if (string_form && pair.is_string()) {
            const auto& text = pair.get_ref<const std::string&>();
            const auto space = text.find(' ');
            if (space == 0 || space == std::string::npos || space + 1 == text.size() ||
                text.find(' ', space + 1) != std::string::npos)
                throw std::invalid_argument("Invalid JetMoE BPE merge");
            first = text.substr(0, space);
            second = text.substr(space + 1);
        } else if (!string_form && pair.is_array() && pair.size() == 2) {
            first = pair[0].get<std::string>();
            second = pair[1].get<std::string>();
        } else {
            throw std::invalid_argument("Invalid JetMoE BPE merge");
        }
        const auto left = state_->vocab.at(first), right = state_->vocab.at(second);
        const auto result = state_->vocab.at(first + second);
        if (!state_->merges.emplace(pair_key(left, right), State::Merge{rank, result}).second)
            throw std::invalid_argument("Repeated JetMoE BPE merge");
    }
}

Tokenizer::~Tokenizer() = default;

Id Tokenizer::vocab_size() const {
    return static_cast<Id>(state_->tokens.size());
}

std::vector<Id> Tokenizer::encode(std::string_view text, std::size_t budget) const {
    std::vector<Id> ids;
    append(ids, 1, budget);
    if (!text.empty() && (text.size() - 1) / state_->max_piece_bytes >= budget - ids.size())
        throw std::invalid_argument("JetMoE prefix exceeds the token budget");
    while (!text.empty()) {
        std::size_t next = text.size();
        std::optional<Id> special;
        for (Id id = 0; id < static_cast<Id>(kSpecial.size()); ++id) {
            const auto found = text.find(kSpecial[id]);
            if (found < next) {
                next = found;
                special = id;
            }
        }
        state_->encode_span(text.substr(0, next), ids, budget);
        text.remove_prefix(next);
        if (special.has_value()) {
            append(ids, *special, budget);
            text.remove_prefix(kSpecial[*special].size());
        }
    }
    return ids;
}

std::string Tokenizer::decode(const std::vector<Id>& ids) const {
    std::string result, pending;
    const auto flush = [&] {
        if (valid_utf8(pending))
            result += pending;
        else
            for (std::size_t i = 0; i < pending.size(); ++i)
                result += kReplacement;
        pending.clear();
    };
    for (const auto id : ids) {
        if (id < static_cast<Id>(kSpecial.size()) || id >= vocab_size())
            continue;
        const auto byte = state_->byte_decoder.find(id);
        if (byte != state_->byte_decoder.end()) {
            pending.push_back(byte->second);
            continue;
        }
        flush();
        std::string_view piece = state_->tokens[id];
        for (auto position = piece.find(kSpace); position != std::string_view::npos;
             position = piece.find(kSpace)) {
            result.append(piece.substr(0, position));
            result.push_back(' ');
            piece.remove_prefix(position + kSpace.size());
        }
        result.append(piece);
    }
    flush();
    if (!result.empty() && result.front() == ' ')
        result.erase(0, 1);
    return result;
}

} // namespace trtmc::jetmoe
