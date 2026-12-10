/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "tokenizer.h"

#include "json.h"

#include <algorithm>
#include <limits>
#include <queue>
#include <stdexcept>
#include <tuple>

namespace trtmc::vaultgemma {
namespace {
using Id = Tokenizer::Id;
constexpr std::string_view kSpace = "▁";
constexpr std::string_view kReplacement = "�";

unsigned char byte(char value) {
    return static_cast<unsigned char>(value);
}

std::uint64_t pair_key(Id left, Id right) {
    return (static_cast<std::uint64_t>(left) << 32) | static_cast<std::uint32_t>(right);
}

Id read_id(const nlohmann::json& value, Id limit) {
    if (!value.is_number_unsigned() ||
        value.get<std::uint64_t>() >= static_cast<std::uint64_t>(limit))
        throw std::invalid_argument("VaultGemma tokenizer ID is outside the vocabulary");
    return value.get<Id>();
}

std::size_t utf8_width(std::string_view text) {
    const auto lead = byte(text[0]);
    if (lead <= 0x7f)
        return 1;
    if (lead < 0xc2 || lead > 0xf4)
        return 0;
    const std::size_t width = lead < 0xe0 ? 2 : (lead < 0xf0 ? 3 : 4);
    if (width > text.size())
        return 0;
    for (std::size_t i = 1; i < width; ++i)
        if ((byte(text[i]) & 0xc0) != 0x80)
            return 0;
    const auto second = byte(text[1]);
    if ((lead == 0xe0 && second < 0xa0) || (lead == 0xed && second >= 0xa0) ||
        (lead == 0xf0 && second < 0x90) || (lead == 0xf4 && second >= 0x90))
        return 0;
    return width;
}

bool valid_utf8(std::string_view text) {
    while (!text.empty()) {
        const auto width = utf8_width(text);
        if (width == 0)
            return false;
        text.remove_prefix(width);
    }
    return true;
}

void replace_spaces(std::string_view text, std::string& output) {
    while (true) {
        const auto pos = text.find(kSpace);
        output.append(text.substr(0, pos));
        if (pos == std::string_view::npos)
            return;
        output.push_back(' ');
        text.remove_prefix(pos + kSpace.size());
    }
}

void append_id(std::vector<Id>& output, Id id, std::size_t budget) {
    if (output.size() == budget)
        throw std::invalid_argument("VaultGemma prefix exceeds the token budget");
    output.push_back(id);
}

} // namespace

Tokenizer::Tokenizer(std::string_view serialized, Id vocab, Id bos) : bos_(bos) {
    if (vocab <= 0 || bos < 0 || bos >= vocab)
        throw std::invalid_argument("Invalid VaultGemma tokenizer dimensions");
    const auto data = parse_no_duplicates(serialized);
    const auto& pieces = data.at("pieces");
    if (!pieces.is_array() || pieces.size() != static_cast<std::size_t>(vocab))
        throw std::invalid_argument("VaultGemma tokenizer vocabulary size differs from the engine");
    pieces_ = pieces.get<std::vector<std::string>>();
    special_.resize(pieces_.size());
    byte_values_.assign(pieces_.size(), -1);
    piece_ids_.reserve(pieces_.size());
    for (Id i = 0; i < vocab; ++i) {
        const auto& piece = pieces_[i];
        if (piece.empty() || !piece_ids_.emplace(piece, i).second)
            throw std::invalid_argument("VaultGemma tokenizer has an empty or duplicate piece");
        max_piece_bytes_ = std::max(max_piece_bytes_, piece.size());
    }
    constexpr std::string_view hex = "0123456789ABCDEF";
    for (unsigned int value = 0; value < bytes_.size(); ++value) {
        const char token[] = {'<', '0', 'x', hex[value >> 4], hex[value & 15], '>'};
        const auto found = piece_ids_.find(std::string_view(token, sizeof(token)));
        if (found == piece_ids_.end())
            throw std::invalid_argument("VaultGemma tokenizer lacks complete byte fallback");
        bytes_[value] = found->second;
        byte_values_[found->second] = static_cast<int>(value);
    }
    const auto& added = data.at("added");
    if (!added.is_array() || added.size() > pieces_.size())
        throw std::invalid_argument("Invalid VaultGemma added token list");
    std::vector<bool> seen(pieces_.size());
    for (const auto& entry : added) {
        if (!entry.is_array() || entry.size() != 2 || !entry[1].is_boolean())
            throw std::invalid_argument("Invalid VaultGemma added token");
        const Id id = read_id(entry[0], vocab);
        if (seen[id] || byte_values_[id] >= 0)
            throw std::invalid_argument("Invalid VaultGemma added token ID");
        seen[id] = true;
        special_[id] = entry[1].get<bool>();
        added_[byte(pieces_[id][0])].push_back(id);
    }
    if (!special_[bos_])
        throw std::invalid_argument("VaultGemma BOS must be a special token");
    for (auto& group : added_)
        std::sort(group.begin(), group.end(),
                  [&](Id a, Id b) { return pieces_[a].size() > pieces_[b].size(); });

    const auto& merges = data.at("merges");
    if (!merges.is_array() ||
        merges.size() >= static_cast<std::size_t>(std::numeric_limits<Id>::max()))
        throw std::invalid_argument("Invalid VaultGemma BPE merge list");
    merges_.reserve(merges.size());
    Id rank = 0;
    for (const auto& entry : merges) {
        if (!entry.is_array() || entry.size() != 3)
            throw std::invalid_argument("Invalid VaultGemma BPE merge");
        const Id left = read_id(entry[0], vocab);
        const Id right = read_id(entry[1], vocab);
        const Id result = read_id(entry[2], vocab);
        const std::string_view string = pieces_[result];
        const auto& prefix = pieces_[left];
        if (string.compare(0, prefix.size(), prefix) != 0 ||
            string.substr(prefix.size()) != pieces_[right] ||
            !merges_.emplace(pair_key(left, right), Merge{rank, result}).second)
            throw std::invalid_argument("VaultGemma BPE merge does not match its pieces");
        ++rank;
    }
}

Id Tokenizer::match_added(std::string_view text) const {
    for (const Id id : added_[byte(text[0])]) {
        const auto& piece = pieces_[id];
        if (text.compare(0, piece.size(), piece) == 0)
            return id;
    }
    return -1;
}

std::vector<Id> Tokenizer::encode(std::string_view text, std::size_t budget) const {
    // Each token covers at most max_piece_bytes_ source bytes. Reserve a slot for BOS.
    if (budget == 0 || (!text.empty() && (text.size() - 1) / max_piece_bytes_ >= budget - 1))
        throw std::invalid_argument("VaultGemma prefix exceeds the token budget");

    std::vector<Id> output{bos_};
    std::size_t start = 0;
    for (std::size_t pos = 0; pos < text.size();) {
        const auto id = match_added(text.substr(pos));
        if (id < 0) {
            const auto width = utf8_width(text.substr(pos));
            if (width == 0)
                throw std::invalid_argument("VaultGemma requires valid UTF-8 text");
            pos += width;
            continue;
        }
        encode_span(text.substr(start, pos - start), output, budget);
        append_id(output, id, budget);
        pos += pieces_[id].size();
        start = pos;
    }
    encode_span(text.substr(start), output, budget);
    return output;
}

void Tokenizer::encode_span(std::string_view text, std::vector<Id>& output,
                            std::size_t budget) const {
    if (text.empty())
        return;

    struct Node {
        Id id;
        std::size_t prev, next;
    };
    constexpr auto none = std::numeric_limits<std::size_t>::max();
    std::vector<Node> nodes;
    auto add_symbol = [&](Id id) {
        const auto index = nodes.size();
        nodes.push_back({id, index == 0 ? none : index - 1, index + 1});
    };
    while (!text.empty()) {
        const auto width = utf8_width(text);
        const auto scalar = text.substr(0, width);
        const auto normalized = scalar == " " ? kSpace : scalar;
        const auto found = piece_ids_.find(normalized);
        if (found == piece_ids_.end()) {
            for (const char value : normalized)
                add_symbol(bytes_[byte(value)]);
        } else {
            add_symbol(found->second);
        }
        text.remove_prefix(width);
    }

    // Each queued entry describes adjacent stable indices at the time it was found.
    // Recheck adjacency and rank after a merge invalidates neighbors' entries.
    using Entry = std::tuple<Id, std::size_t, std::size_t>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<>> queue;
    auto enqueue = [&](std::size_t left) {
        const auto right = nodes[left].next;
        if (right >= nodes.size())
            return;
        const auto found = merges_.find(pair_key(nodes[left].id, nodes[right].id));
        if (found != merges_.end())
            queue.emplace(found->second.rank, left, right);
    };
    for (std::size_t i = 0; i < nodes.size(); ++i)
        enqueue(i);
    while (!queue.empty()) {
        const auto [rank, left, right] = queue.top();
        queue.pop();
        if (nodes[left].next != right || nodes[right].next == none)
            continue;
        const auto found = merges_.find(pair_key(nodes[left].id, nodes[right].id));
        if (found == merges_.end() || found->second.rank != rank)
            continue;
        nodes[left].id = found->second.result;
        nodes[left].next = nodes[right].next;
        nodes[right].next = none;
        if (nodes[left].next < nodes.size())
            nodes[nodes[left].next].prev = left;
        if (nodes[left].prev != none)
            enqueue(nodes[left].prev);
        enqueue(left);
    }
    for (std::size_t current = 0; current < nodes.size(); current = nodes[current].next)
        append_id(output, nodes[current].id, budget);
}

std::string Tokenizer::decode(const std::vector<Id>& ids) const {
    std::string output;
    std::string buffered_bytes;
    auto flush_bytes = [&] {
        if (valid_utf8(buffered_bytes))
            output.append(buffered_bytes);
        else
            for (std::size_t i = 0; i < buffered_bytes.size(); ++i)
                output.append(kReplacement);
        buffered_bytes.clear();
    };
    for (const Id id : ids) {
        if (id < 0 || id >= vocab_size())
            throw std::invalid_argument("VaultGemma generated an out-of-range token ID");
        if (special_[id])
            continue;
        if (byte_values_[id] >= 0) {
            buffered_bytes.push_back(static_cast<char>(byte_values_[id]));
        } else {
            flush_bytes();
            replace_spaces(pieces_[id], output);
        }
    }
    flush_bytes();
    return output;
}

} // namespace trtmc::vaultgemma
