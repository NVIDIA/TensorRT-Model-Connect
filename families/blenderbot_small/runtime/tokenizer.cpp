/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/blenderbot_small/runtime/tokenizer.h"

#include "families/blenderbot_small/runtime/bundle_json.h"

#include <algorithm>
#include <functional>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unicode/locid.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>
#include <unicode/utf8.h>
#include <utility>

namespace trtmc::blenderbot_small {
namespace {

bool whitespace(UChar32 character) {
    return u_isUWhiteSpace(character) || (character >= 0x1C && character <= 0x1F);
}

UChar32 next_char(std::string_view text, std::int32_t& offset) {
    UChar32 character;
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    U8_NEXT(bytes, offset, static_cast<std::int32_t>(text.size()), character);
    if (character < 0)
        throw std::invalid_argument("BlenderBot Small input is not valid UTF-8");
    return character;
}

std::string pair_key(std::string_view first, std::string_view second) {
    std::string key(first);
    key.push_back('\0');
    key.append(second);
    return key;
}

std::int32_t read_id(const nlohmann::json& value, std::int32_t size) {
    if (!value.is_number_unsigned() ||
        value.get<std::uint64_t>() >= static_cast<std::uint64_t>(size))
        throw std::invalid_argument("Invalid BlenderBot Small vocabulary ID");
    return value.get<std::int32_t>();
}

void append_id(std::vector<std::int32_t>& ids, std::int32_t id, std::size_t capacity) {
    if (ids.size() == capacity)
        throw std::invalid_argument("BlenderBot Small source exceeds the bundle's token capacity");
    ids.push_back(id);
}

} // namespace

Tokenizer::Tokenizer(std::string_view data, std::int32_t vocab_size) : tokens_(vocab_size) {
    const auto json = parse_bundle_json(data);
    const auto& vocab = json.at("vocab");
    if (!vocab.is_object() || vocab.size() != tokens_.size())
        throw std::invalid_argument("Invalid BlenderBot Small vocabulary size");

    for (const auto& [token, value] : vocab.items()) {
        const auto id = read_id(value, vocab_size);
        if (token.empty() || !tokens_[id].empty())
            throw std::invalid_argument("BlenderBot Small vocabulary is not a bijection");
        tokens_[id] = token;
        vocab_.emplace(token, id);
    }

    const auto& merges = json.at("merges");
    if (!merges.is_array())
        throw std::invalid_argument("Invalid BlenderBot Small BPE merges");
    for (std::size_t rank = 0; rank < merges.size(); ++rank) {
        const auto& entry = merges[rank];
        if (!entry.is_array() || entry.size() != 2)
            throw std::invalid_argument("Malformed BlenderBot Small BPE merge");
        const auto first = entry[0].get<std::string>();
        const auto second = entry[1].get<std::string>();
        if (first.empty() || second.empty() || first.find('\0') != std::string::npos ||
            second.find('\0') != std::string::npos)
            throw std::invalid_argument("Invalid BlenderBot Small BPE symbols");
        max_symbol_bytes_ = std::max(max_symbol_bytes_, first.size() + second.size());
        ranks_.insert_or_assign(pair_key(first, second), rank);
    }

    const auto& special = json.at("specials");
    if (!special.is_object() || special.size() != 4)
        throw std::invalid_argument("Invalid BlenderBot Small special tokens");
    for (const auto* token : {"__start__", "__end__", "__null__", "__unk__"}) {
        const auto id = read_id(special.at(token), vocab_size);
        if (tokens_[id] != token)
            throw std::invalid_argument("BlenderBot Small special tokens disagree with vocabulary");
        specials_.emplace(token, id);
        special_ids_.insert(id);
    }
    unk_id_ = read_id(json.at("unk_id"), vocab_size);
    if (unk_id_ != specials_.at("__unk__"))
        throw std::invalid_argument("BlenderBot Small unknown token ID disagrees with vocabulary");
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, std::size_t capacity) const {
    if (text.size() > 1'048'576)
        throw std::invalid_argument("BlenderBot Small source exceeds the UTF-8 byte limit");
    std::vector<std::int32_t> ids;
    while (!text.empty()) {
        auto position = text.size();
        const std::string* matched = nullptr;
        std::int32_t id = 0;
        for (const auto& [token, token_id] : specials_) {
            const auto found = text.find(token);
            if (found < position) {
                position = found;
                matched = &token;
                id = token_id;
            }
        }
        append_plain(text.substr(0, position), ids, capacity);
        if (!matched)
            break;
        append_id(ids, id, capacity);
        text.remove_prefix(position + matched->size());
    }
    if (ids.empty())
        throw std::invalid_argument("BlenderBot Small requires at least one source token");
    return ids;
}

void Tokenizer::append_plain(std::string_view text, std::vector<std::int32_t>& ids,
                             std::size_t capacity) const {
    const auto size = static_cast<std::int32_t>(text.size());
    std::int32_t offset = 0;
    while (offset < size) {
        const auto start = offset;
        auto character = next_char(text, offset);
        if (whitespace(character))
            continue;
        std::string word;
        auto begin = start;
        auto end = offset;
        for (;;) {
            if (character < 128 && std::string_view(".,!?()'").find(static_cast<char>(character)) !=
                                       std::string_view::npos) {
                word.append(text.substr(begin, end - begin - 1));
                if (!word.empty())
                    append_word(word, ids, capacity);
                word.assign(1, static_cast<char>(character));
                begin = end;
                if (character == '\'') {
                    append_word(word, ids, capacity);
                    word.clear();
                }
            }
            if (offset == size)
                break;
            character = next_char(text, offset);
            if (whitespace(character))
                break;
            end = offset;
        }
        word.append(text.substr(begin, end - begin));
        if (!word.empty())
            append_word(word, ids, capacity);
        // The apostrophe inserts a space, so the reference collapses it and the newline.
        if (offset > end && character == '\n' && text[end - 1] != '\'')
            append_word("__newln__", ids, capacity);
    }
}

void Tokenizer::append_word(std::string_view word, std::vector<std::int32_t>& ids,
                            std::size_t capacity) const {
    const auto lowercase = icu::UnicodeString::fromUTF8(icu::StringPiece(word.data(), word.size()))
                               .toLower(icu::Locale::getRoot());
    // Even an unknown token can consume a merged symbol. Use the longest merge,
    // rather than the longest vocabulary token, when bounding the remaining bytes.
    std::string utf8;
    lowercase.toUTF8String(utf8);
    if (utf8.size() > (capacity - ids.size()) * max_symbol_bytes_)
        throw std::invalid_argument(
            "BlenderBot Small word cannot fit the remaining token capacity");

    std::vector<std::string> symbols;
    for (std::int32_t offset = 0; offset < lowercase.length();) {
        const auto end = lowercase.moveIndex32(offset, 1);
        std::string symbol;
        lowercase.tempSubStringBetween(offset, end).toUTF8String(symbol);
        symbols.push_back(std::move(symbol));
        offset = end;
    }
    if (symbols.empty())
        return;
    const auto size = symbols.size();
    if (size > 1)
        symbols.back().append("</w>");
    std::vector<std::size_t> previous(size), next(size), revision(size);
    for (std::size_t i = 0; i < size; ++i) {
        previous[i] = i == 0 ? size : i - 1;
        next[i] = i + 1;
    }

    struct Pair {
        std::size_t rank;
        std::size_t left;
        std::size_t right;
        std::size_t left_revision;
        std::size_t right_revision;
        bool operator>(const Pair& other) const {
            return std::tie(rank, left) > std::tie(other.rank, other.left);
        }
    };
    std::priority_queue<Pair, std::vector<Pair>, std::greater<>> candidates;
    const auto add_pair = [&](std::size_t left) {
        if (left == size || next[left] == size)
            return;
        const auto right = next[left];
        const auto rank = ranks_.find(pair_key(symbols[left], symbols[right]));
        if (rank != ranks_.end())
            candidates.push({rank->second, left, right, revision[left], revision[right]});
    };
    for (std::size_t i = 0; i + 1 < size; ++i)
        add_pair(i);

    std::vector<std::size_t> affected;
    while (!candidates.empty()) {
        // Merge every non-overlapping occurrence of the selected pair from left to right.
        // A newly adjacent pair is eligible only after this rank's batch finishes.
        const auto rank = candidates.top().rank;
        affected.clear();
        while (!candidates.empty() && candidates.top().rank == rank) {
            const auto match = candidates.top();
            candidates.pop();
            const auto left = match.left;
            const auto right = match.right;
            if (next[left] != right || revision[left] != match.left_revision ||
                revision[right] != match.right_revision)
                continue;
            symbols[left] += symbols[right];
            symbols[right].clear();
            ++revision[left];
            ++revision[right];
            next[left] = next[right];
            next[right] = size;
            if (next[left] != size)
                previous[next[left]] = left;
            affected.push_back(previous[left]);
            affected.push_back(left);
        }
        for (const auto index : affected)
            add_pair(index);
    }

    for (std::size_t i = 0; i != size; i = next[i]) {
        if (next[i] != size)
            symbols[i].append("@@");
        else if (size > 1)
            symbols[i].resize(symbols[i].size() - 4);
        const auto match = vocab_.find(symbols[i]);
        append_id(ids, match == vocab_.end() ? unk_id_ : match->second, capacity);
    }
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::string result;
    for (const auto id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= tokens_.size())
            throw std::invalid_argument("BlenderBot Small output ID is outside the vocabulary");
        if (special_ids_.count(id) != 0)
            continue;
        if (result.size() >= 2 && result.compare(result.size() - 2, 2, "@@") == 0)
            result.resize(result.size() - 2);
        else if (!result.empty())
            result.push_back(' ');
        result += tokens_[id];
    }
    return result;
}

} // namespace trtmc::blenderbot_small
