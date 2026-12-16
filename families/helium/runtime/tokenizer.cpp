/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "tokenizer.h"

#include "json.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <unicode/uchar.h>
#include <unicode/utf8.h>

namespace trtmc::helium {
namespace {

constexpr std::string_view kSpace = "▁";
constexpr std::string_view kReplacement = "�";
using Id = std::int32_t;

int byte_piece(std::string_view piece) {
    if (piece.size() != 6 || piece.compare(0, 3, "<0x") != 0 || piece.back() != '>')
        return -1;
    // Tokenizers parses the two characters as an unsigned byte and accepts a plus sign.
    const auto* first = piece.data() + 3;
    if (*first == '+')
        ++first;
    const auto* end = piece.data() + 5;
    unsigned int byte = 0;
    const auto result = std::from_chars(first, end, byte, 16);
    return result.ec == std::errc{} && result.ptr == end ? static_cast<int>(byte) : -1;
}

UChar32 next_utf8(std::string_view text, Id& index) {
    UChar32 cp;
    U8_NEXT(reinterpret_cast<const std::uint8_t*>(text.data()), index, static_cast<Id>(text.size()),
            cp);
    return cp;
}

bool valid_utf8(std::string_view text) {
    for (Id i = 0; i < static_cast<Id>(text.size());) {
        if (next_utf8(text, i) < 0)
            return false;
    }
    return true;
}

bool word(UChar32 cp) {
    const auto type = u_charType(cp);
    return u_hasBinaryProperty(cp, UCHAR_ALPHABETIC) || u_isdigit(cp) ||
           type == U_NON_SPACING_MARK || type == U_COMBINING_SPACING_MARK ||
           type == U_ENCLOSING_MARK || type == U_CONNECTOR_PUNCTUATION || cp == 0x200C ||
           cp == 0x200D;
}

bool word_at(std::string_view text, Id start) {
    return start < static_cast<Id>(text.size()) && word(next_utf8(text, start));
}

bool word_before(std::string_view text, Id end) {
    if (end == 0)
        return false;
    UChar32 cp;
    U8_PREV(reinterpret_cast<const std::uint8_t*>(text.data()), 0, end, cp);
    return word(cp);
}

void push(std::vector<Id>& output, std::size_t budget, Id id) {
    if (output.size() >= budget)
        throw std::invalid_argument("Helium prefix exceeds the token budget");
    output.push_back(id);
}

} // namespace

Tokenizer::Tokenizer(std::string_view serialized, Id expected_vocab) {
    const auto config = parse_no_duplicates(serialized);
    const auto& pieces = config.at("pieces");
    const auto& added = config.at("added_ids");
    if (!pieces.is_array() || !added.is_array() || expected_vocab < 4 ||
        pieces.size() != static_cast<std::size_t>(expected_vocab))
        throw std::invalid_argument("Invalid Helium Unigram inventory");
    pieces_.reserve(pieces.size());
    for (const auto& row : pieces) {
        if (!row.is_array() || row.size() != 2 || !row[0].is_string() || !row[1].is_number())
            throw std::invalid_argument("Invalid Helium vocabulary row");
        auto piece = row[0].get<std::string>();
        const auto score = row[1].get<double>();
        if (piece.empty() || piece.size() > 128 || !std::isfinite(score) || std::abs(score) > 1000)
            throw std::invalid_argument("Invalid Helium vocabulary piece or score");
        max_piece_bytes_ = std::max(max_piece_bytes_, piece.size());
        const auto byte = byte_piece(piece);
        pieces_.push_back({std::move(piece), score, false, byte});
    }
    if (pieces_[0].text != "<unk>" || pieces_[1].text != "<s>" || pieces_[2].text != "</s>" ||
        pieces_[3].text != "<pad>")
        throw std::invalid_argument("Invalid Helium reserved tokens");
    bytes_.fill(-1);
    constexpr std::string_view digits = "0123456789ABCDEF";
    double min_score = std::numeric_limits<double>::infinity();
    for (Id i = 0; i < expected_vocab; ++i) {
        const auto& piece = pieces_[i];
        if (!vocab_.emplace(piece.text, i).second)
            throw std::invalid_argument("Repeated Helium vocabulary piece");
        min_score = std::min(min_score, piece.score);
        if (piece.byte >= 0 && piece.text[3] == digits[piece.byte / 16] &&
            piece.text[4] == digits[piece.byte % 16])
            bytes_[piece.byte] = i;
    }
    unknown_score_ = min_score - 10.0;
    for (std::size_t i = 0; i < bytes_.size(); ++i) {
        if (i != '\n' && bytes_[i] < 0)
            throw std::invalid_argument("Missing Helium byte-fallback piece");
    }

    std::unordered_set<Id> seen;
    bool newline = false;
    for (const auto& value : added) {
        if (!value.is_number_unsigned() || value.get<std::uint64_t>() >= pieces.size())
            throw std::invalid_argument("Invalid Helium added token ID");
        const auto id = value.get<Id>();
        auto& piece = pieces_[id];
        const bool single_word = piece.text != "\n";
        if ((single_word && (piece.text.front() != '<' || piece.text.back() != '>')) ||
            !seen.insert(id).second)
            throw std::invalid_argument("Invalid Helium added token");
        piece.special = id >= 1 && id <= 3;
        newline |= !single_word;
        added_.push_back({id, single_word});
    }
    if (!newline || !pieces_[1].special || !pieces_[2].special || !pieces_[3].special)
        throw std::invalid_argument("Incomplete Helium added token inventory");
}

void Tokenizer::encode_segment(std::string_view text, std::vector<Id>& ids,
                               std::size_t budget) const {
    if (text.empty())
        return;
    std::string normalized(kSpace);
    for (char ch : text) {
        if (ch == ' ')
            normalized.append(kSpace);
        else
            normalized.push_back(ch);
    }

    struct Node {
        double score = -std::numeric_limits<double>::infinity();
        Id previous = -1;
        Id id = -1;
    };
    std::vector<Node> best(normalized.size() + 1);
    best[0].score = 0;
    for (Id start = 0; start < static_cast<Id>(normalized.size());) {
        Id unit = start;
        next_utf8(normalized, unit);
        const auto update = [&](Id end, Id id, double score) {
            const auto candidate = best[start].score + score;
            if (candidate > best[end].score)
                best[end] = {candidate, start, id};
        };
        bool single = false;
        const auto limit = std::min(normalized.size(), start + max_piece_bytes_);
        for (Id end = unit; end <= static_cast<Id>(limit);) {
            const std::string_view piece(normalized.data() + start, end - start);
            if (const auto found = vocab_.find(piece); found != vocab_.end()) {
                update(end, found->second, pieces_[found->second].score);
                single |= end == unit;
            }
            if (end == static_cast<Id>(normalized.size()))
                break;
            next_utf8(normalized, end);
        }
        if (!single)
            update(unit, -1, unknown_score_);
        start = unit;
    }
    std::vector<Id> reversed;
    for (Id end = static_cast<Id>(normalized.size()); end > 0;) {
        auto start = best[end].previous;
        const auto id = best[end].id;
        if (id > 0) {
            push(reversed, budget - ids.size(), id);
        } else {
            while (start > 0 && best[start].id <= 0)
                start = best[start].previous;
            const std::string_view span(normalized.data() + start, end - start);
            if (const auto found = vocab_.find(span); found != vocab_.end()) {
                push(reversed, budget - ids.size(), found->second);
            } else {
                for (Id i = end; i > start; --i) {
                    const auto byte_id = bytes_[static_cast<std::uint8_t>(normalized[i - 1])];
                    push(reversed, budget - ids.size(), byte_id < 0 ? 0 : byte_id);
                }
            }
        }
        end = start;
    }
    ids.insert(ids.end(), reversed.rbegin(), reversed.rend());
}

std::vector<Id> Tokenizer::encode(std::string_view text, std::size_t budget) const {
    if (budget > 4096 || text.size() > budget * max_piece_bytes_ || !valid_utf8(text))
        throw std::invalid_argument("Helium prefix exceeds the token budget or is not UTF-8");
    std::vector<Id> ids;
    push(ids, budget, bos_id());
    std::size_t segment = 0;
    for (auto start = text.find_first_of("<\n"); start != std::string_view::npos;
         start = text.find_first_of("<\n", start)) {
        const Added* longest = nullptr;
        std::size_t length = 0;
        for (const auto& added : added_) {
            const auto& piece = pieces_[added.id].text;
            if (piece.size() > length && text.compare(start, piece.size(), piece) == 0) {
                longest = &added;
                length = piece.size();
            }
        }
        if (longest == nullptr) {
            ++start;
            continue;
        }
        const auto end = start + length;
        if (!longest->single_word ||
            (!word_before(text, static_cast<Id>(start)) && !word_at(text, static_cast<Id>(end)))) {
            encode_segment(text.substr(segment, start - segment), ids, budget);
            push(ids, budget, longest->id);
            segment = end;
        }
        start = end;
    }
    encode_segment(text.substr(segment), ids, budget);
    return ids;
}

std::string Tokenizer::decode(const std::vector<Id>& ids) const {
    std::string result;
    std::string bytes;
    const auto flush = [&] {
        if (valid_utf8(bytes))
            result.append(bytes);
        else
            for (std::size_t i = 0; i < bytes.size(); ++i)
                result.append(kReplacement);
        bytes.clear();
    };
    for (const auto id : ids) {
        if (id < 0 || id >= vocab_size())
            throw std::invalid_argument("Helium token ID is outside the vocabulary");
        const auto& piece = pieces_[id];
        if (piece.special)
            continue;
        if (piece.byte >= 0) {
            bytes.push_back(static_cast<char>(piece.byte));
            continue;
        }
        flush();
        auto text = std::string_view(piece.text);
        for (auto offset = text.find(kSpace); offset != std::string_view::npos;
             offset = text.find(kSpace)) {
            result.append(text.substr(0, offset));
            result.push_back(' ');
            text.remove_prefix(offset + kSpace.size());
        }
        result.append(text);
    }
    flush();
    if (!result.empty() && result.front() == ' ')
        result.erase(0, 1);
    return result;
}

} // namespace trtmc::helium
