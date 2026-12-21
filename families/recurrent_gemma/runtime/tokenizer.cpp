/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/recurrent_gemma/runtime/tokenizer.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <unicode/uchar.h>
#include <unicode/utf8.h>

namespace trtmc::recurrent_gemma {
namespace {

std::string_view validate_and_trim(std::string_view text) {
    if (text.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
        throw std::invalid_argument("RecurrentGemma tokenizer input is too large");
    const auto length = static_cast<std::int32_t>(text.size());
    std::int32_t first = length;
    std::int32_t last = length;
    for (std::int32_t offset = 0; offset < length;) {
        const auto start = offset;
        UChar32 character;
        U8_NEXT(text.data(), offset, length, character);
        if (character < 0)
            throw std::invalid_argument("RecurrentGemma prompt must be valid UTF-8");
        if (u_isUWhiteSpace(character) || (character >= 0x1C && character <= 0x1F))
            continue;
        if (first == length)
            first = start;
        last = offset;
    }
    return text.substr(first, last - first);
}

} // namespace

Tokenizer::Tokenizer(std::string_view bytes, std::int32_t vocab, std::int32_t bos, std::int32_t eos,
                     std::int32_t pad)
    : bos_(bos), eos_(eos), pad_(pad) {
    if (!processor_.LoadFromSerializedProto(bytes).ok() || processor_.GetPieceSize() != vocab ||
        processor_.bos_id() != bos || processor_.eos_id() != eos || processor_.pad_id() != pad)
        throw std::invalid_argument("RecurrentGemma tokenizer IDs disagree with the bundle");
    unk_ = processor_.unk_id();
    start_ = processor_.PieceToId("<start_of_turn>");
    end_ = processor_.PieceToId("<end_of_turn>");
    if (unk_ < 0 || start_ == unk_ || end_ == unk_ || start_ == end_)
        throw std::invalid_argument("RecurrentGemma tokenizer lacks required turn delimiters");
}

void Tokenizer::append(std::string_view text, std::vector<std::int32_t>& ids) const {
    // SentencePiece does not encode its own reserved control pieces from text.
    // The checkpoint tokenizer recognizes their literal spellings.
    const std::array<std::int32_t, 4> control{bos_, eos_, pad_, unk_};
    auto ordinary_from = std::size_t{0};
    const auto append_ordinary = [&](std::size_t end) {
        std::vector<int> ordinary;
        if (!processor_.Encode(text.substr(ordinary_from, end - ordinary_from), &ordinary).ok())
            throw std::invalid_argument("RecurrentGemma prompt tokenization failed");
        ids.insert(ids.end(), ordinary.begin(), ordinary.end());
    };
    for (auto offset = text.find('<'); offset != text.npos; offset = text.find('<', offset + 1)) {
        for (const auto id : control) {
            const auto& piece = processor_.IdToPiece(id);
            if (text.compare(offset, piece.size(), piece) != 0)
                continue;
            append_ordinary(offset);
            ids.push_back(id);
            ordinary_from = offset + piece.size();
            offset = ordinary_from - 1;
            break;
        }
    }
    append_ordinary(text.size());
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, bool chat) const {
    std::vector<std::int32_t> ids{bos_};
    const auto trimmed = validate_and_trim(text);
    if (!chat) {
        append(text, ids);
        return ids;
    }

    ids.push_back(start_);
    std::string user("user\n");
    user.append(trimmed);
    append(user, ids);
    ids.push_back(end_);
    append("\n", ids);
    ids.push_back(start_);
    append("model\n", ids);
    return ids;
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::vector<int> ordinary;
    ordinary.reserve(ids.size());
    for (const auto id : ids)
        if (id != bos_ && id != eos_ && id != pad_ && id != unk_ && id != start_ && id != end_)
            ordinary.push_back(id);
    std::string text;
    if (!processor_.Decode(ordinary, &text).ok())
        throw std::runtime_error("RecurrentGemma token decoding failed");
    return text;
}

} // namespace trtmc::recurrent_gemma
