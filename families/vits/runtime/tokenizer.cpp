/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/vits/runtime/tokenizer.h"

#include <limits>
#include <stdexcept>
#include <unicode/locid.h>
#include <unicode/unistr.h>

namespace trtmc::vits {
Tokenizer::Tokenizer(std::unordered_map<std::string, std::int32_t> vocab, std::int32_t capacity)
    : vocab_(std::move(vocab)), capacity_(capacity) {
    const auto pad = vocab_.find("k");
    if (capacity_ < 3 || vocab_.size() != 38 || pad == vocab_.end() || pad->second != 0 ||
        vocab_.count(" ") == 0)
        throw std::invalid_argument("vits requires the English MMS character vocabulary");
    for (const auto& [piece, id] : vocab_)
        if (piece.empty() || id < 0 || id >= 38)
            throw std::invalid_argument("vits invalid character vocabulary");
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text) const {
    if (text.size() > static_cast<std::size_t>(std::numeric_limits<int32_t>::max()))
        throw std::invalid_argument("vits input text is too long");
    const auto unicode = icu::UnicodeString::fromUTF8(icu::StringPiece(text.data(), text.size()));
    const auto space = vocab_.at(" ");
    std::vector<std::int32_t> ids;
    bool in_segment = false;
    std::size_t pending_spaces = 0;
    auto emit = [&](std::int32_t id) {
        // The checkpoint's pad spelling "k" is also an added special token.
        // Its bare ID separates independently blank-interspersed text chunks.
        if (id == 0) {
            ids.push_back(0);
            in_segment = false;
        } else {
            if (!in_segment)
                ids.push_back(0);
            ids.push_back(id);
            ids.push_back(0);
            in_segment = true;
        }
        if (ids.size() > static_cast<std::size_t>(capacity_))
            throw std::invalid_argument("vits text exceeds the bundle token capacity");
    };
    for (int32_t i = 0; i < unicode.length();) {
        const auto codepoint = unicode.char32At(i);
        i += U16_LENGTH(codepoint);
        icu::UnicodeString lower(codepoint);
        std::string original;
        lower.toUTF8String(original);
        if (!vocab_.count(original))
            lower.toLower(icu::Locale::getRoot());
        for (int32_t j = 0; j < lower.length();) {
            const auto normalized = lower.char32At(j);
            j += U16_LENGTH(normalized);
            std::string piece;
            icu::UnicodeString(normalized).toUTF8String(piece);
            const auto found = vocab_.find(piece);
            if (found == vocab_.end())
                continue;
            if (found->second == space) {
                if (!ids.empty())
                    ++pending_spaces;
                continue;
            }
            if (pending_spaces > static_cast<std::size_t>(capacity_))
                throw std::invalid_argument("vits text exceeds the bundle token capacity");
            for (std::size_t pending = 0; pending < pending_spaces; ++pending)
                emit(space);
            pending_spaces = 0;
            emit(found->second);
        }
    }
    return ids;
}
} // namespace trtmc::vits
