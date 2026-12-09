/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/persimmon/runtime/tokenizer.h"

#include <algorithm>
#include <stdexcept>
#include <unicode/utf8.h>

namespace trtmc::persimmon {
namespace {
constexpr std::string_view kEnd = "|ENDOFTEXT|";
constexpr std::string_view kUnknown = "<unk>";
constexpr size_t kMaxPieceBytes = 256;

void check(sentencepiece::util::Status status) {
    if (!status.ok())
        throw std::runtime_error("Persimmon SentencePiece: " + status.ToString());
}
} // namespace

Tokenizer::Tokenizer(std::string_view model, int32_t vocab, int32_t bos) : bos_(bos) {
    if (model.empty() || model.size() > 16 * 1024 * 1024 || vocab < 2 || vocab > 262144 ||
        bos <= 0 || bos >= vocab)
        throw std::invalid_argument("Invalid Persimmon tokenizer dimensions");
    check(processor_.LoadFromSerializedProto(model));
    if (processor_.GetPieceSize() != vocab || processor_.unk_id() != 0 ||
        processor_.IdToPiece(bos) != kEnd || processor_.IdToPiece(0) != kUnknown)
        throw std::invalid_argument("Invalid Persimmon tokenizer vocabulary or special tokens");
    for (int id = 0; id < vocab; ++id)
        if (processor_.IdToPiece(id).size() > kMaxPieceBytes)
            throw std::invalid_argument("Invalid Persimmon tokenizer piece size");
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, size_t budget) const {
    if (budget == 0 || budget > 16384 || text.size() > budget * kMaxPieceBytes)
        throw std::invalid_argument("Persimmon prefix exceeds the token budget");
    const auto length = static_cast<int32_t>(text.size());
    for (int32_t offset = 0; offset < length;) {
        UChar32 codepoint;
        U8_NEXT(text.data(), offset, length, codepoint);
        if (codepoint < 0)
            throw std::invalid_argument("Persimmon prefix must be valid UTF-8");
    }

    std::vector<int32_t> result{bos_};
    size_t offset = 0;
    size_t unknown = text.find(kUnknown);
    size_t end = text.find(kEnd);
    while (offset < text.size()) {
        const size_t boundary = std::min(unknown, end);
        if (boundary != offset) {
            std::vector<int> ids;
            check(processor_.Encode(text.substr(offset, boundary - offset), &ids));
            if (ids.size() > budget - result.size())
                throw std::invalid_argument("Persimmon prefix exceeds the token budget");
            result.insert(result.end(), ids.begin(), ids.end());
        }
        if (boundary == text.npos)
            break;
        if (result.size() == budget)
            throw std::invalid_argument("Persimmon prefix exceeds the token budget");
        if (unknown < end) {
            result.push_back(0);
            offset = unknown + kUnknown.size();
            unknown = text.find(kUnknown, offset);
        } else {
            result.push_back(bos_);
            offset = end + kEnd.size();
            end = text.find(kEnd, offset);
        }
    }
    return result;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::vector<int> ordinary;
    ordinary.reserve(ids.size());
    for (const auto id : ids) {
        if (id < 0 || id >= processor_.GetPieceSize())
            throw std::invalid_argument("Persimmon generated token is outside the vocabulary");
        if (id != bos_ && id != 0)
            ordinary.push_back(id);
    }
    std::string text;
    check(processor_.Decode(ordinary, &text));
    return text;
}
} // namespace trtmc::persimmon
