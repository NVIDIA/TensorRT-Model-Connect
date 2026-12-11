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

[[noreturn]] void invalid_proto() {
    throw std::invalid_argument("Invalid Persimmon tokenizer serialization");
}

uint64_t read_varint(std::string_view& bytes) {
    uint64_t value = 0;
    for (unsigned shift = 0; shift < 64 && !bytes.empty(); shift += 7) {
        const auto byte = static_cast<unsigned char>(bytes.front());
        bytes.remove_prefix(1);
        if (shift == 63 && byte > 1)
            invalid_proto();
        value |= static_cast<uint64_t>(byte & 0x7fU) << shift;
        if (byte < 128) {
            if (shift != 0 && byte == 0)
                invalid_proto();
            return value;
        }
    }
    invalid_proto();
}

struct ProtoField {
    uint32_t number;
    unsigned wire_type;
    std::string_view bytes;
};

ProtoField read_field(std::string_view& source) {
    const auto key = read_varint(source);
    if (key < 8 || key > UINT32_MAX)
        invalid_proto();
    ProtoField field{static_cast<uint32_t>(key >> 3), static_cast<unsigned>(key & 7U), {}};
    uint64_t length;
    switch (field.wire_type) {
    case 0:
        read_varint(source);
        return field;
    case 1:
        length = 8;
        break;
    case 2:
        length = read_varint(source);
        break;
    case 5:
        length = 4;
        break;
    default:
        invalid_proto();
    }
    if (length > source.size())
        invalid_proto();
    field.bytes = source.substr(0, static_cast<size_t>(length));
    source.remove_prefix(static_cast<size_t>(length));
    return field;
}

void reject_precompiled_normalization(std::string_view model) {
    // The checkpoint uses identity normalization. Inspect all occurrences of
    // ModelProto.normalizer_spec and denormalizer_spec before SentencePiece 0.2.0
    // can load a precompiled character map (CVE-2026-1260).
    while (!model.empty()) {
        const auto field = read_field(model);
        if (field.number != 3 && field.number != 5)
            continue;
        if (field.wire_type != 2)
            invalid_proto();
        auto spec = field.bytes;
        while (!spec.empty()) {
            const auto entry = read_field(spec);
            if (entry.number != 2)
                continue;
            if (entry.wire_type != 2)
                invalid_proto();
            if (!entry.bytes.empty())
                throw std::invalid_argument("Persimmon does not support precompiled normalization");
        }
    }
}

void check(sentencepiece::util::Status status) {
    if (!status.ok())
        throw std::runtime_error("Persimmon SentencePiece: " + status.ToString());
}
} // namespace

Tokenizer::Tokenizer(std::string_view model, int32_t vocab, int32_t bos) : bos_(bos) {
    if (model.empty() || model.size() > 16 * 1024 * 1024 || vocab < 2 || vocab > 262144 ||
        bos <= 0 || bos >= vocab)
        throw std::invalid_argument("Invalid Persimmon tokenizer dimensions");
    reject_precompiled_normalization(model);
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
