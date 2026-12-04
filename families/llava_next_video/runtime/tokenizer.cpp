/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llava_next_video/runtime/tokenizer.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <stdexcept>
#include <string_view>
#include <unicode/uchar.h>
#include <unicode/utf8.h>

namespace trtmc::llava_next_video {
namespace {
const std::array<std::pair<std::string, int>, 5> specials{
    {{"<unk>", 0}, {"<s>", 1}, {"</s>", 2}, {"<video>", 32000}, {"<image>", 32001}}};
}
Tokenizer::Tokenizer(const std::string& model)
    : processor_(std::make_unique<sentencepiece::SentencePieceProcessor>()) {
    if (!processor_->LoadFromSerializedProto(model).ok() || processor_->GetPieceSize() != 32000)
        throw std::invalid_argument("llava_next_video requires its 32000-piece BPE model");
}
std::vector<std::int32_t> Tokenizer::encode_prompt(const std::string& prompt) const {
    if (prompt.find("<video>") != std::string::npos || prompt.find("<image>") != std::string::npos)
        throw std::invalid_argument(
            "llava_next_video inserts its video placeholders automatically");
    std::vector<std::int32_t> ids{1};
    std::string text = "USER: ";
    for (int i = 0; i < 288; ++i)
        text += "<video>";
    text += "\n" + prompt + " ASSISTANT:";
    bool initial = true;
    auto ordinary = [&](std::string_view source) {
        std::string chunk;
        chunk.reserve(source.size());
        if (initial && !source.empty())
            chunk += "▁";
        for (const char c : source) {
            if (c == ' ')
                chunk += "▁";
            else
                chunk.push_back(c);
        }
        initial = false;
        std::vector<int> values;
        if (!processor_->Encode(chunk, &values).ok())
            throw std::invalid_argument("llava_next_video tokenization failed");
        ids.insert(ids.end(), values.begin(), values.end());
    };
    const std::string_view input{text};
    std::size_t first = 0;
    for (std::size_t offset = 0; offset < input.size();) {
        if (input[offset] != '<') {
            ++offset;
            continue;
        }
        const auto suffix = input.substr(offset);
        const auto selected =
            std::find_if(specials.begin(), specials.end(),
                         [&](const auto& special) { return suffix.compare(0, special.first.size(), special.first) == 0; });
        if (selected == specials.end()) {
            ++offset;
            continue;
        }
        ordinary(input.substr(first, offset - first));
        ids.push_back(selected->second);
        offset += selected->first.size();
        first = offset;
    }
    if (first < input.size())
        ordinary(input.substr(first));
    return ids;
}
std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::string text;
    std::string bytes;
    auto flush_bytes = [&]() {
        const auto length = static_cast<std::int32_t>(bytes.size());
        std::int32_t offset = 0;
        while (offset < length) {
            UChar32 cp;
            U8_NEXT(bytes.data(), offset, length, cp);
            if (cp < 0) {
                for (std::size_t i = 0; i < bytes.size(); ++i)
                    text += "\xef\xbf\xbd";
                bytes.clear();
                return;
            }
        }
        text += bytes;
        bytes.clear();
    };
    constexpr std::string_view metaspace = "▁";
    for (const auto id : ids) {
        if (id < 0 || id >= 32064)
            throw std::invalid_argument("llava_next_video token outside vocabulary");
        if (id <= 2 || id >= 32000)
            continue;
        std::string_view piece = processor_->IdToPiece(id);
        if (processor_->IsByte(id) && piece.size() == 6) {
            unsigned int byte = 0;
            const auto parsed = std::from_chars(piece.data() + 3, piece.data() + 5, byte, 16);
            if (parsed.ec != std::errc{} || parsed.ptr != piece.data() + 5)
                throw std::runtime_error("llava_next_video invalid SentencePiece byte token");
            bytes.push_back(static_cast<char>(byte));
            continue;
        }
        flush_bytes();
        for (std::size_t position = piece.find(metaspace); position != std::string_view::npos;
             position = piece.find(metaspace)) {
            text += piece.substr(0, position);
            text.push_back(' ');
            piece.remove_prefix(position + metaspace.size());
        }
        text += piece;
    }
    flush_bytes();
    if (!text.empty() && text.front() == ' ')
        text.erase(0, 1);
    return text;
}
} // namespace trtmc::llava_next_video
