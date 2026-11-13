/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llava_next_video/runtime/tokenizer.h"

#include <array>
#include <stdexcept>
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
    auto ordinary = [&](std::string chunk) {
        std::size_t offset = 0;
        while ((offset = chunk.find(' ', offset)) != std::string::npos) {
            chunk.replace(offset, 1, "▁");
            offset += 3;
        }
        if (initial && !chunk.empty())
            chunk = "▁" + chunk;
        initial = false;
        std::vector<int> values;
        if (!processor_->Encode(chunk, &values).ok())
            throw std::invalid_argument("llava_next_video tokenization failed");
        ids.insert(ids.end(), values.begin(), values.end());
    };
    std::size_t offset = 0;
    while (offset < text.size()) {
        const std::pair<std::string, int>* selected = nullptr;
        std::size_t first = std::string::npos;
        for (const auto& special : specials) {
            const auto found = text.find(special.first, offset);
            if (found < first) {
                first = found;
                selected = &special;
            }
        }
        if (!selected) {
            ordinary(text.substr(offset));
            break;
        }
        ordinary(text.substr(offset, first - offset));
        ids.push_back(selected->second);
        offset = first + selected->first.size();
    }
    return ids;
}
std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::vector<int> ordinary;
    for (const auto id : ids) {
        if (id < 0 || id >= 32064)
            throw std::invalid_argument("llava_next_video token outside vocabulary");
        if (id > 2 && id < 32000)
            ordinary.push_back(id);
    }
    std::string text;
    if (!processor_->Decode(ordinary, &text).ok())
        throw std::runtime_error("llava_next_video decoding failed");
    if (!text.empty() && text.front() == ' ')
        text.erase(0, 1);
    return text;
}
} // namespace trtmc::llava_next_video
