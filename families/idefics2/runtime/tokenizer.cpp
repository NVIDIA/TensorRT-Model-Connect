/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/idefics2/runtime/tokenizer.h"

#include <array>
#include <stdexcept>
#include <unicode/uchar.h>
#include <unicode/utf8.h>

namespace trtmc::idefics2 {
namespace {
const std::array<std::pair<std::string, int>, 6> specials{{{"<unk>", 0},
                                                           {"<s>", 1},
                                                           {"</s>", 2},
                                                           {"<fake_token_around_image>", 32000},
                                                           {"<image>", 32001},
                                                           {"<end_of_utterance>", 32002}}};
}
Tokenizer::Tokenizer(const std::string& model)
    : processor_(std::make_unique<sentencepiece::SentencePieceProcessor>()) {
    if (!processor_->LoadFromSerializedProto(model).ok() || processor_->GetPieceSize() != 32000)
        throw std::invalid_argument("idefics2 requires its 32000-piece BPE model");
}
std::vector<std::int32_t> Tokenizer::encode_prompt(const std::string& prompt) const {
    if (prompt.find("<image>") != std::string::npos)
        throw std::invalid_argument("idefics2 inserts the single image prefix automatically");
    std::vector<std::int32_t> ids{1};
    const std::string fake = "<fake_token_around_image>";
    std::string image = fake;
    for (int i = 0; i < 64; ++i)
        image += "<image>";
    image += fake;
    std::string text;
    for (int i = 0; i < 5; ++i)
        text += image;
    text += prompt;
    // Match the processor's one-pass collapse of adjacent fake markers.
    const auto doubled = fake + fake;
    std::size_t search = 0;
    while ((search = text.find(doubled, search)) != std::string::npos) {
        text.replace(search, doubled.size(), fake);
        search += fake.size();
    }
    search = 0;
    while ((search = text.find(fake, search)) != std::string::npos) {
        search += fake.size();
        if (search == text.size() || text[search] == '<')
            continue;
        int32_t offset = static_cast<int32_t>(search);
        UChar32 cp;
        U8_NEXT(text.data(), offset, static_cast<int32_t>(text.size()), cp);
        if (!u_isUWhiteSpace(cp) && !(cp >= 0x1c && cp <= 0x1f)) {
            text.insert(search, " ");
            ++search;
        }
    }
    auto ordinary = [&](std::string chunk) {
        std::size_t offset = 0;
        while ((offset = chunk.find(' ', offset)) != std::string::npos) {
            chunk.replace(offset, 1, "▁");
            offset += 3;
        }
        std::vector<int> values;
        if (!processor_->Encode(chunk, &values).ok())
            throw std::invalid_argument("idefics2 tokenization failed");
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
        if (id < 0 || id > 32002)
            throw std::invalid_argument("idefics2 token outside vocabulary");
        if (id > 2 && id < 32000)
            ordinary.push_back(id);
    }
    std::string text;
    if (!processor_->Decode(ordinary, &text).ok())
        throw std::runtime_error("idefics2 decoding failed");
    if (!text.empty() && text.front() == ' ')
        text.erase(0, 1);
    return text;
}
} // namespace trtmc::idefics2
