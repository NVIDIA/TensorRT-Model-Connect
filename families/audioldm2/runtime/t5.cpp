/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/audioldm2/runtime/t5.h"

#include <stdexcept>
namespace trtmc::audioldm2 {
T5Tokenizer::T5Tokenizer(const std::string& data, const nlohmann::json& description)
    : processor_(std::make_unique<sentencepiece::SentencePieceProcessor>()) {
    if (!processor_->LoadFromSerializedProto(data).ok() || processor_->unk_id() != 2 ||
        processor_->GetPieceSize() != 32100)
        throw std::invalid_argument("audioldm2 requires the published T5 Unigram model");
    for (const auto& token : description.at("added_tokens")) {
        if (token.at("single_word").get<bool>() || token.at("lstrip").get<bool>() ||
            token.at("rstrip").get<bool>())
            throw std::invalid_argument("audioldm2 unsupported T5 added-token policy");
        const int id = token.at("id");
        if (id < 0 || id >= 32128)
            throw std::invalid_argument("audioldm2 T5 added token outside vocabulary");
        added_[token.at("content").get<std::string>()] = id;
    }
}
std::vector<std::int32_t> T5Tokenizer::encode(const std::string& text) const {
    std::vector<std::int32_t> result;
    auto ordinary = [&](const std::string& chunk) {
        std::vector<int> ids;
        if (!processor_->Encode(chunk, &ids).ok())
            throw std::invalid_argument("audioldm2 T5 tokenization failed");
        result.insert(result.end(), ids.begin(), ids.end());
    };
    std::size_t offset = 0;
    while (offset < text.size()) {
        std::size_t first = std::string::npos;
        const std::pair<const std::string, std::int32_t>* selected = nullptr;
        for (const auto& token : added_) {
            const auto found = text.find(token.first, offset);
            if (found < first ||
                (found == first && selected && token.first.size() > selected->first.size())) {
                first = found;
                selected = &token;
            }
        }
        if (!selected) {
            ordinary(text.substr(offset));
            break;
        }
        ordinary(text.substr(offset, first - offset));
        result.push_back(selected->second);
        offset = first + selected->first.size();
    }
    result.push_back(1);
    return result;
}
} // namespace trtmc::audioldm2
