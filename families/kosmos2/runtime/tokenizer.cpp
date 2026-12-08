/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/kosmos2/runtime/tokenizer.h"

#include <algorithm>
#include <stdexcept>
#include <unicode/uchar.h>
#include <unicode/utf8.h>

namespace trtmc::kosmos2 {
namespace {
bool whitespace(UChar32 cp) {
    return u_isUWhiteSpace(cp) || (cp >= 0x1c && cp <= 0x1f);
}
std::string strip_right(std::string value) {
    int32_t end = static_cast<int32_t>(value.size());
    while (end > 0) {
        auto previous = end;
        UChar32 cp;
        U8_PREV(value.data(), 0, previous, cp);
        if (cp < 0 || !whitespace(cp))
            break;
        end = previous;
    }
    value.resize(end);
    return value;
}
std::string strip(std::string value) {
    value = strip_right(std::move(value));
    int32_t begin = 0, length = static_cast<int32_t>(value.size());
    while (begin < length) {
        auto next = begin;
        UChar32 cp;
        U8_NEXT(value.data(), next, length, cp);
        if (cp < 0 || !whitespace(cp))
            break;
        begin = next;
    }
    return value.substr(begin);
}
void replace(std::string& text, const std::string& from, const std::string& to) {
    std::size_t start = 0;
    while ((start = text.find(from, start)) != std::string::npos) {
        text.replace(start, from.size(), to);
        start += to.size();
    }
}
} // namespace

Tokenizer::Tokenizer(const std::string& normalizer, const std::string& encoder,
                     const nlohmann::json& description, int capacity, int latent_queries)
    : normalizer_(std::make_unique<sentencepiece::SentencePieceProcessor>()),
      encoder_(std::make_unique<sentencepiece::SentencePieceProcessor>()), capacity_(capacity),
      latent_(latent_queries) {
    if (!normalizer_->LoadFromSerializedProto(normalizer).ok() ||
        !encoder_->LoadFromSerializedProto(encoder).ok())
        throw std::invalid_argument("kosmos2 invalid tokenizer model data");
    if (encoder_->GetPieceSize() != 64000 || description.at("model").at("type") != "Unigram" ||
        description.at("pre_tokenizer").at("type") != "Metaspace")
        throw std::invalid_argument("kosmos2 requires its published unigram tokenizer");
    vocabulary_.resize(65037);
    special_.resize(65037);
    const auto& vocab = description.at("model").at("vocab");
    for (std::size_t i = 0; i < vocab.size(); ++i)
        vocabulary_.at(i) = vocab[i][0].get<std::string>();
    for (const auto& item : description.at("added_tokens")) {
        Added value{item.at("content"), item.at("id"),     item.at("normalized"),
                    item.at("special"), item.at("lstrip"), item.at("rstrip")};
        if (item.at("single_word").get<bool>() || value.rstrip)
            throw std::invalid_argument("kosmos2 unsupported added-token boundary policy");
        vocabulary_.at(value.id) = value.text;
        special_.at(value.id) = value.special;
        added_.push_back(std::move(value));
    }
    if (capacity_ < latent_ + 3 || latent_ <= 0 || vocabulary_[64003] != "<image>" ||
        vocabulary_[64004] != "</image>")
        throw std::invalid_argument("kosmos2 invalid image-prefix tokenizer geometry");
}

void Tokenizer::pieces(const std::string& text, std::vector<std::int32_t>& output) const {
    std::string metaspace = text;
    if (metaspace.empty())
        return;
    replace(metaspace, " ", "▁");
    if (metaspace.rfind("▁", 0) != 0)
        metaspace.insert(0, "▁");
    std::vector<int> ids;
    const auto status = encoder_->Encode(metaspace, &ids);
    if (!status.ok())
        throw std::invalid_argument("kosmos2 could not encode prompt");
    for (int id : ids)
        output.push_back(id == 0 ? 3 : id + 1);
    if (output.size() > static_cast<std::size_t>(capacity_))
        throw std::invalid_argument("kosmos2 prompt exceeds sequence capacity");
}

void Tokenizer::normalized(const std::string& text, std::vector<std::int32_t>& output) const {
    std::string value;
    const auto status = normalizer_->Normalize(text, &value);
    if (!status.ok())
        throw std::invalid_argument("kosmos2 could not normalize prompt");
    std::string collapsed;
    for (char c : value)
        if (c != ' ' || collapsed.empty() || collapsed.back() != ' ')
            collapsed.push_back(c);
    value = std::move(collapsed);
    std::size_t start = 0;
    while (start < value.size()) {
        const Added* selected = nullptr;
        std::size_t offset = std::string::npos;
        for (const auto& token : added_)
            if (token.normalized) {
                const auto found = value.find(token.text, start);
                if (found < offset ||
                    (found == offset && selected && token.text.size() > selected->text.size())) {
                    selected = &token;
                    offset = found;
                }
            }
        if (!selected) {
            pieces(value.substr(start), output);
            break;
        }
        auto segment = value.substr(start, offset - start);
        if (selected->lstrip)
            segment = strip_right(std::move(segment));
        pieces(segment, output);
        output.push_back(selected->id);
        start = offset + selected->text.size();
    }
}

std::vector<std::int32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<std::int32_t> output;
    std::size_t start = 0;
    while (start < text.size()) {
        const Added* selected = nullptr;
        std::size_t offset = std::string::npos;
        for (const auto& token : added_)
            if (!token.normalized) {
                const auto found = text.find(token.text, start);
                if (found < offset ||
                    (found == offset && selected && token.text.size() > selected->text.size())) {
                    selected = &token;
                    offset = found;
                }
            }
        if (!selected) {
            normalized(text.substr(start), output);
            break;
        }
        auto segment = text.substr(start, offset - start);
        if (selected->lstrip)
            segment = strip_right(std::move(segment));
        normalized(segment, output);
        output.push_back(selected->id);
        start = offset + selected->text.size();
    }
    if (output.size() > static_cast<std::size_t>(capacity_))
        throw std::invalid_argument("kosmos2 prompt exceeds sequence capacity");
    return output;
}

std::vector<std::int32_t> Tokenizer::encode_prompt(const std::string& text) const {
    std::string prepared = "<s><image>";
    for (int i = 0; i < latent_; ++i)
        prepared += " <image>";
    prepared += " </image> " + strip(text);
    auto ids = encode(prepared);
    if (ids.size() < static_cast<std::size_t>(latent_ + 3) || ids[0] != 0 || ids[1] != 64003 ||
        ids[latent_ + 2] != 64004)
        throw std::runtime_error("kosmos2 tokenizer did not preserve its image prefix");
    for (int i = 0; i < latent_; ++i) {
        if (ids[i + 2] != 64003)
            throw std::runtime_error("kosmos2 invalid image placeholder IDs");
        ids[i + 2] = i + 4;
    }
    return ids;
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::string result;
    for (auto id : ids) {
        if (id < 0 || id >= static_cast<int>(vocabulary_.size()))
            throw std::invalid_argument("kosmos2 generated token outside its vocabulary");
        if (!special_[id])
            result += vocabulary_[id];
    }
    replace(result, "▁", " ");
    if (!result.empty() && result.front() == ' ')
        result.erase(0, 1);
    for (const auto& value : std::vector<std::pair<std::string, std::string>>{{" .", "."},
                                                                              {" ?", "?"},
                                                                              {" !", "!"},
                                                                              {" ,", ","},
                                                                              {" ' ", "'"},
                                                                              {" n't", "n't"},
                                                                              {" 'm", "'m"},
                                                                              {" 's", "'s"},
                                                                              {" 've", "'ve"},
                                                                              {" 're", "'re"}})
        replace(result, value.first, value.second);
    return result;
}
} // namespace trtmc::kosmos2
