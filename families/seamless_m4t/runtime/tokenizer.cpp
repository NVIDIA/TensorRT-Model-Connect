/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/seamless_m4t/runtime/tokenizer.h"

#include "trtmc/internal/config.h"

#include <stdexcept>
#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/uchar.h>
#include <unicode/utf8.h>
namespace trtmc::seamless_m4t {
Tokenizer::Tokenizer(const std::string& model, const nlohmann::json& description)
    : processor_(std::make_unique<sentencepiece::SentencePieceProcessor>()) {
    if (!processor_->LoadFromSerializedProto(model).ok() || processor_->GetPieceSize() != 256000 ||
        description.at("model").at("type") != "BPE" ||
        description.at("pre_tokenizer") != nlohmann::json{{"type", "Metaspace"},
                                                          {"replacement", "▁"},
                                                          {"prepend_scheme", "first"},
                                                          {"split", true}})
        throw std::invalid_argument("seamless_m4t requires its published Metaspace BPE");
    for (const auto& token : description.at("added_tokens")) {
        if (token.at("normalized").get<bool>() || token.at("single_word").get<bool>() ||
            token.at("lstrip").get<bool>() != token.at("rstrip").get<bool>())
            throw std::invalid_argument("seamless_m4t unsupported added-token policy");
        added_[token.at("content").get<std::string>()] = token.at("id").get<std::int32_t>();
        if (token.at("special").get<bool>())
            special_.insert(token.at("id").get<std::int32_t>());
        if (token.at("rstrip").get<bool>())
            stripped_.insert(token.at("id").get<std::int32_t>());
    }
}
std::vector<std::int32_t> Tokenizer::encode(const std::string& text) const {
    int32_t byte = 0;
    while (byte < static_cast<int32_t>(text.size())) {
        UChar32 cp;
        U8_NEXT(text.data(), byte, static_cast<int32_t>(text.size()), cp);
        if (cp < 0)
            throw internal::ConfigError("seamless_m4t requires valid UTF-8 text");
    }
    std::vector<std::int32_t> result;
    bool initial = true;
    auto ordinary = [&](const std::string& raw) {
        UErrorCode status = U_ZERO_ERROR;
        auto value = icu::UnicodeString::fromUTF8(raw);
        value.findAndReplace(icu::UnicodeString("\n"), icu::UnicodeString(" "));
        value.findAndReplace(icu::UnicodeString("\r"), icu::UnicodeString(" "));
        value.findAndReplace(icu::UnicodeString("\t"), icu::UnicodeString(" "));
        const auto* normalizer = icu::Normalizer2::getNFKCInstance(status);
        if (U_FAILURE(status) || !normalizer)
            throw std::runtime_error("seamless_m4t NFKC unavailable");
        icu::UnicodeString normalized;
        normalizer->normalize(value, normalized, status);
        int32_t last = normalized.length();
        while (last && u_isUWhiteSpace(normalized.char32At(normalized.moveIndex32(last, -1))))
            last = normalized.moveIndex32(last, -1);
        normalized.truncate(last);
        for (const auto& replacement : std::vector<std::pair<std::string, std::string>>{
                 {" +▁", "▁"}, {"^▁+$", ""}, {" {2,}", "▁"}}) {
            std::unique_ptr<icu::RegexPattern> pattern(icu::RegexPattern::compile(
                icu::UnicodeString::fromUTF8(replacement.first), 0, status));
            if (U_FAILURE(status) || !pattern)
                throw std::runtime_error("seamless_m4t tokenizer regex failed");
            std::unique_ptr<icu::RegexMatcher> matcher(pattern->matcher(normalized, status));
            normalized =
                matcher->replaceAll(icu::UnicodeString::fromUTF8(replacement.second), status);
        }
        if (U_FAILURE(status))
            throw std::runtime_error("seamless_m4t text normalization failed");
        normalized.findAndReplace(icu::UnicodeString(" "), icu::UnicodeString::fromUTF8("▁"));
        if (initial && !normalized.isEmpty() &&
            !normalized.startsWith(icu::UnicodeString::fromUTF8("▁")))
            normalized.insert(0, icu::UnicodeString::fromUTF8("▁"));
        initial = false;
        std::string prepared;
        normalized.toUTF8String(prepared);
        std::vector<int> ids;
        if (!processor_->Encode(prepared, &ids).ok())
            throw std::runtime_error("seamless_m4t BPE failed");
        for (auto id : ids)
            result.push_back(id + 1);
    };
    std::size_t offset = 0;
    while (offset < text.size()) {
        std::size_t first = std::string::npos;
        const std::pair<const std::string, std::int32_t>* selected = nullptr;
        for (const auto& added : added_) {
            const auto found = text.find(added.first, offset);
            if (found < first ||
                (found == first && selected && added.first.size() > selected->first.size())) {
                first = found;
                selected = &added;
            }
        }
        if (!selected) {
            ordinary(text.substr(offset));
            break;
        }
        ordinary(text.substr(offset, first - offset));
        result.push_back(selected->second);
        offset = first + selected->first.size();
        if (stripped_.count(selected->second)) {
            while (offset < text.size()) {
                int32_t next = static_cast<int32_t>(offset);
                UChar32 cp;
                U8_NEXT(text.data(), next, static_cast<int32_t>(text.size()), cp);
                if (!u_isUWhiteSpace(cp))
                    break;
                offset = static_cast<std::size_t>(next);
            }
        }
    }
    return result;
}
std::vector<std::int32_t> Tokenizer::encode_prompt(const std::string& prompt,
                                                   std::int32_t source) const {
    auto result = encode(prompt);
    result.insert(result.begin(), source);
    result.push_back(3);
    return result;
}
std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::string result;
    for (auto id : ids) {
        if (id < 0 || id >= 256206)
            throw std::invalid_argument("seamless_m4t invalid generated token");
        if (special_.count(id))
            continue;
        if (id < 1 || id > 256000)
            continue;
        result += processor_->IdToPiece(id - 1);
    }
    std::size_t position = 0;
    while ((position = result.find("▁", position)) != std::string::npos) {
        result.replace(position, 3, " ");
        ++position;
    }
    if (!result.empty() && result.front() == ' ')
        result.erase(0, 1);
    return result;
}
} // namespace trtmc::seamless_m4t
