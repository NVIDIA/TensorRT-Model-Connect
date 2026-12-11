/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/pe_audio_video/runtime/tokenizer.h"

#include <limits>
#include <stdexcept>
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <unicode/utf8.h>

namespace trtmc::pe_audio_video {
namespace {
std::uint64_t pair_key(std::int32_t a, std::int32_t b) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32) |
           static_cast<std::uint32_t>(b);
}
} // namespace
Tokenizer::Tokenizer(const nlohmann::json& description) {
    const auto& model = description.at("model");
    if (model.at("type") != "BPE" || !model.at("unk_token").is_null() ||
        model.at("byte_fallback").get<bool>() || model.at("ignore_merges").get<bool>() ||
        description.at("normalizer").at("type") != "NFC")
        throw std::invalid_argument("pe_audio_video unsupported BPE model");
    vocab_ = model.at("vocab").get<decltype(vocab_)>();
    for (const auto& added : description.at("added_tokens")) {
        if (added.at("single_word").get<bool>() || added.at("rstrip").get<bool>())
            throw std::invalid_argument("pe_audio_video unsupported added-token policy");
        const auto id = added.at("id").get<int>();
        const auto content = added.at("content").get<std::string>();
        if (id < 0 || id >= 50368)
            throw std::invalid_argument("pe_audio_video added token outside vocabulary");
        (added.at("normalized").get<bool>() ? normalized_ : added_)[content] = id;
        if (added.at("lstrip").get<bool>())
            left_strip_.insert(content);
    }
    int extra = 0;
    for (int byte = 0; byte < 256; ++byte) {
        const bool direct =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        const int code = direct ? byte : 256 + extra++;
        icu::UnicodeString(static_cast<UChar32>(code)).toUTF8String(symbols_[byte]);
        const auto entry = vocab_.find(symbols_[byte]);
        bytes_[byte] = entry == vocab_.end() ? -1 : entry->second;
    }
    int rank = 0;
    for (const auto& merge : model.at("merges")) {
        std::string a, b;
        if (merge.is_array()) {
            a = merge.at(0);
            b = merge.at(1);
        } else {
            const auto value = merge.get<std::string>();
            const auto i = value.find(' ');
            a = value.substr(0, i);
            b = value.substr(i + 1);
        }
        merges_.emplace(pair_key(vocab_.at(a), vocab_.at(b)),
                        std::make_pair(rank++, vocab_.at(a + b)));
    }
    const auto& pre = description.at("pre_tokenizer");
    if (pre.at("type") != "ByteLevel" || pre.at("add_prefix_space").get<bool>() ||
        !pre.at("use_regex").get<bool>())
        throw std::invalid_argument("pe_audio_video requires its published byte-level splitter");
    UErrorCode status = U_ZERO_ERROR;
    pattern_.reset(icu::RegexPattern::compile(
        icu::UnicodeString::fromUTF8(
            R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)"),
        0, status));
    if (U_FAILURE(status) || !pattern_)
        throw std::invalid_argument("pe_audio_video invalid tokenizer regex");
}

std::vector<std::int32_t> Tokenizer::encode(const std::string& text) const {
    if (text.size() > 16384)
        throw std::invalid_argument("pe_audio_video text exceeds the supported profile");
    int32_t cursor = 0;
    while (cursor < static_cast<int32_t>(text.size())) {
        UChar32 cp;
        U8_NEXT(text.data(), cursor, static_cast<int32_t>(text.size()), cp);
        if (cp < 0)
            throw std::invalid_argument("pe_audio_video requires valid UTF-8 text");
    }
    std::vector<std::int32_t> result{50281};
    auto bpe = [&](const std::string& chunk) {
        UErrorCode status = U_ZERO_ERROR;
        const auto input = icu::UnicodeString::fromUTF8(chunk);
        std::unique_ptr<icu::RegexMatcher> matcher(pattern_->matcher(input, status));
        if (U_FAILURE(status))
            throw std::runtime_error("pe_audio_video tokenizer regex failed");
        while (matcher->find(status)) {
            std::string raw;
            matcher->group(status).toUTF8String(raw);
            std::vector<std::int32_t> ids;
            for (unsigned char byte : raw) {
                if (bytes_[byte] < 0)
                    throw std::invalid_argument("pe_audio_video text contains an unsupported byte");
                ids.push_back(bytes_[byte]);
            }
            for (;;) {
                int best = std::numeric_limits<int>::max();
                std::size_t position = ids.size();
                std::int32_t replacement = 0;
                for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
                    const auto found = merges_.find(pair_key(ids[i], ids[i + 1]));
                    if (found != merges_.end() && found->second.first < best) {
                        best = found->second.first;
                        position = i;
                        replacement = found->second.second;
                    }
                }
                if (position == ids.size())
                    break;
                ids[position] = replacement;
                ids.erase(ids.begin() + static_cast<std::ptrdiff_t>(position + 1));
            }
            result.insert(result.end(), ids.begin(), ids.end());
        }
        if (U_FAILURE(status))
            throw std::runtime_error("pe_audio_video tokenizer matching failed");
    };
    auto split = [&](const std::string& value, const std::map<std::string, std::int32_t>& added,
                     auto ordinary) {
        std::size_t offset = 0;
        while (offset < value.size()) {
            std::size_t first = std::string::npos;
            const std::pair<const std::string, std::int32_t>* selected = nullptr;
            for (const auto& token : added) {
                const auto found = value.find(token.first, offset);
                if (found < first ||
                    (found == first && selected && token.first.size() > selected->first.size())) {
                    first = found;
                    selected = &token;
                }
            }
            if (!selected) {
                ordinary(value.substr(offset));
                break;
            }
            std::size_t end = first;
            if (left_strip_.count(selected->first)) {
                auto cursor = static_cast<int32_t>(first);
                while (cursor > static_cast<int32_t>(offset)) {
                    auto previous = cursor;
                    UChar32 cp;
                    U8_PREV(value.data(), static_cast<int32_t>(offset), previous, cp);
                    if (!u_isUWhiteSpace(cp))
                        break;
                    cursor = previous;
                }
                end = static_cast<std::size_t>(cursor);
            }
            ordinary(value.substr(offset, end - offset));
            result.push_back(selected->second);
            offset = first + selected->first.size();
        }
    };
    auto normalize = [&](const std::string& chunk) {
        UErrorCode status = U_ZERO_ERROR;
        const auto* normalizer = icu::Normalizer2::getNFCInstance(status);
        icu::UnicodeString value;
        if (U_FAILURE(status) || !normalizer)
            throw std::runtime_error("pe_audio_video NFC unavailable");
        normalizer->normalize(icu::UnicodeString::fromUTF8(chunk), value, status);
        if (U_FAILURE(status))
            throw std::runtime_error("pe_audio_video NFC failed");
        std::string raw;
        value.toUTF8String(raw);
        split(raw, normalized_, bpe);
    };
    split(text, added_, normalize);
    result.push_back(50282);
    return result;
}
} // namespace trtmc::pe_audio_video
