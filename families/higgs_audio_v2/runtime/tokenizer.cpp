/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/higgs_audio_v2/runtime/tokenizer.h"

#include <limits>
#include <stdexcept>
#include <unicode/uchar.h>
#include <unicode/utf8.h>

namespace trtmc::higgs_audio_v2 {
namespace {
std::uint64_t pair_key(std::int32_t a, std::int32_t b) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32) |
           static_cast<std::uint32_t>(b);
}
} // namespace
Tokenizer::Tokenizer(const nlohmann::json& description) {
    const auto& model = description.at("model");
    if (model.at("type") != "BPE" || !model.at("unk_token").is_null() ||
        model.at("byte_fallback").get<bool>() || !model.at("ignore_merges").get<bool>() ||
        !description.at("normalizer").is_null())
        throw std::invalid_argument("higgs_audio_v2 unsupported BPE model");
    vocab_ = model.at("vocab").get<decltype(vocab_)>();
    pieces_.resize(128256);
    special_.resize(128256);
    added_id_.resize(128256);
    for (const auto& [piece, id] : vocab_)
        pieces_.at(id) = piece;
    for (const auto& added : description.at("added_tokens")) {
        if (added.at("single_word").get<bool>() || added.at("normalized").get<bool>() ||
            added.at("lstrip").get<bool>() || added.at("rstrip").get<bool>())
            throw std::invalid_argument("higgs_audio_v2 unsupported added-token policy");
        const auto id = added.at("id").get<int>();
        const auto content = added.at("content").get<std::string>();
        if (content.empty())
            throw std::invalid_argument("higgs_audio_v2 added-token content must not be empty");
        added_[content] = id;
        pieces_.at(id) = content;
        added_id_.at(id) = true;
        special_.at(id) = added.at("special");
    }
    int extra = 0;
    for (int byte = 0; byte < 256; ++byte) {
        const bool direct =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        const int code = direct ? byte : 256 + extra++;
        icu::UnicodeString(static_cast<UChar32>(code)).toUTF8String(symbols_[byte]);
        bytes_[byte] = vocab_.at(symbols_[byte]);
        inverse_[code] = static_cast<unsigned char>(byte);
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
    const auto& sequence = description.at("pre_tokenizer");
    const auto& pre = sequence.at("pretokenizers");
    if (sequence.at("type") != "Sequence" || !pre.is_array() || pre.size() != 2 ||
        pre.at(0).at("type") != "Split" || pre.at(0).at("behavior") != "Isolated" ||
        pre.at(0).at("invert").get<bool>() || pre.at(1).at("type") != "ByteLevel" ||
        pre.at(1).at("add_prefix_space").get<bool>() || pre.at(1).at("use_regex").get<bool>())
        throw std::invalid_argument("higgs_audio_v2 unsupported pre-tokenizer");
    UErrorCode status = U_ZERO_ERROR;
    pattern_.reset(icu::RegexPattern::compile(
        icu::UnicodeString::fromUTF8(pre.at(0).at("pattern").at("Regex").get<std::string>()), 0,
        status));
    if (U_FAILURE(status) || !pattern_)
        throw std::invalid_argument("higgs_audio_v2 invalid tokenizer regex");
}

std::vector<std::int32_t> Tokenizer::encode(const std::string& text) const {
    int32_t byte_offset = 0;
    while (byte_offset < static_cast<int32_t>(text.size())) {
        UChar32 cp;
        U8_NEXT(text.data(), byte_offset, static_cast<int32_t>(text.size()), cp);
        if (cp < 0)
            throw std::invalid_argument("higgs_audio_v2 requires valid UTF-8 text");
    }
    std::vector<std::int32_t> result;
    auto ordinary = [&](const std::string& chunk) {
        UErrorCode status = U_ZERO_ERROR;
        const auto input = icu::UnicodeString::fromUTF8(chunk);
        std::unique_ptr<icu::RegexMatcher> matcher(pattern_->matcher(input, status));
        if (U_FAILURE(status) || !matcher)
            throw std::runtime_error("higgs_audio_v2 tokenizer regex failed");
        auto append = [&](std::int32_t first, std::int32_t last) {
            if (first == last)
                return;
            std::string raw;
            input.tempSubStringBetween(first, last).toUTF8String(raw);
            std::string encoded;
            for (unsigned char byte : raw)
                encoded += symbols_[byte];
            if (const auto found = vocab_.find(encoded); found != vocab_.end()) {
                result.push_back(found->second);
                return;
            }
            std::vector<std::int32_t> ids;
            for (unsigned char byte : raw)
                ids.push_back(bytes_[byte]);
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
        };
        std::int32_t cursor = 0;
        while (matcher->find(status)) {
            const auto first = matcher->start(status);
            const auto last = matcher->end(status);
            if (U_FAILURE(status))
                throw std::runtime_error("higgs_audio_v2 tokenizer matching failed");
            append(cursor, first);
            append(first, last);
            cursor = last;
        }
        if (U_FAILURE(status))
            throw std::runtime_error("higgs_audio_v2 tokenizer matching failed");
        append(cursor, input.length());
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
    }
    return result;
}

std::string Tokenizer::trim_utterance(const std::string& prompt) {
    const auto text = icu::UnicodeString::fromUTF8(prompt);
    int32_t first = 0, last = text.length();
    auto whitespace = [](UChar32 cp) { return u_isUWhiteSpace(cp) || (cp >= 28 && cp <= 31); };
    while (first < last && whitespace(text.char32At(first)))
        first += U16_LENGTH(text.char32At(first));
    while (last > first && whitespace(text.char32At(text.moveIndex32(last, -1))))
        last = text.moveIndex32(last, -1);
    std::string trimmed;
    text.tempSubStringBetween(first, last).toUTF8String(trimmed);
    return trimmed;
}

std::vector<std::int32_t> Tokenizer::encode_prompt(const std::string& prompt) const {
    return encode("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                  "Generate audio following "
                  "instruction.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n" +
                  trim_utterance(prompt) +
                  "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n<|audio_out_bos|>");
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::string bytes;
    for (const auto id : ids) {
        if (id < 0 || id >= static_cast<int>(pieces_.size()))
            throw std::invalid_argument("higgs_audio_v2 invalid generated token");
        if (special_[id])
            continue;
        if (added_id_[id]) {
            bytes += pieces_[id];
            continue;
        }
        const auto& piece = pieces_[id];
        int32_t offset = 0;
        while (offset < static_cast<int32_t>(piece.size())) {
            UChar32 cp;
            U8_NEXT(piece.data(), offset, static_cast<int32_t>(piece.size()), cp);
            const auto found = inverse_.find(cp);
            if (found == inverse_.end())
                throw std::runtime_error("higgs_audio_v2 invalid byte-level vocabulary piece");
            bytes.push_back(static_cast<char>(found->second));
        }
    }
    std::string result;
    icu::UnicodeString::fromUTF8(bytes).toUTF8String(result);
    return result;
}
} // namespace trtmc::higgs_audio_v2
