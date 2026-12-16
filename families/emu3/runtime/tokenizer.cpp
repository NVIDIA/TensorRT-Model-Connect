/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/emu3/runtime/tokenizer.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unicode/utf8.h>

namespace trtmc::emu3 {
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
        !description.at("normalizer").is_null())
        throw std::invalid_argument("emu3 unsupported BPE model");
    vocab_ = model.at("vocab").get<decltype(vocab_)>();
    pieces_.resize(184622);
    special_.resize(184622);
    added_id_.resize(184622);
    for (const auto& [piece, id] : vocab_) {
        if (piece.empty())
            throw std::invalid_argument("emu3 empty BPE piece");
        pieces_.at(id) = piece;
        max_piece_bytes_ = std::max(max_piece_bytes_, piece.size());
    }
    for (const auto& added : description.at("added_tokens")) {
        if (added.at("single_word").get<bool>() || added.at("normalized").get<bool>() ||
            added.at("lstrip").get<bool>() || added.at("rstrip").get<bool>())
            throw std::invalid_argument("emu3 unsupported added-token policy");
        const auto id = added.at("id").get<int>();
        const auto content = added.at("content").get<std::string>();
        if (content.empty() || !added_.emplace(content, id).second)
            throw std::invalid_argument("emu3 invalid added token");
        max_piece_bytes_ = std::max(max_piece_bytes_, content.size());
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
    const auto& pre = description.at("pre_tokenizer");
    if (pre.at("type") != "ByteLevel" || pre.at("add_prefix_space").get<bool>() ||
        !pre.at("use_regex").get<bool>())
        throw std::invalid_argument("emu3 unsupported pre-tokenizer");
    UErrorCode status = U_ZERO_ERROR;
    pattern_.reset(icu::RegexPattern::compile(
        icu::UnicodeString::fromUTF8(
            R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)"),
        0, status));
    if (U_FAILURE(status) || !pattern_)
        throw std::invalid_argument("emu3 invalid tokenizer regex");
}

std::vector<std::int32_t> Tokenizer::encode(const std::string& text) const {
    int32_t byte_offset = 0;
    while (byte_offset < static_cast<int32_t>(text.size())) {
        UChar32 cp;
        U8_NEXT(text.data(), byte_offset, static_cast<int32_t>(text.size()), cp);
        if (cp < 0)
            throw std::invalid_argument("emu3 text must be valid UTF-8");
    }
    std::vector<std::int32_t> result;
    auto ordinary = [&](const std::string& chunk) {
        UErrorCode status = U_ZERO_ERROR;
        const auto input = icu::UnicodeString::fromUTF8(chunk);
        std::unique_ptr<icu::RegexMatcher> matcher(pattern_->matcher(input, status));
        if (U_FAILURE(status))
            throw std::runtime_error("emu3 tokenizer regex failed");
        while (matcher->find(status)) {
            std::string raw;
            matcher->group(status).toUTF8String(raw);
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
        }
        if (U_FAILURE(status))
            throw std::runtime_error("emu3 tokenizer matching failed");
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

std::vector<std::int32_t> Tokenizer::encode_prompt(std::string_view prompt) const {
    // Only 320 text slots remain after inserting the image block. The encoded UTF-8
    // spelling of a byte-level BPE piece is at least as long as the input bytes it covers.
    if (prompt.size() > static_cast<std::size_t>(INT32_MAX - 128) ||
        (!prompt.empty() && (prompt.size() - 1) / 320 >= max_piece_bytes_))
        throw std::invalid_argument("emu3 user text exceeds its token profile");
    auto result = encode("<|extra_203|>USER: <|image start|>64*64<|image token|>");
    result.insert(result.end(), 4160, added_.at("<image>"));
    const auto suffix = encode("<|extra_201|><|image end|>" + std::string(prompt) + " ASSISTANT:");
    result.insert(result.end(), suffix.begin(), suffix.end());
    return result;
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::string bytes;
    for (const auto id : ids) {
        if (id < 0 || id >= static_cast<int>(pieces_.size()))
            throw std::invalid_argument("emu3 invalid generated token");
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
                throw std::runtime_error("emu3 invalid byte-level vocabulary piece");
            bytes.push_back(static_cast<char>(found->second));
        }
    }
    std::string result;
    icu::UnicodeString::fromUTF8(bytes).toUTF8String(result);
    return result;
}
} // namespace trtmc::emu3
