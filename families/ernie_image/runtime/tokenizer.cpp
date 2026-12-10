/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/ernie_image/runtime/tokenizer.h"

#include <limits>
#include <memory>
#include <stdexcept>
#include <unicode/regex.h>
#include <unicode/unistr.h>

namespace trtmc::ernie_image {
Tokenizer::Tokenizer(const nlohmann::json& description) {
    const auto& model = description.at("model");
    if (model.at("type") != "BPE" || !model.at("unk_token").is_null() ||
        model.value("fuse_unk", true) || model.value("byte_fallback", true) ||
        model.value("ignore_merges", true) || !description.at("normalizer").is_null())
        throw std::invalid_argument("ernie_image unsupported tokenizer model");
    const auto vocab = model.at("vocab").get<std::map<std::string, std::int32_t>>();
    if (vocab.at("<|endoftext|>") != 0 ||
        description.at("pre_tokenizer").at("type") != "ByteLevel" ||
        description.at("pre_tokenizer").value("add_prefix_space", true))
        throw std::invalid_argument("ernie_image unsupported byte-level tokenizer");
    int extra = 0;
    for (int byte = 0; byte < 256; ++byte) {
        const bool direct =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        const int code = direct ? byte : 256 + extra++;
        std::string symbol;
        icu::UnicodeString(static_cast<UChar32>(code)).toUTF8String(symbol);
        const auto found = vocab.find(symbol);
        bytes_[byte] = found == vocab.end() ? -1 : found->second;
    }
    int rank = 0;
    for (const auto& merge : model.at("merges")) {
        std::string first, second;
        if (merge.is_array()) {
            first = merge.at(0);
            second = merge.at(1);
        } else {
            const auto value = merge.get<std::string>();
            const auto split = value.find(' ');
            first = value.substr(0, split);
            second = value.substr(split + 1);
        }
        merges_.emplace(std::make_pair(vocab.at(first), vocab.at(second)),
                        std::make_pair(rank++, vocab.at(first + second)));
    }
}

std::vector<std::int32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<std::int32_t> result;
    UErrorCode compile_status = U_ZERO_ERROR;
    std::unique_ptr<icu::RegexPattern> pattern(icu::RegexPattern::compile(
        icu::UnicodeString::fromUTF8(
            R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)"),
        0, compile_status));
    if (U_FAILURE(compile_status) || !pattern)
        throw std::runtime_error("ernie_image tokenizer regex failed");
    auto ordinary = [&](const std::string& chunk) {
        if (chunk.empty())
            return;
        UErrorCode status = U_ZERO_ERROR;
        const auto input = icu::UnicodeString::fromUTF8(chunk);
        std::unique_ptr<icu::RegexMatcher> matcher(pattern->matcher(input, status));
        if (U_FAILURE(status))
            throw std::runtime_error("ernie_image tokenizer regex failed");
        while (matcher->find(status)) {
            std::string piece;
            matcher->group(status).toUTF8String(piece);
            std::vector<std::int32_t> ids;
            for (unsigned char byte : piece)
                if (bytes_[byte] >= 0)
                    ids.push_back(bytes_[byte]);
            for (;;) {
                int best = std::numeric_limits<int>::max();
                std::size_t position = ids.size();
                std::int32_t replacement = 0;
                for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
                    const auto found = merges_.find({ids[i], ids[i + 1]});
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
            throw std::runtime_error("ernie_image tokenizer matching failed");
    };
    std::size_t offset = 0;
    for (;;) {
        const auto special = text.find("<|endoftext|>", offset);
        ordinary(text.substr(offset, special == std::string::npos ? special : special - offset));
        if (special == std::string::npos)
            break;
        result.push_back(0);
        offset = special + 13;
    }
    // The upstream pipeline inserts tokenizer.bos_token_id for an empty encoding.
    if (result.empty())
        result.push_back(0);
    return result;
}
} // namespace trtmc::ernie_image
