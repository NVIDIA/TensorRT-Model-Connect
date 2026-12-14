/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/omnigen/runtime/tokenizer.h"

#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unicode/uchar.h>
#include <unicode/utf8.h>
#include <unordered_set>

namespace trtmc::omnigen {
namespace {

constexpr int kVocabSize = 32064;
constexpr std::string_view kSpace = "▁";

std::int32_t id(const nlohmann::json& value) {
    if (!value.is_number_unsigned() || value.get<std::uint64_t>() >= kVocabSize)
        throw std::invalid_argument("OmniGen tokenizer ID out of range");
    return value.get<std::int32_t>();
}

std::uint32_t pair_key(std::int32_t a, std::int32_t b) {
    return (static_cast<std::uint32_t>(a) << 16) | static_cast<std::uint32_t>(b);
}

std::size_t space_bytes(std::string_view text) {
    if (text.empty())
        return 0;
    int offset = 0;
    UChar32 cp;
    U8_NEXT(reinterpret_cast<const std::uint8_t*>(text.data()), offset,
            static_cast<int>(text.size()), cp);
    return cp >= 0 && u_isUWhiteSpace(cp) ? static_cast<std::size_t>(offset) : 0;
}

} // namespace

Tokenizer::Tokenizer(std::string_view json) {
    const auto doc = nlohmann::json::parse(json);
    const auto& model = doc.at("model");
    using Json = nlohmann::json;
    const auto normalizer = Json::parse(R"({
        "type": "Sequence", "normalizers": [
            {"type": "Prepend", "prepend": "▁"},
            {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
        ]
    })");
    const auto prefix = Json::parse(R"([
        {"SpecialToken": {"id": "<s>", "type_id": 0}},
        {"Sequence": {"id": "A", "type_id": 0}}
    ])");
    const auto& processor = doc.at("post_processor");
    if (doc.at("normalizer") != normalizer || !doc.at("pre_tokenizer").is_null() ||
        !doc.value("truncation", Json{}).is_null() || !doc.value("padding", Json{}).is_null() ||
        model.at("type") != "BPE" || model.at("unk_token") != "<unk>" ||
        model.at("byte_fallback") != true || model.value("ignore_merges", false) ||
        !model.value("dropout", Json{}).is_null() ||
        !model.value("continuing_subword_prefix", Json{}).is_null() ||
        !model.value("end_of_word_suffix", Json{}).is_null() ||
        processor.at("type") != "TemplateProcessing" || processor.at("single") != prefix ||
        processor.at("special_tokens").at("<s>").at("ids") != Json::array({1}))
        throw std::invalid_argument("OmniGen requires the Llama fast tokenizer layout");
    const auto& vocab = model.at("vocab");
    if (!vocab.is_object() || vocab.size() != 32000)
        throw std::invalid_argument("OmniGen tokenizer requires 32000 base tokens");
    std::array<bool, 32000> seen{};
    for (const auto& [token, value] : vocab.items()) {
        const auto number = static_cast<std::size_t>(id(value));
        if (token.empty() || number >= seen.size() || seen[number])
            throw std::invalid_argument(
                "OmniGen base tokenizer IDs must be unique and below 32000");
        seen[number] = true;
        vocabulary_.emplace(token, number);
    }
    const auto& merges = model.at("merges");
    if (!merges.is_array())
        throw std::invalid_argument("OmniGen tokenizer merges must be an array");
    for (std::size_t rank = 0; rank < merges.size(); ++rank) {
        const auto& rule = merges[rank];
        if (!rule.is_array() || rule.size() != 2 || !rule[0].is_string() || !rule[1].is_string())
            throw std::invalid_argument("OmniGen tokenizer merge must be a string pair");
        const auto left = rule[0].get<std::string>();
        const auto right = rule[1].get<std::string>();
        const auto a = vocabulary_.at(left);
        const auto b = vocabulary_.at(right);
        const auto merged = vocabulary_.at(left + right);
        if (!merges_.emplace(pair_key(a, b), Merge{rank, merged}).second)
            throw std::invalid_argument("duplicate OmniGen tokenizer merge");
    }
    constexpr std::string_view hex = "0123456789ABCDEF";
    for (std::size_t i = 0; i < byte_ids_.size(); ++i) {
        const std::string token{'<', '0', 'x', hex[i / 16], hex[i % 16], '>'};
        byte_ids_[i] = vocabulary_.at(token);
    }
    std::unordered_set<std::int32_t> added_ids;
    std::unordered_set<std::string> added_tokens;
    for (const auto& token : doc.at("added_tokens")) {
        auto content = token.at("content").get<std::string>();
        const auto number = id(token.at("id"));
        const auto base = vocabulary_.find(content);
        const bool base_valid = number < 32000 ? base != vocabulary_.end() && base->second == number
                                               : base == vocabulary_.end();
        if (content.empty() || !base_valid || !added_ids.insert(number).second ||
            !added_tokens.insert(content).second || token.at("normalized") != false ||
            token.at("lstrip") != false || token.at("single_word") != false)
            throw std::invalid_argument("invalid OmniGen added token");
        added_.push_back({std::move(content), number, token.at("rstrip").get<bool>()});
    }
}

const Tokenizer::AddedToken* Tokenizer::find_added(std::string_view text) const {
    const AddedToken* match = nullptr;
    for (const auto& token : added_)
        if ((!match || token.content.size() > match->content.size()) &&
            text.compare(0, token.content.size(), token.content) == 0)
            match = &token;
    return match;
}

void Tokenizer::encode_fragment(std::string_view text, std::vector<std::int32_t>& out) const {
    if (text.empty())
        return;
    std::string normalized(kSpace);
    for (char byte : text) {
        if (byte == ' ')
            normalized += kSpace;
        else
            normalized += byte;
    }
    std::vector<std::int32_t> ids;
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(normalized.data());
    for (int i = 0; i < static_cast<int>(normalized.size());) {
        const auto start = i;
        UChar32 cp;
        U8_NEXT(bytes, i, static_cast<int>(normalized.size()), cp);
        if (cp < 0)
            throw std::invalid_argument("OmniGen command needs valid UTF-8");
        const auto it = vocabulary_.find(normalized.substr(start, i - start));
        if (it != vocabulary_.end())
            ids.push_back(it->second);
        else
            for (int byte = start; byte < i; ++byte)
                ids.push_back(byte_ids_[bytes[byte]]);
    }
    // Prompt length is bounded by the family before the quadratic merge scan.
    for (;;) {
        std::size_t best_rank = std::numeric_limits<std::size_t>::max();
        std::size_t position = 0;
        std::int32_t replacement = 0;
        for (std::size_t i = 1; i < ids.size(); ++i) {
            const auto it = merges_.find(pair_key(ids[i - 1], ids[i]));
            if (it != merges_.end() && it->second.rank < best_rank) {
                best_rank = it->second.rank;
                position = i;
                replacement = it->second.result;
            }
        }
        if (best_rank == std::numeric_limits<std::size_t>::max())
            break;
        ids[position - 1] = replacement;
        ids.erase(ids.begin() + static_cast<std::ptrdiff_t>(position));
    }
    out.insert(out.end(), ids.begin(), ids.end());
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text) const {
    if (text.size() > 4096)
        throw std::invalid_argument("OmniGen tokenizer chunk exceeds 4096 bytes");
    std::vector<std::int32_t> ids{1}; // Llama BOS
    std::size_t start = 0;
    for (std::size_t i = 0; i < text.size();) {
        const auto* token = find_added(text.substr(i));
        if (token == nullptr) {
            ++i;
            continue;
        }
        encode_fragment(text.substr(start, i - start), ids);
        ids.push_back(token->id);
        i += token->content.size();
        if (token->strip_after)
            while (const auto skip = space_bytes(text.substr(i)))
                i += skip;
        start = i;
    }
    encode_fragment(text.substr(start), ids);
    return ids;
}

} // namespace trtmc::omnigen
