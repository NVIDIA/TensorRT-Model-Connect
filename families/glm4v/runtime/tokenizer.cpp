/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/glm4v/runtime/tokenizer.h"

#include "trtmc/internal/config.h"

#include <functional>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unicode/utf8.h>

namespace trtmc::glm4v {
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
        throw std::invalid_argument("glm4v unsupported BPE model");
    vocab_ = model.at("vocab").get<decltype(vocab_)>();
    pieces_.resize(151552);
    special_.resize(151552);
    added_id_.resize(151552);
    for (const auto& [piece, id] : vocab_)
        pieces_.at(id) = piece;
    for (const auto& added : description.at("added_tokens")) {
        if (added.at("single_word").get<bool>() || added.at("normalized").get<bool>() ||
            added.at("lstrip").get<bool>() || added.at("rstrip").get<bool>())
            throw std::invalid_argument("glm4v unsupported added-token policy");
        const auto id = added.at("id").get<int>();
        const auto content = added.at("content").get<std::string>();
        if (content.empty())
            throw std::invalid_argument("glm4v added token cannot be empty");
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
    const auto& pre = description.at("pre_tokenizer").at("pretokenizers");
    if (pre.at(0).at("type") != "Split" || pre.at(0).at("behavior") != "Isolated" ||
        pre.at(0).at("invert").get<bool>() || pre.at(1).at("type") != "ByteLevel" ||
        pre.at(1).at("add_prefix_space").get<bool>() || pre.at(1).at("use_regex").get<bool>())
        throw std::invalid_argument("glm4v unsupported pre-tokenizer");
    UErrorCode status = U_ZERO_ERROR;
    pattern_.reset(icu::RegexPattern::compile(
        icu::UnicodeString::fromUTF8(pre.at(0).at("pattern").at("Regex").get<std::string>()), 0,
        status));
    if (U_FAILURE(status) || !pattern_)
        throw std::invalid_argument("glm4v invalid tokenizer regex");
}

std::vector<std::int32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<std::int32_t> result;
    auto ordinary = [&](const std::string& chunk) {
        UErrorCode status = U_ZERO_ERROR;
        const auto input = icu::UnicodeString::fromUTF8(chunk);
        std::unique_ptr<icu::RegexMatcher> matcher(pattern_->matcher(input, status));
        if (U_FAILURE(status))
            throw std::runtime_error("glm4v tokenizer regex failed");
        while (matcher->find(status)) {
            std::string raw, encoded;
            matcher->group(status).toUTF8String(raw);
            for (unsigned char byte : raw)
                encoded += symbols_[byte];
            const auto complete = vocab_.find(encoded);
            if (complete != vocab_.end()) {
                result.push_back(complete->second);
                continue;
            }
            struct Symbol {
                std::int32_t id;
                std::size_t previous;
                std::size_t next;
                bool active = true;
            };
            const auto end = raw.size();
            std::vector<Symbol> symbols;
            symbols.reserve(end);
            for (std::size_t i = 0; i < end; ++i)
                symbols.push_back(
                    {bytes_[static_cast<unsigned char>(raw[i])], i == 0 ? end : i - 1, i + 1});

            // Rank and original left position preserve the tokenizer's merge order.
            using Candidate =
                std::tuple<int, std::size_t, std::size_t, std::int32_t, std::int32_t, std::int32_t>;
            std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> pending;
            const auto add_pair = [&](std::size_t left) {
                if (left == end || symbols[left].next == end)
                    return;
                const auto right = symbols[left].next;
                const auto first = symbols[left].id;
                const auto second = symbols[right].id;
                if (const auto merge = merges_.find(pair_key(first, second));
                    merge != merges_.end())
                    pending.emplace(merge->second.first, left, right, first, second,
                                    merge->second.second);
            };
            for (std::size_t i = 0; i < end; ++i)
                add_pair(i);
            while (!pending.empty()) {
                const auto [rank, left, right, first, second, replacement] = pending.top();
                pending.pop();
                auto& a = symbols[left];
                auto& b = symbols[right];
                if (!a.active || !b.active || a.next != right || a.id != first || b.id != second)
                    continue;
                a.id = replacement;
                a.next = b.next;
                b.active = false;
                if (a.next != end)
                    symbols[a.next].previous = left;
                add_pair(a.previous);
                add_pair(left);
            }
            for (std::size_t i = 0; i < end; i = symbols[i].next)
                result.push_back(symbols[i].id);
        }
        if (U_FAILURE(status))
            throw std::runtime_error("glm4v tokenizer matching failed");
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

std::vector<std::int32_t> Tokenizer::encode_prompt(const std::string& prompt, bool chat,
                                                   const std::string& system) const {
    for (std::string_view part : {std::string_view(prompt), std::string_view(system)}) {
        if (part.find("<|image|>") != std::string_view::npos ||
            part.find("<|video|>") != std::string_view::npos)
            throw internal::ConfigError("glm4v inserts its one-image prefix automatically");
    }
    if (!chat && !system.empty())
        throw internal::ConfigError("glm4v system prompt requires chat templating");
    std::string prepared;
    if (chat) {
        prepared = "[gMASK]<sop>";
        if (!system.empty())
            prepared += "<|system|>\n" + system;
        prepared += "<|user|>\n";
    }
    prepared += "<|begin_of_image|>";
    for (int i = 0; i < 64; ++i)
        prepared += "<|image|>";
    prepared += "<|end_of_image|>" + prompt;
    if (chat)
        prepared += "<|assistant|>\n";
    return encode(prepared);
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::string bytes;
    for (const auto id : ids) {
        if (id < 0 || id >= static_cast<int>(pieces_.size()))
            throw std::invalid_argument("glm4v invalid generated token");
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
                throw std::runtime_error("glm4v invalid byte-level vocabulary piece");
            bytes.push_back(static_cast<char>(found->second));
        }
    }
    std::string result;
    icu::UnicodeString::fromUTF8(bytes).toUTF8String(result);
    return result;
}
} // namespace trtmc::glm4v
