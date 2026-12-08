/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lilt/runtime/tokenizer.h"

#include <algorithm>
#include <limits>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <string>
#include <unicode/uchar.h>
#include <unicode/ustring.h>

namespace trtmc::lilt {
namespace {

constexpr std::array<std::string_view, 5> kSpecial{"<s>", "<pad>", "</s>", "<unk>", "<mask>"};
constexpr size_t kMaxWordBytes = 32768;

uint64_t key(int32_t left, int32_t right) {
    return (static_cast<uint64_t>(left) << 32U) | static_cast<uint32_t>(right);
}

bool direct_byte(int byte) {
    return (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
           (byte >= 174 && byte <= 255);
}

int32_t checked_id(const nlohmann::json& value, int32_t vocab_size) {
    if (!value.is_number_unsigned() || value.get<uint64_t>() >= static_cast<uint64_t>(vocab_size))
        throw std::invalid_argument("Invalid LiLT tokenizer token ID");
    return value.get<int32_t>();
}

void append_token(std::vector<int32_t>& result, int32_t id, size_t limit) {
    if (result.size() == limit)
        throw std::invalid_argument("LiLT words exceed the built sequence length");
    result.push_back(id);
}

icu::UnicodeString strict_utf8(std::string_view text) {
    UErrorCode status = U_ZERO_ERROR;
    int32_t size = 0;
    std::vector<UChar> decoded(text.size() + 1);
    u_strFromUTF8(decoded.data(), static_cast<int32_t>(decoded.size()), &size, text.data(),
                  static_cast<int32_t>(text.size()), &status);
    if (U_FAILURE(status))
        throw std::invalid_argument("LiLT document word is not valid UTF-8");
    return icu::UnicodeString(decoded.data(), size);
}

} // namespace

Tokenizer::Tokenizer(std::string_view source, int32_t vocab_size) : mask_token_id_(vocab_size - 1) {
    using nlohmann::json;
    if (vocab_size < 5 || vocab_size > 50265 || source.empty() || source.size() > 8 * 1024 * 1024)
        throw std::invalid_argument("Invalid LiLT tokenizer size");
    const auto spec = json::parse(source);
    const auto& model = spec.at("model");
    const auto& pre = spec.at("pre_tokenizer");
    const auto& post = spec.at("post_processor");
    if (spec.at("version") != "1.0" || !spec.at("normalizer").is_null() ||
        !spec.at("truncation").is_null() || !spec.at("padding").is_null() ||
        pre.at("type") != "ByteLevel" || pre.at("add_prefix_space") != true ||
        pre.at("use_regex") != true || post.at("type") != "RobertaProcessing" ||
        post.at("add_prefix_space") != true || post.at("cls") != json::array({"<s>", 0}) ||
        post.at("sep") != json::array({"</s>", 2}) || model.at("type") != "BPE" ||
        !model.at("dropout").is_null() || !model.at("unk_token").is_null() ||
        model.at("continuing_subword_prefix") != "" || model.at("end_of_word_suffix") != "" ||
        model.at("fuse_unk") != false ||
        (model.contains("byte_fallback") && model.at("byte_fallback") != false) ||
        (model.contains("ignore_merges") && model.at("ignore_merges") != false))
        throw std::invalid_argument("Unsupported LiLT ByteLevel BPE tokenizer configuration");

    const auto& vocab = model.at("vocab");
    if (!vocab.is_object() || vocab.size() != static_cast<size_t>(vocab_size))
        throw std::invalid_argument("LiLT tokenizer vocabulary size does not match the checkpoint");
    std::vector<bool> seen(vocab_size);
    for (const auto& [token, value] : vocab.items()) {
        const auto id = checked_id(value, vocab_size);
        if (token.empty() || seen[id])
            throw std::invalid_argument("Invalid or duplicate LiLT vocabulary entry");
        seen[id] = true;
    }

    const auto& added = spec.at("added_tokens");
    std::array<bool, kSpecial.size()> added_seen{};
    if (!added.is_array() || added.size() != kSpecial.size())
        throw std::invalid_argument("Unexpected LiLT added tokens");
    for (const auto& token : added) {
        const std::string content = token.at("content");
        const auto found = std::find(kSpecial.begin(), kSpecial.end(), content);
        if (found == kSpecial.end())
            throw std::invalid_argument("Unexpected LiLT special token");
        const size_t special = static_cast<size_t>(found - kSpecial.begin());
        const auto id = special == 4 ? vocab_size - 1 : static_cast<int32_t>(special);
        if (added_seen[special] || checked_id(token.at("id"), vocab_size) != id ||
            checked_id(vocab.at(content), vocab_size) != id || token.at("special") != true ||
            token.at("single_word") != false || token.at("rstrip") != false ||
            token.at("lstrip") != (special == 4))
            throw std::invalid_argument("Invalid LiLT special token");
        added_seen[special] = true;
    }

    int remapped = 256;
    for (int byte = 0; byte < 256; ++byte) {
        std::string token;
        icu::UnicodeString(static_cast<UChar32>(direct_byte(byte) ? byte : remapped++))
            .toUTF8String(token);
        byte_ids_[byte] = checked_id(vocab.at(token), vocab_size);
    }

    const auto& rules = model.at("merges");
    if (!rules.is_array() || rules.size() > static_cast<size_t>(vocab_size))
        throw std::invalid_argument("Invalid LiLT merge rules");
    merges_.reserve(rules.size());
    const bool strings = !rules.empty() && rules.front().is_string();
    for (size_t index = 0; index < rules.size(); ++index) {
        const auto& rule = rules[index];
        std::string left, right;
        if (strings && rule.is_string()) {
            const std::string pair = rule;
            const size_t space = pair.find(' ');
            if (space != std::string::npos) {
                left = pair.substr(0, space);
                right = pair.substr(space + 1);
            }
        } else if (!strings && rule.is_array() && rule.size() == 2) {
            left = rule[0].get<std::string>();
            right = rule[1].get<std::string>();
        }
        if (left.empty() || right.empty() || left.find(' ') != std::string::npos ||
            right.find(' ') != std::string::npos)
            throw std::invalid_argument("Invalid LiLT BPE merge");
        const auto pair =
            key(checked_id(vocab.at(left), vocab_size), checked_id(vocab.at(right), vocab_size));
        const auto merged = checked_id(vocab.at(left + right), vocab_size);
        if (!merges_.emplace(pair, Merge{index, merged}).second)
            throw std::invalid_argument("Duplicate LiLT BPE merge");
    }

    UErrorCode status = U_ZERO_ERROR;
    constexpr auto pattern =
        R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\p{White_Space}\p{L}\p{N}]+|\p{White_Space}+(?!\P{White_Space})|\p{White_Space}+)";
    regex_.reset(icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(pattern), 0, status));
    if (U_FAILURE(status))
        throw std::runtime_error("Could not compile LiLT ByteLevel tokenizer pattern");
}

void Tokenizer::encode_bytes(std::string_view bytes, size_t limit,
                             std::vector<int32_t>& output) const {
    struct Symbol {
        int32_t token;
        size_t previous, next;
        bool alive = true;
    };
    std::vector<Symbol> symbols;
    const size_t end = bytes.size();
    symbols.reserve(end);
    for (size_t i = 0; i < end; ++i)
        symbols.push_back({byte_ids_[static_cast<uint8_t>(bytes[i])], i == 0 ? end : i - 1, i + 1});
    using Candidate = std::pair<size_t, size_t>; // Merge rank, then leftmost index.
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
    const auto offer = [&](size_t left) {
        if (left == end || symbols[left].next == end)
            return;
        const auto match =
            merges_.find(key(symbols[left].token, symbols[symbols[left].next].token));
        if (match != merges_.end())
            queue.emplace(match->second.rank, left);
    };
    for (size_t i = 0; i < end; ++i)
        offer(i);
    while (!queue.empty()) {
        const auto [rank, left] = queue.top();
        queue.pop();
        const size_t right = symbols[left].next;
        if (!symbols[left].alive || right == end)
            continue;
        const auto match = merges_.find(key(symbols[left].token, symbols[right].token));
        if (match == merges_.end() || match->second.rank != rank)
            continue;
        symbols[left].token = match->second.token;
        symbols[left].next = symbols[right].next;
        symbols[right].alive = false;
        if (symbols[left].next != end)
            symbols[symbols[left].next].previous = left;
        offer(symbols[left].previous);
        offer(left);
    }
    for (size_t i = 0; i < end; i = symbols[i].next)
        append_token(output, symbols[i].token, limit);
}

void Tokenizer::encode_text(std::string_view text, size_t limit,
                            std::vector<int32_t>& output) const {
    if (text.empty())
        return;
    auto unicode = strict_utf8(text);
    if (text.front() != ' ')
        unicode.insert(0, static_cast<UChar>(' '));
    UErrorCode status = U_ZERO_ERROR;
    std::unique_ptr<icu::RegexMatcher> matcher(regex_->matcher(unicode, status));
    if (U_FAILURE(status))
        throw std::runtime_error("Could not start LiLT ByteLevel tokenization");
    while (matcher->find(status)) {
        std::string bytes;
        matcher->group(status).toUTF8String(bytes);
        if (U_FAILURE(status))
            break;
        encode_bytes(bytes, limit, output);
    }
    if (U_FAILURE(status))
        throw std::runtime_error("LiLT ByteLevel tokenization failed");
}

std::vector<int32_t> Tokenizer::encode_word(std::string_view word, size_t limit) const {
    if (word.empty() || word.size() > kMaxWordBytes)
        throw std::invalid_argument("Invalid LiLT document word length");
    std::vector<int32_t> result;
    while (!word.empty()) {
        size_t start = word.size();
        size_t special = kSpecial.size();
        for (size_t i = 0; i < kSpecial.size(); ++i) {
            const auto next = word.find(kSpecial[i]);
            if (next < start) {
                start = next;
                special = i;
            }
        }
        auto ordinary = word.substr(0, start);
        if (special == 4 && !ordinary.empty()) {
            auto unicode = strict_utf8(ordinary);
            int32_t end = unicode.length();
            while (end > 0 && u_isUWhiteSpace(unicode.char32At(end - 1)))
                --end;
            std::string trimmed;
            unicode.tempSubStringBetween(0, end).toUTF8String(trimmed);
            encode_text(trimmed, limit, result);
        } else {
            encode_text(ordinary, limit, result);
        }
        if (special == kSpecial.size())
            break;
        if (special == 4) {
            // The only supported vocabulary places the mask token last.
            append_token(result, mask_token_id_, limit);
        } else {
            append_token(result, static_cast<int32_t>(special), limit);
        }
        word.remove_prefix(start + kSpecial[special].size());
    }
    return result;
}

} // namespace trtmc::lilt
