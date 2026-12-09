/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mra/runtime/tokenizer.h"

#include <algorithm>
#include <array>
#include <limits>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unicode/uchar.h>
#include <unicode/unistr.h>
#include <unicode/utf8.h>

namespace trtmc::mra {
namespace {

constexpr std::array<std::pair<std::string_view, std::int32_t>, 5> kSpecials{
    {{"<s>", kBos}, {"<pad>", kPad}, {"</s>", kEos}, {"<unk>", 3}, {"<mask>", kMask}}};

bool literal_byte(unsigned byte) {
    return (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
           (byte >= 174 && byte <= 255);
}

std::uint64_t pair_key(std::int32_t left, std::int32_t right) {
    return (static_cast<std::uint64_t>(left) << 32) | static_cast<std::uint32_t>(right);
}

void append_token(std::vector<std::int32_t>& output, std::int32_t id, std::size_t limit) {
    if (output.size() == limit)
        throw std::invalid_argument("MRA text exceeds the available token window");
    output.push_back(id);
}

void require_valid_utf8(std::string_view text) {
    if (text.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
        throw std::invalid_argument("MRA text exceeds the UTF-8 decoder's size limit");
    const auto size = static_cast<std::int32_t>(text.size());
    std::int32_t offset = 0;
    while (offset < size) {
        UChar32 codepoint;
        U8_NEXT(text.data(), offset, size, codepoint);
        if (codepoint < 0)
            throw std::invalid_argument("MRA expected valid UTF-8");
    }
}

} // namespace

Tokenizer::Tokenizer(std::string_view json_bytes) {
    using Json = nlohmann::json;
    if (json_bytes.find('\0') != std::string_view::npos)
        throw std::runtime_error("MRA tokenizer contains a raw NUL");
    const auto root = Json::parse(json_bytes.begin(), json_bytes.end());
    const auto& model = root.at("model");
    const auto& vocab = model.at("vocab");
    const auto& rules = model.at("merges");
    const auto& pretokenizer = root.at("pre_tokenizer");
    const auto& processor = root.at("post_processor");
    if (root.at("version") != "1.0" || !root.at("padding").is_null() ||
        !root.at("truncation").is_null() || processor.at("type") != "RobertaProcessing" ||
        processor.at("cls") != Json::array({"<s>", kBos}) ||
        processor.at("sep") != Json::array({"</s>", kEos}) ||
        processor.at("add_prefix_space") != false)
        throw std::runtime_error("Invalid MRA RoBERTa tokenizer framing");
    if (model.value("type", "BPE") != "BPE" || !model.at("dropout").is_null() ||
        !model.at("unk_token").is_null() || model.at("continuing_subword_prefix") != "" ||
        model.at("end_of_word_suffix") != "" || model.at("fuse_unk") != false ||
        model.value("ignore_merges", false) || model.value("byte_fallback", false) ||
        pretokenizer.at("type") != "ByteLevel" || pretokenizer.at("add_prefix_space") != false ||
        pretokenizer.value("use_regex", true) != true || !root.at("normalizer").is_null() ||
        !vocab.is_object() || vocab.size() != kVocabulary || !rules.is_array()) {
        throw std::runtime_error("Invalid MRA RoBERTa tokenizer topology");
    }
    std::vector<bool> seen(kVocabulary);
    for (const auto& id : vocab) {
        if (!id.is_number_unsigned() || id.get<std::uint64_t>() >= kVocabulary)
            throw std::runtime_error("Invalid MRA tokenizer ID");
        const auto index = id.get<std::size_t>();
        if (seen[index])
            throw std::runtime_error("Duplicate MRA tokenizer ID");
        seen[index] = true;
    }
    const auto& added = root.at("added_tokens");
    if (!added.is_array() || added.size() != kSpecials.size())
        throw std::runtime_error("Invalid MRA special tokens");
    for (const auto& [content, id] : kSpecials) {
        if (vocab.at(std::string(content)) != id)
            throw std::runtime_error("MRA tokenizer uses unexpected special token IDs");
        const auto matches = std::count_if(added.begin(), added.end(), [&](const auto& token) {
            return token.at("content") == content && token.at("id").is_number_unsigned() &&
                   token.at("id") == id && token.at("special") == true &&
                   token.at("lstrip") == (id == kMask) && token.at("rstrip") == false &&
                   token.at("single_word") == false && token.at("normalized") == true;
        });
        if (matches != 1)
            throw std::runtime_error("Invalid MRA special token definition");
    }
    UChar32 extra = 256;
    for (std::size_t byte = 0; byte < byte_tokens_.size(); ++byte) {
        const auto codepoint = literal_byte(byte) ? static_cast<UChar32>(byte) : extra++;
        std::string symbol;
        icu::UnicodeString(codepoint).toUTF8String(symbol);
        byte_tokens_[byte] = vocab.at(symbol).get<std::int32_t>();
    }

    // roberta-base stores its BPE merges as two symbols separated by ASCII
    // space. The ByteLevel alphabet has no literal ASCII space.
    for (std::size_t rank = 0; rank < rules.size(); ++rank) {
        const auto rule = rules[rank].get<std::string>();
        const auto space = rule.find(' ');
        if (space == std::string::npos || space == 0 || space + 1 == rule.size() ||
            rule.find(' ', space + 1) != std::string::npos) {
            throw std::runtime_error("Invalid MRA tokenizer merge");
        }
        const auto first = rule.substr(0, space);
        const auto second = rule.substr(space + 1);
        const auto combined = first + second;
        const auto key =
            pair_key(vocab.at(first).get<std::int32_t>(), vocab.at(second).get<std::int32_t>());
        if (!merges_.emplace(key, Merge{rank, vocab.at(combined).get<std::int32_t>()}).second)
            throw std::runtime_error("Duplicate MRA tokenizer merge");
        // The UTF-8 length of the encoded symbol bounds its represented byte
        // length from above. That is enough to reject obviously oversized pieces.
        longest_symbol_ = std::max(longest_symbol_, combined.size());
    }

    UErrorCode status = U_ZERO_ERROR;
    const auto pattern = icu::UnicodeString::fromUTF8(
        R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\p{White_Space}\p{L}\p{N}]+|\p{White_Space}+(?!\P{White_Space})|\p{White_Space}+)");
    pretokenizer_.reset(icu::RegexPattern::compile(pattern, 0, status));
    if (U_FAILURE(status) || !pretokenizer_)
        throw std::runtime_error("Could not compile the MRA ByteLevel pretokenizer");
}

void Tokenizer::encode_piece(std::string_view bytes, std::size_t limit,
                             std::vector<std::int32_t>& output) const {
    if (bytes.empty())
        return;
    if ((bytes.size() - 1) / std::max<std::size_t>(longest_symbol_, 1) >= limit - output.size())
        throw std::invalid_argument("MRA text exceeds the available token window");

    struct Symbol {
        std::int32_t id;
        std::size_t previous;
        std::size_t next;
    };
    using Candidate = std::tuple<std::size_t, std::size_t, std::uint64_t>;
    const auto end = bytes.size();
    std::vector<Symbol> symbols;
    symbols.reserve(end);
    for (std::size_t index = 0; index < end; ++index) {
        symbols.push_back({byte_tokens_[static_cast<unsigned char>(bytes[index])],
                           index == 0 ? end : index - 1, index + 1});
    }

    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> queue;
    const auto enqueue = [&](std::size_t left) {
        if (left == end || symbols[left].next == end)
            return;
        const auto key = pair_key(symbols[left].id, symbols[symbols[left].next].id);
        if (const auto merge = merges_.find(key); merge != merges_.end())
            queue.emplace(merge->second.rank, left, key);
    };
    for (std::size_t i = 0; i + 1 < end; ++i)
        enqueue(i);
    while (!queue.empty()) {
        const auto [rank, left, key] = queue.top();
        queue.pop();
        const auto right = symbols[left].next;
        if (right == end || pair_key(symbols[left].id, symbols[right].id) != key)
            continue;
        const auto merge = merges_.at(key);
        if (merge.rank != rank)
            throw std::logic_error("MRA merge rank changed during tokenization");
        const auto following = symbols[right].next;
        symbols[left].id = merge.result;
        symbols[left].next = following;
        symbols[right].next = end;
        if (following != end)
            symbols[following].previous = left;
        enqueue(symbols[left].previous);
        enqueue(left);
    }
    for (std::size_t index = 0; index != end; index = symbols[index].next)
        append_token(output, symbols[index].id, limit);
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, std::size_t limit) const {
    require_valid_utf8(text);
    std::vector<std::int32_t> output;
    const auto encode_segment = [&](std::string_view segment) {
        const auto unicode = icu::UnicodeString::fromUTF8(
            icu::StringPiece(segment.data(), static_cast<std::int32_t>(segment.size())));
        UErrorCode status = U_ZERO_ERROR;
        std::unique_ptr<icu::RegexMatcher> matcher(pretokenizer_->matcher(unicode, status));
        if (U_FAILURE(status) || !matcher)
            throw std::runtime_error("Could not start the MRA ByteLevel pretokenizer");
        while (matcher->find(status)) {
            std::string bytes;
            matcher->group(status).toUTF8String(bytes);
            if (U_FAILURE(status))
                break;
            encode_piece(bytes, limit, output);
        }
        if (U_FAILURE(status))
            throw std::runtime_error("MRA ByteLevel pretokenizer failed");
    };
    std::array<std::size_t, kSpecials.size()> next_occurrences;
    for (std::size_t i = 0; i < next_occurrences.size(); ++i)
        next_occurrences[i] = text.find(kSpecials[i].first);
    std::size_t cursor = 0;
    while (cursor < text.size()) {
        const auto first = std::min_element(next_occurrences.begin(), next_occurrences.end());
        if (*first == std::string_view::npos) {
            encode_segment(text.substr(cursor));
            break;
        }
        const auto position = *first;
        const auto& [special, special_id] = kSpecials[first - next_occurrences.begin()];
        auto prefix = text.substr(cursor, position - cursor);
        if (special_id == kMask) {
            auto end = static_cast<std::int32_t>(prefix.size());
            while (end > 0) {
                auto previous = end;
                UChar32 codepoint;
                U8_PREV(prefix.data(), 0, previous, codepoint);
                if (!u_isUWhiteSpace(codepoint))
                    break;
                end = previous;
            }
            prefix = prefix.substr(0, end);
        }
        encode_segment(prefix);
        append_token(output, special_id, limit);
        cursor = position + special.size();
        for (std::size_t i = 0; i < next_occurrences.size(); ++i) {
            if (next_occurrences[i] < cursor)
                next_occurrences[i] = text.find(kSpecials[i].first, cursor);
        }
    }
    return output;
}

} // namespace trtmc::mra
