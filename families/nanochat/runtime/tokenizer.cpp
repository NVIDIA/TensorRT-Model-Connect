/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/nanochat/runtime/tokenizer.h"

#include <algorithm>
#include <array>
#include <functional>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unicode/ustring.h>
#include <unicode/utf8.h>
#include <unordered_set>

namespace trtmc::nanochat {
namespace {

using namespace std::literals;

constexpr std::array kSpecials{
    "<|bos|>"sv,           "<|user_start|>"sv,   "<|user_end|>"sv,   "<|assistant_start|>"sv,
    "<|assistant_end|>"sv, "<|python_start|>"sv, "<|python_end|>"sv, "<|output_start|>"sv,
    "<|output_end|>"sv,
};

int nibble(char value) {
    if (value >= '0' && value <= '9')
        return value - '0';
    if (value >= 'a' && value <= 'f')
        return value - 'a' + 10;
    throw std::runtime_error("NanoChat byte token must use lowercase hexadecimal");
}

std::string byte_piece(const nlohmann::json& value) {
    const auto& encoded = value.get_ref<const std::string&>();
    if (encoded.empty() || encoded.size() % 2 || encoded.size() > 510)
        throw std::runtime_error("NanoChat byte token length is invalid");
    std::string decoded;
    decoded.reserve(encoded.size() / 2);
    for (std::size_t i = 0; i < encoded.size(); i += 2)
        decoded.push_back(static_cast<char>(16 * nibble(encoded[i]) + nibble(encoded[i + 1])));
    return decoded;
}

void require_utf8(std::string_view text) {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    const auto length = static_cast<int32_t>(text.size());
    for (int32_t index = 0; index < length;) {
        UChar32 value;
        U8_NEXT(bytes, index, length, value);
        if (value < 0)
            throw std::invalid_argument("NanoChat text must be valid UTF-8");
    }
}

} // namespace

Tokenizer::Tokenizer(std::string_view json) {
    if (json.size() > 2 * 1024 * 1024 || json.find('\0') != std::string_view::npos)
        throw std::runtime_error("NanoChat tokenizer JSON has an invalid size or contains NUL");
    std::unordered_set<std::string> keys;
    const auto parsed = nlohmann::json::parse(
        json.begin(), json.end(),
        [&](int, nlohmann::json::parse_event_t event, nlohmann::json& value) {
            if (event == nlohmann::json::parse_event_t::key &&
                !keys.insert(value.get<std::string>()).second)
                throw std::runtime_error("NanoChat tokenizer JSON repeats a key");
            return true;
        });
    const auto& normal = parsed.at("bytes_by_id");
    const auto& special = parsed.at("specials_by_id");
    if (parsed.size() != 3 || !normal.is_array() || normal.size() != kBosToken ||
        !special.is_array() || special.size() != kSpecials.size())
        throw std::runtime_error("NanoChat tokenizer vocabulary is invalid");
    pieces_.reserve(kVocabSize);
    ranks_.reserve(kBosToken);
    for (const auto& entry : normal) {
        auto bytes = byte_piece(entry);
        const auto id = static_cast<std::int32_t>(pieces_.size());
        if (id < 256 && (bytes.size() != 1 || static_cast<std::uint8_t>(bytes[0]) != id))
            throw std::runtime_error("NanoChat tokenizer singleton ranks are invalid");
        if (!ranks_.emplace(bytes, id).second)
            throw std::runtime_error("NanoChat tokenizer repeats a byte piece");
        longest_ = std::max(longest_, bytes.size());
        pieces_.push_back(std::move(bytes));
    }
    for (std::size_t i = 0; i < kSpecials.size(); ++i) {
        if (special[i].get_ref<const std::string&>() != kSpecials[i])
            throw std::runtime_error("NanoChat tokenizer special token ID is invalid");
        pieces_.emplace_back(kSpecials[i]);
    }
    const auto& pattern = parsed.at("pattern").get_ref<const std::string&>();
    if (pattern.empty() || pattern.size() > 256)
        throw std::runtime_error("NanoChat tokenizer has an invalid split pattern");
    std::string icu_pattern = pattern;
    for (const auto& [source, replacement] :
         {std::pair{"\\s"sv, "\\p{White_Space}"sv}, std::pair{"\\S"sv, "\\P{White_Space}"sv}}) {
        std::size_t pos = 0;
        while ((pos = icu_pattern.find(source, pos)) != std::string::npos) {
            icu_pattern.replace(pos, source.size(), replacement);
            pos += replacement.size();
        }
    }
    UErrorCode status = U_ZERO_ERROR;
    pattern_.reset(
        icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(icu_pattern), 0, status));
    if (U_FAILURE(status) || !pattern_)
        throw std::runtime_error("NanoChat tokenizer split pattern did not compile");
}

void Tokenizer::merge(std::string_view piece, std::vector<std::int32_t>& ids,
                      std::size_t limit) const {
    if (const auto whole = ranks_.find(std::string(piece)); whole != ranks_.end()) {
        if (ids.size() >= limit)
            throw std::invalid_argument("NanoChat prompt exceeds the token budget");
        ids.push_back(whole->second);
        return;
    }
    struct Node {
        std::size_t end, next, prev;
    };
    const auto sentinel = piece.size();
    std::vector<Node> nodes;
    nodes.reserve(sentinel);
    for (std::size_t i = 0; i < sentinel; ++i)
        nodes.push_back({i + 1, i + 1, i == 0 ? sentinel : i - 1});

    using Pair = std::tuple<std::int32_t, std::size_t, std::size_t, std::size_t>;
    std::priority_queue<Pair, std::vector<Pair>, std::greater<>> queue;
    const auto enqueue = [&](std::size_t left) {
        if (left == sentinel || nodes[left].next == sentinel)
            return;
        const auto middle = nodes[left].next;
        const auto end = nodes[middle].end;
        if (end - left > longest_)
            return;
        const auto rank = ranks_.find(std::string(piece.substr(left, end - left)));
        if (rank != ranks_.end())
            queue.emplace(rank->second, left, middle, end);
    };
    for (std::size_t i = 0; i < sentinel; ++i)
        enqueue(i);
    while (!queue.empty()) {
        const auto [rank, left, right, end] = queue.top();
        (void)rank;
        queue.pop();
        if (nodes[left].end == 0 || nodes[left].next != right || nodes[right].end != end)
            continue;
        nodes[left].end = end;
        nodes[left].next = nodes[right].next;
        if (nodes[left].next != sentinel)
            nodes[nodes[left].next].prev = left;
        nodes[right].end = 0;
        enqueue(nodes[left].prev);
        enqueue(left);
    }
    for (std::size_t offset = 0; offset != sentinel; offset = nodes[offset].next) {
        if (ids.size() >= limit)
            throw std::invalid_argument("NanoChat prompt exceeds the token budget");
        ids.push_back(ranks_.at(std::string(piece.substr(offset, nodes[offset].end - offset))));
    }
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, std::size_t limit) const {
    if (limit == 0 || limit > 1024 || text.size() > longest_ * (limit - 1))
        throw std::invalid_argument("NanoChat prompt exceeds the token budget");
    require_utf8(text);
    std::vector<std::int32_t> ids{kBosToken};
    const auto input = icu::UnicodeString::fromUTF8(
        icu::StringPiece(text.data(), static_cast<int32_t>(text.size())));
    UErrorCode status = U_ZERO_ERROR;
    std::unique_ptr<icu::RegexMatcher> matcher(pattern_->matcher(input, status));
    if (U_FAILURE(status) || !matcher)
        throw std::runtime_error("NanoChat tokenizer could not create a regex matcher");
    matcher->setTimeLimit(1000, status);
    int32_t offset = 0;
    while (matcher->find(status)) {
        const auto start = matcher->start(status);
        const auto end = matcher->end(status);
        if (U_FAILURE(status) || start != offset || end <= start)
            throw std::runtime_error("NanoChat tokenizer split did not partition the input");
        std::string piece;
        input.tempSubStringBetween(start, end).toUTF8String(piece);
        merge(piece, ids, limit);
        offset = end;
    }
    if (U_FAILURE(status) || offset != input.length())
        throw std::runtime_error("NanoChat tokenizer split did not consume the input");
    return ids;
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::string joined;
    for (const auto id : ids) {
        if (id < 0 || id >= kVocabSize)
            throw std::invalid_argument("NanoChat token ID is outside the vocabulary");
        if (id != kBosToken)
            joined += pieces_[static_cast<std::size_t>(id)];
    }
    if (joined.empty())
        return {};
    UErrorCode status = U_ZERO_ERROR;
    std::vector<UChar> chars(joined.size());
    int32_t length = 0;
    u_strFromUTF8WithSub(chars.data(), static_cast<int32_t>(chars.size()), &length, joined.data(),
                         static_cast<int32_t>(joined.size()), 0xfffd, nullptr, &status);
    if (U_FAILURE(status))
        throw std::runtime_error("NanoChat token bytes could not be decoded");
    joined.clear();
    return icu::UnicodeString(chars.data(), length).toUTF8String(joined);
}

} // namespace trtmc::nanochat
