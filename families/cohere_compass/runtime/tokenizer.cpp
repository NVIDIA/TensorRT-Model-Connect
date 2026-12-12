/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "tokenizer.h"

#include "unique_json.h"

#include <algorithm>
#include <array>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <unicode/regex.h>
#include <unicode/unistr.h>
#include <unicode/utf8.h>
#include <unordered_map>
#include <unordered_set>

namespace trtmc::cohere_compass {
namespace {

std::int32_t unsigned_integer(const nlohmann::json& value, std::int32_t inclusive_max) {
    if (!value.is_number_unsigned() ||
        value.get<std::uint64_t>() > static_cast<std::uint64_t>(inclusive_max))
        throw std::invalid_argument("invalid Cohere Compass tokenizer integer");
    return value.get<std::int32_t>();
}

std::uint64_t pair_key(std::int32_t left, std::int32_t right) {
    return (static_cast<std::uint64_t>(left) << 32) | static_cast<std::uint32_t>(right);
}

std::string utf8(const icu::UnicodeString& text) {
    std::string encoded;
    text.toUTF8String(encoded);
    return encoded;
}

std::string decode_added_bytes(const std::string& text) {
    // The ByteLevel alphabet assigns printable bytes to themselves and gives
    // the remaining bytes consecutive code points starting at U+0100.
    static const auto byte_values = [] {
        std::unordered_map<UChar32, char> values;
        UChar32 escaped = 0x100;
        for (int byte = 0; byte < 256; ++byte) {
            const bool direct =
                (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
            values.emplace(direct ? byte : escaped++, static_cast<char>(byte));
        }
        return values;
    }();
    std::string result;
    const auto size = static_cast<std::int32_t>(text.size());
    for (std::int32_t pos = 0; pos < size;) {
        UChar32 point;
        U8_NEXT(text.data(), pos, size, point);
        const auto it = byte_values.find(point);
        if (it == byte_values.end())
            return text;
        result.push_back(it->second);
    }
    return result;
}

void push(std::vector<std::int32_t>& result, std::size_t limit, std::int32_t id) {
    if (result.size() == limit)
        throw std::invalid_argument("Cohere Compass prefix exceeds its token budget");
    result.push_back(id);
}

template <typename Emit>
void split(const icu::RegexPattern& regex, const icu::UnicodeString& text, Emit emit) {
    UErrorCode error = U_ZERO_ERROR;
    std::unique_ptr<icu::RegexMatcher> matcher(regex.matcher(text, error));
    if (U_FAILURE(error) || !matcher)
        throw std::runtime_error("failed to create Cohere Compass tokenizer matcher");
    matcher->setTimeLimit(2000, error);
    matcher->setStackLimit(1 << 23, error);
    std::int32_t position = 0;
    while (matcher->find(error)) {
        const auto begin = matcher->start(error);
        const auto end = matcher->end(error);
        if (U_FAILURE(error) || end <= begin)
            throw std::invalid_argument("invalid Cohere Compass tokenizer split");
        if (position < begin)
            emit(text.tempSubStringBetween(position, begin));
        emit(text.tempSubStringBetween(begin, end));
        position = end;
    }
    if (U_FAILURE(error))
        throw std::invalid_argument("Cohere Compass tokenizer split failed");
    if (position < text.length())
        emit(text.tempSubString(position));
}

} // namespace

struct Tokenizer::Tables {
    struct Merge {
        std::size_t rank;
        std::int32_t token;
    };

    struct Added {
        std::int32_t id;
        bool special;
    };

    std::array<std::int32_t, 256> bytes;
    std::array<std::unique_ptr<icu::RegexPattern>, 2> patterns;
    std::vector<std::string> decode;
    std::size_t longest_token_bytes{1};
    std::unordered_map<std::string, Added> added;
    std::unordered_set<std::int32_t> special;
    std::unordered_map<std::uint64_t, Merge> merges;

    Tables(std::string_view serialized, std::int32_t vocab) : decode(vocab) {
        if (serialized.size() > (64U << 20))
            throw std::invalid_argument("Cohere Compass tokenizer tables exceed 64 MiB");
        const auto data = parse_unique_json(serialized);
        const auto& raw = data.at("decode");
        if (!raw.is_array() || raw.size() < 256 || raw.size() > decode.size())
            throw std::invalid_argument("invalid Cohere Compass decode table");
        load_bytes(raw, data.at("bytes"));
        load_merges(data.at("merge"), static_cast<std::int32_t>(raw.size()));
        load_added(data.at("added"), vocab, raw.size());
        const auto empty = std::find_if(decode.begin(), decode.end(),
                                        [](const auto& token) { return token.empty(); });
        if (std::any_of(empty, decode.end(), [](const auto& token) { return !token.empty(); }))
            throw std::invalid_argument("Cohere Compass tokenizer IDs must be contiguous");
        decode.erase(empty, decode.end());
        load_patterns(data.at("split"));
        for (const auto& token : decode)
            longest_token_bytes = std::max(longest_token_bytes, token.size());
    }

    void load_bytes(const nlohmann::json& raw, const nlohmann::json& byte_table) {
        for (std::size_t i = 0; i < raw.size(); ++i) {
            if (!raw[i].is_array() || raw[i].size() > 2048)
                throw std::invalid_argument("invalid Cohere Compass token bytes");
            for (const auto& byte : raw[i])
                decode[i].push_back(static_cast<char>(unsigned_integer(byte, 255)));
        }
        if (!byte_table.is_array() || byte_table.size() != bytes.size())
            throw std::invalid_argument("Cohere Compass requires 256 byte encodings");
        for (std::size_t i = 0; i < bytes.size(); ++i) {
            bytes[i] = unsigned_integer(byte_table[i], static_cast<std::int32_t>(raw.size() - 1));
            if (decode[bytes[i]] != std::string(1, static_cast<char>(i)))
                throw std::invalid_argument("invalid Cohere Compass byte round trip");
        }
    }

    void load_merges(const nlohmann::json& raw, std::int32_t base_count) {
        if (!raw.is_array() || raw.size() > static_cast<std::size_t>(base_count))
            throw std::invalid_argument("invalid Cohere Compass merge table size");
        for (const auto& entry : raw) {
            if (!entry.is_array() || entry.size() != 3)
                throw std::invalid_argument("invalid Cohere Compass merge row");
            const auto left = unsigned_integer(entry[0], base_count - 1);
            const auto right = unsigned_integer(entry[1], base_count - 1);
            const auto token = unsigned_integer(entry[2], base_count - 1);
            if (decode[left].empty() || decode[right].empty() ||
                decode[left] + decode[right] != decode[token] ||
                !merges.emplace(pair_key(left, right), Merge{merges.size(), token}).second)
                throw std::invalid_argument("invalid or repeated Cohere Compass merge");
        }
    }

    void load_added(const nlohmann::json& raw, std::int32_t vocab, std::size_t base_size) {
        if (!raw.is_array() || raw.size() > 512)
            throw std::invalid_argument("invalid Cohere Compass added token table");
        std::unordered_set<std::int32_t> ids;
        for (const auto& item : raw) {
            if (!item.is_array() || item.size() != 3 || !item[0].is_string() ||
                !item[2].is_boolean())
                throw std::invalid_argument("invalid Cohere Compass added token entry");
            const auto text = item[0].get<std::string>();
            const auto id = unsigned_integer(item[1], vocab - 1);
            const auto skip = item[2].get<bool>();
            if (text.empty() || text.size() > 512 || !decode[id].empty() ||
                !ids.insert(id).second || !added.emplace(text, Added{id, skip}).second)
                throw std::invalid_argument("repeated or invalid Cohere Compass added token");
            decode[id] = skip ? text : decode_added_bytes(text);
            longest_token_bytes = std::max(longest_token_bytes, text.size());
            if (skip)
                special.insert(id);
        }
        if (std::any_of(decode.begin(), decode.begin() + base_size,
                        [](const auto& text) { return text.empty(); }))
            throw std::invalid_argument("invalid Cohere Compass base vocabulary");
    }

    void load_patterns(const nlohmann::json& raw) {
        if (!raw.is_array() || raw.size() != patterns.size())
            throw std::invalid_argument("Cohere Compass requires two split patterns");
        for (std::size_t i = 0; i < patterns.size(); ++i) {
            const auto pattern = raw[i].get<std::string>();
            if (pattern.empty() || pattern.size() > 1024)
                throw std::invalid_argument("invalid Cohere Compass split pattern");
            UErrorCode error = U_ZERO_ERROR;
            patterns[i].reset(
                icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(pattern), 0, error));
            if (U_FAILURE(error) || !patterns[i])
                throw std::invalid_argument("failed to compile Cohere Compass split pattern");
        }
    }

    void bpe(std::string_view piece, std::vector<std::int32_t>& result, std::size_t limit) const;
    void ordinary(std::string_view text, std::vector<std::int32_t>& result,
                  std::size_t limit) const;
};

void Tokenizer::Tables::bpe(std::string_view piece, std::vector<std::int32_t>& result,
                            std::size_t limit) const {
    struct Symbol {
        std::int32_t token;
        std::size_t before, after, revision{0};
    };
    struct Candidate {
        std::size_t rank, left, right, left_revision, right_revision;
        std::int32_t token;
        bool operator<(const Candidate& other) const {
            return rank != other.rank ? rank > other.rank : left > other.left;
        }
    };

    const auto size = piece.size();
    if (size == 0)
        return;
    if (size > (limit - result.size()) * longest_token_bytes)
        throw std::invalid_argument("Cohere Compass BPE piece exceeds the remaining byte budget");
    std::vector<Symbol> symbols;
    symbols.reserve(size);
    for (std::size_t i = 0; i < size; ++i)
        symbols.push_back(
            {bytes[static_cast<unsigned char>(piece[i])], i == 0 ? size : i - 1, i + 1});
    std::priority_queue<Candidate> queue;
    const auto enqueue = [&](std::size_t left) {
        if (left == size || symbols[left].after == size)
            return;
        const auto right = symbols[left].after;
        const auto found = merges.find(pair_key(symbols[left].token, symbols[right].token));
        if (found != merges.end())
            queue.push({found->second.rank, left, right, symbols[left].revision,
                        symbols[right].revision, found->second.token});
    };
    for (std::size_t i = 0; i < size; ++i)
        enqueue(i);
    while (!queue.empty()) {
        const auto next = queue.top();
        queue.pop();
        auto& left = symbols[next.left];
        auto& right = symbols[next.right];
        if (left.after != next.right || left.revision != next.left_revision ||
            right.revision != next.right_revision)
            continue;
        left.token = next.token;
        left.after = right.after;
        ++left.revision;
        ++right.revision;
        if (left.after != size)
            symbols[left.after].before = next.left;
        enqueue(left.before);
        enqueue(next.left);
    }
    for (std::size_t i = 0; i < size; i = symbols[i].after)
        push(result, limit, symbols[i].token);
}

void Tokenizer::Tables::ordinary(std::string_view text, std::vector<std::int32_t>& result,
                                 std::size_t limit) const {
    const auto input = icu::UnicodeString::fromUTF8(
        icu::StringPiece(text.data(), static_cast<std::int32_t>(text.size())));
    split(*patterns[0], input, [&](const auto& first) {
        split(*patterns[1], first, [&](const auto& second) { bpe(utf8(second), result, limit); });
    });
}

Tokenizer::Tokenizer(std::string_view tables, std::int32_t vocab, std::int32_t bos)
    : tables_(std::make_unique<Tables>(tables, vocab)), bos_(bos) {
    const auto found = tables_->added.find("<BOS_TOKEN>");
    if (found == tables_->added.end() || found->second.id != bos_ || !found->second.special)
        throw std::invalid_argument("Cohere Compass tokenizer BOS does not match the bundle");
}

Tokenizer::~Tokenizer() = default;

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, std::size_t budget) const {
    if (budget > 8192 || text.size() > budget * tables_->longest_token_bytes)
        throw std::invalid_argument("Cohere Compass prompt exceeds its byte budget");
    const auto count = static_cast<std::int32_t>(text.size());
    for (std::int32_t pos = 0; pos < count;) {
        UChar32 code_point;
        U8_NEXT(text.data(), pos, count, code_point);
        if (code_point < 0)
            throw std::invalid_argument("Cohere Compass prompt is not valid UTF-8");
    }
    std::vector<std::int32_t> result;
    push(result, budget, bos_);
    struct Match {
        std::string_view token;
        std::int32_t id;
        std::size_t next;
    };
    std::vector<Match> matches;
    matches.reserve(tables_->added.size());
    for (const auto& [token, info] : tables_->added)
        matches.push_back({token, info.id, text.find(token)});
    std::size_t offset = 0;
    while (offset < text.size()) {
        std::size_t at = std::string_view::npos, length = 0;
        std::int32_t id = 0;
        for (auto& match : matches) {
            if (match.next < offset)
                match.next = text.find(match.token, offset);
            if (match.next < at || (match.next != std::string_view::npos && match.next == at &&
                                    match.token.size() > length)) {
                at = match.next;
                length = match.token.size();
                id = match.id;
            }
        }
        const auto ordinary = at == std::string_view::npos ? text.size() - offset : at - offset;
        tables_->ordinary(text.substr(offset, ordinary), result, budget);
        if (at == std::string_view::npos)
            break;
        push(result, budget, id);
        offset = at + length;
    }
    return result;
}

std::int32_t Tokenizer::vocabulary_size() const noexcept {
    return static_cast<std::int32_t>(tables_->decode.size());
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::string bytes;
    for (const auto id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= tables_->decode.size() ||
            tables_->decode[id].empty())
            throw std::runtime_error("Cohere Compass generated an undefined token ID");
        if (tables_->special.count(id) == 0)
            bytes += tables_->decode[id];
    }
    return utf8(icu::UnicodeString::fromUTF8(bytes));
}

} // namespace trtmc::cohere_compass
