/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "tokenizer.h"

#include <array>
#include <functional>
#include <limits>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/unistr.h>
#include <unordered_map>
#include <unordered_set>

namespace trtmc::llava_onevision {
namespace {

constexpr auto kQwenPattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
constexpr auto kIcuQwenPattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\p{White_Space}\p{L}\p{N}]+[\r\n]*|\p{White_Space}*[\r\n]+|\p{White_Space}+(?!\P{White_Space})|\p{White_Space}+)";

std::string utf8(const icu::UnicodeString& text) {
    std::string result;
    text.toUTF8String(result);
    return result;
}

uint64_t id_pair(int32_t left, int32_t right) {
    return (uint64_t(uint32_t(left)) << 32) | uint32_t(right);
}

} // namespace

struct Tokenizer::Impl {
    struct Merge {
        int32_t rank, id;
    };

    std::unique_ptr<icu::RegexPattern> pattern;
    const icu::Normalizer2* normalizer{};
    std::unordered_map<std::string, int32_t> vocab;
    // (left id, right id) -> rank in the merges list and the id of the merged unit.
    std::unordered_map<uint64_t, Merge> merges;
    std::unordered_map<int32_t, std::string> inverse;
    std::unordered_set<int32_t> special_ids;
    std::vector<std::pair<std::string, int32_t>> added;
    std::array<std::string, 256> byte_encoder;
    // Vocabulary id of each byte's unit, -1 when the vocabulary lacks it.
    std::array<int32_t, 256> byte_id{};
    std::unordered_map<UChar32, unsigned char> byte_decoder;

    explicit Impl(std::string_view serialized, int32_t limit) {
        const auto document = nlohmann::json::parse(serialized);
        const auto& model = document.at("model");
        const auto& pre = document.at("pre_tokenizer");
        if (document.at("version") != "1.0" || model.at("type") != "BPE" ||
            document.at("normalizer") != nlohmann::json{{"type", "NFC"}} ||
            !model.at("dropout").is_null() || !model.at("unk_token").is_null() ||
            model.at("byte_fallback") != false || model.at("ignore_merges") != false ||
            model.at("fuse_unk") != false || model.at("continuing_subword_prefix") != "" ||
            model.at("end_of_word_suffix") != "" || !document.at("truncation").is_null())
            throw std::invalid_argument("Unsupported LLaVA-OneVision tokenizer model");
        // BatchLongest is an identity for the one sequence this runtime accepts.
        const auto& padding = document.at("padding");
        if (!padding.is_null() &&
            (!padding.is_object() || padding.at("strategy") != "BatchLongest" ||
             !padding.at("pad_to_multiple_of").is_null()))
            throw std::invalid_argument("Unsupported LLaVA-OneVision tokenizer padding");
        const auto byte_level = nlohmann::json{{"type", "ByteLevel"},
                                               {"add_prefix_space", false},
                                               {"trim_offsets", false},
                                               {"use_regex", false}};
        const auto split = nlohmann::json{{"type", "Split"},
                                          {"behavior", "Isolated"},
                                          {"invert", false},
                                          {"pattern", {{"Regex", kQwenPattern}}}};
        const auto& parts = pre.at("pretokenizers");
        if (pre.at("type") != "Sequence" || !parts.is_array() || parts.size() != 2 ||
            parts.at(0) != split || parts.at(1) != byte_level ||
            document.at("decoder") != byte_level || document.at("post_processor") != byte_level)
            throw std::invalid_argument("Unsupported LLaVA-OneVision pre-tokenizer");
        UErrorCode status = U_ZERO_ERROR;
        normalizer = icu::Normalizer2::getNFCInstance(status);
        pattern.reset(
            icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(kIcuQwenPattern), 0, status));
        if (U_FAILURE(status) || !pattern || !normalizer)
            throw std::runtime_error(
                "Failed to initialize LLaVA-OneVision tokenizer Unicode processing");
        const auto& vocabulary = model.at("vocab");
        if (!vocabulary.is_object() || vocabulary.empty() || vocabulary.size() > size_t(limit))
            throw std::invalid_argument("Invalid LLaVA-OneVision tokenizer vocabulary size");
        for (const auto& [token, raw_id] : vocabulary.items()) {
            if (!raw_id.is_number_unsigned() || raw_id.get<uint64_t>() >= vocabulary.size() ||
                token.empty())
                throw std::invalid_argument("Invalid LLaVA-OneVision base vocabulary entry");
            const auto id = raw_id.get<int32_t>();
            if (!inverse.emplace(id, token).second)
                throw std::invalid_argument("Duplicate LLaVA-OneVision tokenizer vocabulary id");
            vocab.emplace(token, id);
        }
        int32_t rank = 0;
        const auto& ranks = model.at("merges");
        if (!ranks.is_array() || ranks.size() > vocab.size() + 1)
            throw std::invalid_argument("Invalid LLaVA-OneVision BPE merge list");
        for (const auto& merge : ranks) {
            if (!merge.is_string())
                throw std::invalid_argument("LLaVA-OneVision BPE merges require string pairs");
            const auto& text = merge.get_ref<const std::string&>();
            if (text.compare(0, 8, "#version") == 0)
                continue;
            const auto space = text.find(' ');
            if (space == 0 || space == std::string::npos || space + 1 == text.size() ||
                text.find(' ', space + 1) != std::string::npos)
                throw std::invalid_argument("Malformed LLaVA-OneVision BPE merge");
            const auto left = text.substr(0, space);
            const auto right = text.substr(space + 1);
            const auto left_id = vocab.find(left), right_id = vocab.find(right),
                       merged_id = vocab.find(left + right);
            if (left_id == vocab.end() || right_id == vocab.end() || merged_id == vocab.end())
                throw std::invalid_argument("LLaVA-OneVision BPE merge outside the vocabulary");
            if (!merges
                     .emplace(id_pair(left_id->second, right_id->second),
                              Merge{rank++, merged_id->second})
                     .second)
                throw std::invalid_argument("Duplicate LLaVA-OneVision BPE merge");
        }
        std::unordered_set<std::string> literals;
        const auto& added_tokens = document.at("added_tokens");
        if (!added_tokens.is_array() || added_tokens.size() > size_t(limit) - vocab.size())
            throw std::invalid_argument("Invalid LLaVA-OneVision added-token count");
        for (const auto& item : added_tokens) {
            if (item.value("single_word", false) || item.value("lstrip", false) ||
                item.value("rstrip", false) || item.value("normalized", false))
                throw std::invalid_argument("LLaVA-OneVision added tokens must match literally");
            const std::string content = item.at("content");
            const auto& raw_id = item.at("id");
            if (!raw_id.is_number_unsigned() || raw_id.get<uint64_t>() >= uint64_t(limit) ||
                raw_id.get<uint64_t>() != inverse.size() || content.empty() ||
                vocab.find(content) != vocab.end() || !literals.insert(content).second ||
                item.at("special") != true)
                throw std::invalid_argument("Invalid LLaVA-OneVision added token");
            const auto id = raw_id.get<int32_t>();
            added.emplace_back(content, id);
            inverse.emplace(id, content);
            special_ids.insert(id);
        }
        int extra = 256;
        for (int value = 0; value < 256; ++value) {
            const bool literal =
                (value >= 33 && value <= 126) || (value >= 161 && value <= 172) || value >= 174;
            const UChar32 cp = literal ? value : extra++;
            byte_encoder[value] = utf8(icu::UnicodeString(cp));
            byte_decoder.emplace(cp, static_cast<unsigned char>(value));
        }
        for (int value = 0; value < 256; ++value) {
            const auto found = vocab.find(byte_encoder[value]);
            if (found == vocab.end())
                throw std::invalid_argument("LLaVA-OneVision tokenizer needs all 256 byte tokens");
            byte_id[value] = found->second;
        }
    }

    // Merges the lowest-ranked adjacent pair first, the leftmost one on ties, until no
    // pair has a merge. As in the reference (tokenizers' Word::merge_all), candidate
    // merges wait in a min-heap keyed by (rank, position) over a linked list of units,
    // so a piece of n bytes takes O(n log n) instead of a full rescan per merge.
    void merge_piece(const std::string& bytes, std::vector<int32_t>& result) const {
        struct Unit {
            int32_t id, prev, next; // prev / next: neighbouring unit, -1 at the ends
            bool live;
        };
        std::vector<Unit> units;
        units.reserve(bytes.size());
        for (unsigned char value : bytes) {
            const auto index = static_cast<int32_t>(units.size());
            units.push_back({byte_id[value], index - 1, index + 1, true});
        }
        if (units.empty())
            return;
        units.back().next = -1;
        using Candidate = std::tuple<int32_t, int32_t, int32_t>; // rank, left unit, merged id
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
        const auto offer = [&](int32_t left) {
            const int32_t right = units[size_t(left)].next;
            if (right < 0)
                return;
            const auto found =
                merges.find(id_pair(units[size_t(left)].id, units[size_t(right)].id));
            if (found != merges.end())
                queue.emplace(found->second.rank, left, found->second.id);
        };
        for (int32_t index = 0; index + 1 < static_cast<int32_t>(units.size()); ++index)
            offer(index);
        while (!queue.empty()) {
            const auto [rank, left, merged] = queue.top();
            queue.pop();
            Unit& unit = units[size_t(left)];
            // An entry is stale when an earlier merge removed its unit or changed its pair.
            if (!unit.live || unit.next < 0)
                continue;
            Unit& right = units[size_t(unit.next)];
            const auto found = merges.find(id_pair(unit.id, right.id));
            if (found == merges.end() || found->second.rank != rank || found->second.id != merged)
                continue;
            unit.id = merged;
            right.live = false;
            unit.next = right.next;
            if (right.next >= 0)
                units[size_t(right.next)].prev = left;
            if (unit.prev >= 0)
                offer(unit.prev);
            offer(left);
        }
        // The first unit only ever absorbs its right neighbours, so it heads the list.
        for (int32_t index = 0; index >= 0; index = units[size_t(index)].next)
            result.push_back(units[size_t(index)].id);
    }

    void split_regex(const icu::UnicodeString& piece, icu::RegexMatcher& matcher,
                     std::vector<int32_t>& result) const {
        UErrorCode status = U_ZERO_ERROR;
        matcher.reset(piece);
        int32_t end = 0;
        while (matcher.find(status)) {
            const int32_t start = matcher.start(status);
            if (start > end)
                merge_piece(utf8(piece.tempSubStringBetween(end, start)), result);
            end = matcher.end(status);
            merge_piece(utf8(piece.tempSubStringBetween(start, end)), result);
        }
        if (U_FAILURE(status))
            throw std::runtime_error("LLaVA-OneVision ByteLevel split failed");
        if (end < piece.length())
            merge_piece(utf8(piece.tempSubString(end)), result);
    }

    void ordinary(std::string_view text, std::vector<int32_t>& result) const {
        if (text.empty())
            return;
        const auto input =
            icu::UnicodeString::fromUTF8(icu::StringPiece(text.data(), int32_t(text.size())));
        UErrorCode status = U_ZERO_ERROR;
        icu::UnicodeString normalized;
        normalizer->normalize(input, normalized, status);
        std::unique_ptr<icu::RegexMatcher> matcher(pattern->matcher(status));
        if (U_FAILURE(status) || !matcher)
            throw std::runtime_error("LLaVA-OneVision tokenizer Unicode processing failed");
        split_regex(normalized, *matcher, result);
    }
};

Tokenizer::Tokenizer(std::string_view serialized, int32_t vocab_limit)
    : impl_(std::make_unique<Impl>(serialized, vocab_limit)) {}
Tokenizer::~Tokenizer() = default;

std::vector<int32_t> Tokenizer::encode(std::string_view text) const {
    if (text.size() > (1U << 20))
        throw std::invalid_argument("LLaVA-OneVision prompt exceeds the tokenizer byte limit");
    std::vector<int32_t> result;
    const auto& added = impl_->added;
    // Next occurrence of each added token; refreshed only once passed.
    std::vector<size_t> next(added.size());
    for (size_t i = 0; i < added.size(); ++i)
        next[i] = text.find(added[i].first);
    size_t offset = 0;
    while (offset < text.size()) {
        size_t first = std::string_view::npos, length = 0;
        int32_t id = -1;
        for (size_t i = 0; i < added.size(); ++i) {
            if (next[i] != std::string_view::npos && next[i] < offset)
                next[i] = text.find(added[i].first, offset);
            const size_t at = next[i];
            if (at != std::string_view::npos &&
                (at < first || (at == first && added[i].first.size() > length))) {
                first = at;
                length = added[i].first.size();
                id = added[i].second;
            }
        }
        if (first == std::string_view::npos) {
            impl_->ordinary(text.substr(offset), result);
            break;
        }
        impl_->ordinary(text.substr(offset, first - offset), result);
        result.push_back(id);
        offset = first + length;
    }
    return result;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string bytes;
    for (const int32_t id : ids) {
        if (impl_->special_ids.count(id))
            continue;
        const auto found = impl_->inverse.find(id);
        if (found == impl_->inverse.end())
            throw std::invalid_argument("LLaVA-OneVision token id is outside the vocabulary");
        const auto token = icu::UnicodeString::fromUTF8(found->second);
        for (int32_t i = 0; i < token.length();) {
            const UChar32 cp = token.char32At(i);
            i += U16_LENGTH(cp);
            const auto byte = impl_->byte_decoder.find(cp);
            if (byte == impl_->byte_decoder.end())
                bytes += utf8(icu::UnicodeString(cp));
            else
                bytes.push_back(static_cast<char>(byte->second));
        }
    }
    return utf8(icu::UnicodeString::fromUTF8(bytes));
}

int32_t Tokenizer::vocab_size() const {
    return static_cast<int32_t>(impl_->inverse.size());
}

int32_t Tokenizer::added_token_id(std::string_view content) const {
    for (const auto& [text, id] : impl_->added)
        if (text == content)
            return id;
    return -1;
}

} // namespace trtmc::llava_onevision
