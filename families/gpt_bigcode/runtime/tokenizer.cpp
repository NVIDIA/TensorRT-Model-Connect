/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "tokenizer.h"

#include <algorithm>
#include <array>
#include <functional>
#include <limits>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unicode/regex.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>
#include <unicode/utf8.h>
#include <unordered_map>
#include <unordered_set>

namespace trtmc::gpt_bigcode {
namespace {

// The GPT-2 ByteLevel split. "\s" is spelled out as the Unicode whitespace set
// of the reference regex engine (TAB..CR, NEL and every Z category), because
// ICU's own "\s" omits VT and NEL.
#define GPT_BIGCODE_WS "\\t\\n\\x{0B}\\f\\r\\x{85}\\p{Z}"
constexpr const char* kByteLevelPattern =
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^" GPT_BIGCODE_WS "\\p{L}\\p{N}]+"
    "|[" GPT_BIGCODE_WS "]+(?![^" GPT_BIGCODE_WS "])|[" GPT_BIGCODE_WS "]+";
#undef GPT_BIGCODE_WS

std::string utf8(const icu::UnicodeString& text) {
    std::string result;
    text.toUTF8String(result);
    return result;
}

uint64_t id_pair(int32_t left, int32_t right) {
    return (uint64_t(uint32_t(left)) << 32) | uint32_t(right);
}

// Rust char::is_numeric: general categories Nd, Nl and No.
bool is_numeric(UChar32 cp) {
    const auto type = u_charType(cp);
    return type == U_DECIMAL_DIGIT_NUMBER || type == U_LETTER_NUMBER || type == U_OTHER_NUMBER;
}

} // namespace

struct Tokenizer::Impl {
    struct Merge {
        int32_t rank, id;
    };

    std::unique_ptr<icu::RegexPattern> pattern;
    std::unordered_map<std::string, int32_t> vocab;
    // (left id, right id) -> rank in the merges list and the id of the merged unit.
    std::unordered_map<uint64_t, Merge> merges;
    std::unordered_map<int32_t, std::string> inverse;
    std::unordered_set<int32_t> special_ids;
    std::vector<std::pair<std::string, int32_t>> added;
    std::size_t max_token_bytes = 1;
    std::array<int32_t, 256> byte_id{};
    std::unordered_map<UChar32, unsigned char> byte_decoder;

    explicit Impl(std::string_view serialized) {
        std::vector<std::unordered_set<std::string>> keys;
        const auto unique = [&](int, nlohmann::json::parse_event_t event, nlohmann::json& node) {
            if (event == nlohmann::json::parse_event_t::object_start)
                keys.emplace_back();
            else if (event == nlohmann::json::parse_event_t::object_end)
                keys.pop_back();
            else if (event == nlohmann::json::parse_event_t::key &&
                     !keys.back().insert(node.get<std::string>()).second)
                throw std::invalid_argument("GPTBigCode tokenizer has a duplicate JSON key");
            return true;
        };
        const auto document = nlohmann::json::parse(serialized, unique);
        const auto& model = document.at("model");
        const auto& pre = document.at("pre_tokenizer");
        const auto& parts = pre.at("pretokenizers");
        if (document.at("version") != "1.0" || model.at("type") != "BPE" ||
            !document.value("normalizer", nlohmann::json()).is_null() ||
            !document.value("post_processor", nlohmann::json()).is_null() ||
            !document.value("padding", nlohmann::json()).is_null() ||
            !document.value("truncation", nlohmann::json()).is_null() ||
            !model.value("dropout", nlohmann::json()).is_null() ||
            !model.value("unk_token", nlohmann::json()).is_null() ||
            model.value("fuse_unk", nlohmann::json(false)) != false ||
            model.value("byte_fallback", nlohmann::json(false)) != false ||
            model.value("ignore_merges", nlohmann::json(false)) != false ||
            !model.value("continuing_subword_prefix", nlohmann::json()).is_null() ||
            !model.value("end_of_word_suffix", nlohmann::json()).is_null())
            throw std::invalid_argument("Unsupported GPTBigCode tokenizer model");
        if (pre.at("type") != "Sequence" || !parts.is_array() || parts.size() != 2 ||
            parts[0] != nlohmann::json{{"type", "Digits"}, {"individual_digits", true}} ||
            parts[1].at("type") != "ByteLevel" || parts[1].at("add_prefix_space") != false ||
            parts[1].at("use_regex") != true || document.at("decoder").at("type") != "ByteLevel")
            throw std::invalid_argument("Unsupported GPTBigCode pre-tokenizer");
        UErrorCode status = U_ZERO_ERROR;
        pattern.reset(
            icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(kByteLevelPattern), 0, status));
        if (U_FAILURE(status) || !pattern)
            throw std::runtime_error("GPTBigCode ByteLevel split expression failed to compile");
        const auto& entries = model.at("vocab");
        if (!entries.is_object() || entries.size() > std::numeric_limits<int32_t>::max())
            throw std::invalid_argument("Invalid GPTBigCode vocabulary size");
        for (auto it = entries.begin(); it != entries.end(); ++it) {
            const auto id = token_id(it.value(), entries.size());
            if (it.key().empty() || !inverse.emplace(id, it.key()).second)
                throw std::invalid_argument("Duplicate GPTBigCode vocabulary ID or empty token");
            vocab.emplace(it.key(), id);
        }
        const auto& specials = document.at("added_tokens");
        if (!specials.is_array() || specials.size() > 256)
            throw std::invalid_argument("GPTBigCode tokenizer supports up to 256 literal specials");
        for (const auto& item : specials) {
            for (const char* flag : {"single_word", "lstrip", "rstrip", "normalized"}) {
                if (item.at(flag) != false)
                    throw std::invalid_argument("GPTBigCode added tokens must match literally");
            }
            const auto content = item.at("content").get<std::string>();
            const auto id = token_id(item.at("id"), entries.size());
            if (item.at("special") != true || inverse.at(id) != content ||
                !special_ids.insert(id).second)
                throw std::invalid_argument("Invalid GPTBigCode literal special token");
            added.emplace_back(content, id);
            max_token_bytes = std::max(max_token_bytes, content.size());
        }
        int extra = 256;
        for (int value = 0; value < 256; ++value) {
            const bool literal =
                (value >= 33 && value <= 126) || (value >= 161 && value <= 172) || value >= 174;
            const UChar32 cp = literal ? value : extra++;
            const auto found = vocab.find(utf8(icu::UnicodeString(cp)));
            const bool ordinary = found != vocab.end() && !special_ids.count(found->second);
            if (!ordinary && value < 192)
                throw std::invalid_argument("GPTBigCode tokenizer lacks a required byte unit");
            byte_id[value] = ordinary ? found->second : -1;
            byte_decoder.emplace(cp, static_cast<unsigned char>(value));
        }
        for (const auto& [id, text] : inverse) {
            if (special_ids.count(id))
                continue;
            const auto token = icu::UnicodeString::fromUTF8(text);
            for (int32_t i = 0; i < token.length();) {
                const UChar32 cp = token.char32At(i);
                if (!byte_decoder.count(cp))
                    throw std::invalid_argument(
                        "GPTBigCode ordinary token is outside the byte alphabet");
                i += U16_LENGTH(cp);
            }
            max_token_bytes = std::max(max_token_bytes, static_cast<size_t>(token.countChar32()));
        }
        const auto& rules = model.at("merges");
        if (!rules.is_array() || rules.size() > std::numeric_limits<int32_t>::max())
            throw std::invalid_argument("Invalid GPTBigCode BPE merge list");
        const bool pairs = !rules.empty() && rules.front().is_array();
        int32_t rank = 0;
        for (const auto& merge : rules) {
            const auto [left, right] = merge_pair(merge, pairs);
            const auto left_id = ordinary_id(left);
            const auto right_id = ordinary_id(right);
            const auto merged_id = ordinary_id(left + right);
            if (!merges.emplace(id_pair(left_id, right_id), Merge{rank++, merged_id}).second)
                throw std::invalid_argument("Duplicate GPTBigCode BPE merge");
        }
        vocab.clear();
        vocab.rehash(0);
    }

    static int32_t token_id(const nlohmann::json& value, size_t size) {
        if (!value.is_number_unsigned() || value.get<uint64_t>() >= size)
            throw std::invalid_argument("GPTBigCode token ID is outside the vocabulary");
        return value.get<int32_t>();
    }

    static std::pair<std::string, std::string> merge_pair(const nlohmann::json& merge, bool pairs) {
        if (pairs && merge.is_array() && merge.size() == 2)
            return {merge.at(0).get<std::string>(), merge.at(1).get<std::string>()};
        if (!pairs && merge.is_string()) {
            const auto text = merge.get<std::string>();
            const auto split = text.find(' ');
            if (split != std::string::npos && text.find(' ', split + 1) == std::string::npos)
                return {text.substr(0, split), text.substr(split + 1)};
        }
        throw std::invalid_argument("Malformed GPTBigCode BPE merge");
    }

    int32_t ordinary_id(const std::string& token) const {
        const auto found = vocab.find(token);
        if (found == vocab.end() || special_ids.count(found->second))
            throw std::invalid_argument("GPTBigCode BPE merge outside the ordinary vocabulary");
        return found->second;
    }

    struct Output {
        std::vector<int32_t> ids;
        size_t limit;

        void push(int32_t id) {
            if (ids.size() == limit)
                throw std::invalid_argument("GPTBigCode prefix exceeds the token budget");
            ids.push_back(id);
        }
    };

    // Merges the lowest-ranked adjacent pair first, the leftmost one on ties, until no
    // pair has a merge. As in the reference (tokenizers' Word::merge_all), candidate
    // merges wait in a min-heap keyed by (rank, position) over a linked list of units,
    // so a piece of n bytes takes O(n log n) instead of a full rescan per merge.
    void merge_piece(const std::string& bytes, Output& result) const {
        struct Unit {
            int32_t id, prev, next; // prev / next: neighbouring unit, -1 at the ends
            bool live;
        };
        std::vector<Unit> units;
        units.reserve(bytes.size());
        for (unsigned char value : bytes) {
            // The checkpoint has no unknown token. As in BPE, an unavailable leading
            // byte is omitted before merging; the remaining bytes are adjacent.
            if (byte_id[value] < 0)
                continue;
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
            if (found == merges.end() || found->second.rank != rank)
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
            result.push(units[size_t(index)].id);
    }

    void split_regex(const icu::UnicodeString& piece, icu::RegexMatcher& matcher,
                     Output& result) const {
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
            throw std::runtime_error("GPTBigCode ByteLevel split failed");
        if (end < piece.length())
            merge_piece(utf8(piece.tempSubString(end)), result);
    }

    // Digits(individual_digits) isolates every numeric code point, then the
    // ByteLevel expression splits each remaining run independently.
    void ordinary(std::string_view text, Output& result) const {
        if (text.empty())
            return;
        const auto input = icu::UnicodeString::fromUTF8(icu::StringPiece(text.data(), text.size()));
        UErrorCode status = U_ZERO_ERROR;
        std::unique_ptr<icu::RegexMatcher> matcher(pattern->matcher(status));
        if (U_FAILURE(status) || !matcher)
            throw std::runtime_error("GPTBigCode regex allocation failed");
        int32_t run = 0;
        for (int32_t i = 0; i < input.length();) {
            const UChar32 cp = input.char32At(i);
            const int32_t next = i + U16_LENGTH(cp);
            if (is_numeric(cp)) {
                if (i > run)
                    split_regex(input.tempSubStringBetween(run, i), *matcher, result);
                split_regex(input.tempSubStringBetween(i, next), *matcher, result);
                run = next;
            }
            i = next;
        }
        if (run < input.length())
            split_regex(input.tempSubString(run), *matcher, result);
    }
};

Tokenizer::Tokenizer(std::string_view serialized) : impl_(std::make_unique<Impl>(serialized)) {}
Tokenizer::~Tokenizer() = default;

std::vector<int32_t> Tokenizer::encode(std::string_view text, size_t max_tokens) const {
    // Each valid UTF-8 character keeps at least half of its bytes, since
    // only a leading byte can be missing. Bound work before converting text.
    if (text.size() > std::numeric_limits<int32_t>::max() ||
        (!text.empty() && (text.size() - 1) / impl_->max_token_bytes / 2 >= max_tokens))
        throw std::invalid_argument("GPTBigCode prefix exceeds the token budget");
    const auto length = static_cast<int32_t>(text.size());
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    for (int32_t i = 0; i < length;) {
        UChar32 cp;
        U8_NEXT(bytes, i, length, cp);
        if (cp < 0)
            throw std::invalid_argument("GPTBigCode prefix is not valid UTF-8");
    }
    Impl::Output result{{}, max_tokens};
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
        result.push(id);
        offset = first + length;
    }
    return std::move(result.ids);
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string bytes;
    for (const int32_t id : ids) {
        if (impl_->special_ids.count(id))
            continue;
        const auto found = impl_->inverse.find(id);
        if (found == impl_->inverse.end())
            throw std::invalid_argument("GPTBigCode token id is outside the vocabulary");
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

int32_t Tokenizer::vocab_size() const noexcept {
    return static_cast<int32_t>(impl_->inverse.size());
}

} // namespace trtmc::gpt_bigcode
