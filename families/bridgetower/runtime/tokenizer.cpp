/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/bridgetower/runtime/tokenizer.h"

#include <algorithm>
#include <array>
#include <functional>
#include <limits>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unicode/regex.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>
#include <unicode/utf8.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace trtmc::bridgetower {
namespace {

// GPT-2 / RoBERTa ByteLevel split pattern. Explicit Unicode whitespace set matches Rust regex \s.
#define BRIDGETOWER_WS "\\t\\n\\x{0B}\\f\\r\\x{85}\\p{Z}"
constexpr const char* kByteLevelPattern =
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^" BRIDGETOWER_WS "\\p{L}\\p{N}]+"
    "|[" BRIDGETOWER_WS "]+(?![^" BRIDGETOWER_WS "])|[" BRIDGETOWER_WS "]+";
#undef BRIDGETOWER_WS

std::string utf8(const icu::UnicodeString& text) {
    std::string result;
    text.toUTF8String(result);
    return result;
}

std::uint64_t id_pair(std::int32_t left, std::int32_t right) {
    return (std::uint64_t(std::uint32_t(left)) << 32U) | std::uint32_t(right);
}

bool is_unicode_whitespace(UChar32 cp) {
    return u_isUWhiteSpace(cp) != 0;
}

// Rewind byte offset across Unicode whitespace immediately before `pos` down to `floor_offset`.
std::size_t lstrip_whitespace_start(std::string_view text, std::size_t floor_offset,
                                    std::size_t pos) {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    std::int32_t cursor = static_cast<std::int32_t>(pos);
    const std::int32_t floor_i = static_cast<std::int32_t>(floor_offset);
    while (cursor > floor_i) {
        std::int32_t prev = cursor;
        UChar32 cp = 0;
        U8_PREV(bytes, floor_i, prev, cp);
        if (cp < 0 || !is_unicode_whitespace(cp)) {
            break;
        }
        cursor = prev;
    }
    return static_cast<std::size_t>(cursor);
}

// Advance byte offset across Unicode whitespace immediately after `pos` up to `text.size()`.
std::size_t rstrip_whitespace_end(std::string_view text, std::size_t pos) {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    const std::int32_t length = static_cast<std::int32_t>(text.size());
    std::int32_t cursor = static_cast<std::int32_t>(pos);
    while (cursor < length) {
        std::int32_t next = cursor;
        UChar32 cp = 0;
        U8_NEXT(bytes, next, length, cp);
        if (cp < 0 || !is_unicode_whitespace(cp)) {
            break;
        }
        cursor = next;
    }
    return static_cast<std::size_t>(cursor);
}

} // namespace

struct Tokenizer::Impl {
    struct Merge {
        std::int32_t rank;
        std::int32_t id;
    };
    struct AddedToken {
        std::string content;
        std::int32_t id;
        bool lstrip;
        bool rstrip;
        bool normalized;
    };

    std::unique_ptr<icu::RegexPattern> pattern;
    std::unordered_map<std::string, std::int32_t> vocab;
    std::unordered_map<std::uint64_t, Merge> merges;
    std::unordered_map<std::int32_t, std::string> inverse;
    std::unordered_set<std::int32_t> special_ids;
    std::vector<AddedToken> non_normalized_added;
    std::vector<AddedToken> normalized_added;
    std::size_t max_token_bytes = 1;
    std::array<std::int32_t, 256> byte_id{};
    std::int32_t cls_token_id = 0;
    std::int32_t sep_token_id = 2;

    explicit Impl(std::string_view serialized) {
        std::vector<std::unordered_set<std::string>> keys;
        const auto unique = [&](int, nlohmann::json::parse_event_t event, nlohmann::json& node) {
            if (event == nlohmann::json::parse_event_t::object_start) {
                keys.emplace_back();
            } else if (event == nlohmann::json::parse_event_t::object_end) {
                keys.pop_back();
            } else if (event == nlohmann::json::parse_event_t::key &&
                       !keys.back().insert(node.get<std::string>()).second) {
                throw std::invalid_argument("bridgetower tokenizer has a duplicate JSON key");
            }
            return true;
        };
        const auto doc = nlohmann::json::parse(serialized, unique);
        if (!doc.is_object() || doc.at("version") != "1.0") {
            throw std::invalid_argument("bridgetower tokenizer requires version '1.0'");
        }
        if (!doc.value("normalizer", nlohmann::json()).is_null() ||
            !doc.value("padding", nlohmann::json()).is_null() ||
            !doc.value("truncation", nlohmann::json()).is_null()) {
            throw std::invalid_argument("bridgetower tokenizer requires null normalizer/pad/trunc");
        }

        const auto& pre = doc.at("pre_tokenizer");
        if (!pre.is_object() || pre.at("type") != "ByteLevel" ||
            pre.at("add_prefix_space") != false ||
            (pre.contains("use_regex") && pre.at("use_regex") != true)) {
            throw std::invalid_argument("Unsupported bridgetower ByteLevel pre_tokenizer");
        }
        const auto& decoder = doc.at("decoder");
        if (!decoder.is_object() || decoder.at("type") != "ByteLevel") {
            throw std::invalid_argument("Unsupported bridgetower decoder");
        }

        const auto empty_or_null = [](const nlohmann::json& obj, const char* key) {
            if (!obj.contains(key) || obj.at(key).is_null()) {
                return true;
            }
            return obj.at(key).is_string() && obj.at(key).get<std::string>().empty();
        };
        const auto& model = doc.at("model");
        if (!model.is_object() || (model.contains("type") && model.at("type") != "BPE") ||
            !model.value("dropout", nlohmann::json()).is_null() ||
            !empty_or_null(model, "continuing_subword_prefix") ||
            !empty_or_null(model, "end_of_word_suffix") ||
            model.value("fuse_unk", nlohmann::json(false)) != false ||
            model.value("byte_fallback", nlohmann::json(false)) != false ||
            model.value("ignore_merges", nlohmann::json(false)) != false) {
            throw std::invalid_argument("Unsupported bridgetower BPE model configuration");
        }

        UErrorCode status = U_ZERO_ERROR;
        pattern.reset(
            icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(kByteLevelPattern), 0, status));
        if (U_FAILURE(status) || !pattern) {
            throw std::runtime_error("bridgetower ByteLevel regex failed to compile");
        }

        const auto& entries = model.at("vocab");
        if (!entries.is_object() || entries.empty() ||
            entries.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
            throw std::invalid_argument("Invalid bridgetower vocabulary size");
        }
        for (auto it = entries.begin(); it != entries.end(); ++it) {
            const auto id = token_id(it.value(), entries.size());
            if (it.key().empty() || !inverse.emplace(id, it.key()).second) {
                throw std::invalid_argument("Duplicate bridgetower vocabulary ID or empty token");
            }
            vocab.emplace(it.key(), id);
        }

        const auto& specials = doc.at("added_tokens");
        if (!specials.is_array() || specials.size() > 256) {
            throw std::invalid_argument("bridgetower tokenizer supports up to 256 added tokens");
        }
        std::unordered_set<std::string> seen_added;
        for (const auto& item : specials) {
            if (!item.is_object() || !item.at("special").is_boolean() ||
                item.at("special") != true || !item.at("single_word").is_boolean() ||
                item.at("single_word") != false || !item.at("lstrip").is_boolean() ||
                !item.at("rstrip").is_boolean() || !item.at("normalized").is_boolean() ||
                !item.at("content").is_string()) {
                throw std::invalid_argument("Invalid bridgetower added token entry");
            }
            const auto content = item.at("content").get<std::string>();
            bool all_ws = true;
            const auto* c_bytes = reinterpret_cast<const std::uint8_t*>(content.data());
            const auto c_len = static_cast<std::int32_t>(content.size());
            for (std::int32_t pos = 0; pos < c_len;) {
                UChar32 cp = 0;
                U8_NEXT(c_bytes, pos, c_len, cp);
                if (cp < 0 || !is_unicode_whitespace(cp)) {
                    all_ws = false;
                    break;
                }
            }
            if (content.empty() || all_ws || !seen_added.insert(content).second) {
                throw std::invalid_argument(
                    "Empty, whitespace-only, or duplicate bridgetower added token");
            }
            const auto id = token_id(item.at("id"), entries.size());
            if (inverse.at(id) != content || !special_ids.insert(id).second) {
                throw std::invalid_argument("Invalid bridgetower special token ID");
            }
            AddedToken parsed{content, id, item.at("lstrip").get<bool>(),
                              item.at("rstrip").get<bool>(), item.at("normalized").get<bool>()};
            if (parsed.normalized) {
                normalized_added.push_back(std::move(parsed));
            } else {
                non_normalized_added.push_back(std::move(parsed));
            }
            max_token_bytes = std::max(max_token_bytes, content.size());
        }

        const auto& post = doc.at("post_processor");
        if (!post.is_object() || post.at("type") != "RobertaProcessing" ||
            post.at("add_prefix_space") != false) {
            throw std::invalid_argument("Unsupported bridgetower post_processor");
        }
        cls_token_id = parse_post_special(post.at("cls"), entries.size());
        sep_token_id = parse_post_special(post.at("sep"), entries.size());

        std::unordered_set<UChar32> byte_alphabet;
        int extra = 256;
        for (int value = 0; value < 256; ++value) {
            const bool literal =
                (value >= 33 && value <= 126) || (value >= 161 && value <= 172) || value >= 174;
            const UChar32 cp = literal ? value : extra++;
            const auto found = vocab.find(utf8(icu::UnicodeString(cp)));
            if (found == vocab.end() || special_ids.count(found->second)) {
                throw std::invalid_argument("bridgetower tokenizer lacks a required byte symbol");
            }
            byte_id[static_cast<std::size_t>(value)] = found->second;
            byte_alphabet.insert(cp);
        }
        for (const auto& [id, text] : inverse) {
            if (special_ids.count(id)) {
                continue;
            }
            const auto token = icu::UnicodeString::fromUTF8(text);
            for (std::int32_t i = 0; i < token.length();) {
                const UChar32 cp = token.char32At(i);
                if (!byte_alphabet.count(cp)) {
                    throw std::invalid_argument(
                        "bridgetower ordinary token is outside the byte alphabet");
                }
                i += U16_LENGTH(cp);
            }
            max_token_bytes =
                std::max(max_token_bytes, static_cast<std::size_t>(token.countChar32()));
        }

        const auto& rules = model.at("merges");
        if (!rules.is_array() ||
            rules.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
            throw std::invalid_argument("Invalid bridgetower BPE merges");
        }
        int pair_mode = -1;
        std::int32_t rank = 0;
        for (const auto& merge : rules) {
            if (merge.is_string() && merge.get<std::string>().rfind("#version", 0) == 0) {
                continue;
            }
            const bool is_pair = merge.is_array();
            if (pair_mode == -1) {
                pair_mode = is_pair ? 1 : 0;
            } else if ((pair_mode == 1) != is_pair) {
                throw std::invalid_argument("bridgetower mixes string and pair merges");
            }
            const auto [left, right] = merge_pair(merge, is_pair);
            const auto left_id = ordinary_id(left);
            const auto right_id = ordinary_id(right);
            const auto merged_id = ordinary_id(left + right);
            if (!merges.emplace(id_pair(left_id, right_id), Merge{rank++, merged_id}).second) {
                throw std::invalid_argument("Duplicate bridgetower BPE merge");
            }
        }
        vocab.clear();
        vocab.rehash(0);
    }

    static std::int32_t token_id(const nlohmann::json& value, std::size_t size) {
        if (!value.is_number_unsigned() || value.get<std::uint64_t>() >= size) {
            throw std::invalid_argument("bridgetower token ID is outside the vocabulary");
        }
        return static_cast<std::int32_t>(value.get<std::uint64_t>());
    }

    std::int32_t parse_post_special(const nlohmann::json& pair, std::size_t size) const {
        if (!pair.is_array() || pair.size() != 2 || !pair.at(0).is_string()) {
            throw std::invalid_argument("Invalid bridgetower post_processor special entry");
        }
        const auto id = token_id(pair.at(1), size);
        if (inverse.at(id) != pair.at(0).get<std::string>()) {
            throw std::invalid_argument("bridgetower post_processor special disagrees with vocab");
        }
        return id;
    }

    static std::pair<std::string, std::string> merge_pair(const nlohmann::json& merge, bool pairs) {
        if (pairs && merge.is_array() && merge.size() == 2 && merge.at(0).is_string() &&
            merge.at(1).is_string()) {
            const auto a = merge.at(0).get<std::string>();
            const auto b = merge.at(1).get<std::string>();
            if (!a.empty() && !b.empty()) {
                return {a, b};
            }
        }
        if (!pairs && merge.is_string()) {
            const auto text = merge.get<std::string>();
            const auto split = text.find(' ');
            if (split != std::string::npos && split > 0 && split + 1 < text.size() &&
                text.find(' ', split + 1) == std::string::npos) {
                return {text.substr(0, split), text.substr(split + 1)};
            }
        }
        throw std::invalid_argument("Malformed bridgetower BPE merge");
    }

    std::int32_t ordinary_id(const std::string& token) const {
        const auto found = vocab.find(token);
        if (found == vocab.end() || special_ids.count(found->second)) {
            throw std::invalid_argument("bridgetower BPE merge outside ordinary vocabulary");
        }
        return found->second;
    }

    struct Output {
        std::vector<std::int32_t> ids;
        std::size_t limit;

        void push(std::int32_t id) {
            if (ids.size() >= limit) {
                throw std::invalid_argument("bridgetower text exceeds max_sequence_length");
            }
            ids.push_back(id);
        }
    };

    void merge_piece(const std::string& bytes, Output& result) const {
        struct Unit {
            std::int32_t id;
            std::int32_t prev;
            std::int32_t next;
            bool live;
        };
        std::vector<Unit> units;
        units.reserve(bytes.size());
        for (unsigned char value : bytes) {
            const auto index = static_cast<std::int32_t>(units.size());
            units.push_back({byte_id[value], index - 1, index + 1, true});
        }
        if (units.empty()) {
            return;
        }
        units.back().next = -1;

        using Candidate = std::tuple<std::int32_t, std::int32_t, std::int32_t>;
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
        const auto offer = [&](std::int32_t left) {
            const std::int32_t right = units[static_cast<std::size_t>(left)].next;
            if (right < 0) {
                return;
            }
            const auto found = merges.find(id_pair(units[static_cast<std::size_t>(left)].id,
                                                   units[static_cast<std::size_t>(right)].id));
            if (found != merges.end()) {
                queue.emplace(found->second.rank, left, found->second.id);
            }
        };
        for (std::int32_t i = 0; i + 1 < static_cast<std::int32_t>(units.size()); ++i) {
            offer(i);
        }
        while (!queue.empty()) {
            const auto [rank, left, merged] = queue.top();
            queue.pop();
            Unit& unit = units[static_cast<std::size_t>(left)];
            if (!unit.live || unit.next < 0) {
                continue;
            }
            Unit& right = units[static_cast<std::size_t>(unit.next)];
            const auto found = merges.find(id_pair(unit.id, right.id));
            if (found == merges.end() || found->second.rank != rank) {
                continue;
            }
            unit.id = merged;
            right.live = false;
            unit.next = right.next;
            if (right.next >= 0) {
                units[static_cast<std::size_t>(right.next)].prev = left;
            }
            if (unit.prev >= 0) {
                offer(unit.prev);
            }
            offer(left);
        }
        for (std::int32_t i = 0; i >= 0; i = units[static_cast<std::size_t>(i)].next) {
            result.push(units[static_cast<std::size_t>(i)].id);
        }
    }

    void encode_ordinary(std::string_view text, Output& result) const {
        if (text.empty()) {
            return;
        }
        const std::size_t remaining = result.limit - result.ids.size();
        if (remaining == 0 || (text.size() - 1U) / max_token_bytes >= remaining) {
            throw std::invalid_argument("bridgetower text exceeds max_sequence_length");
        }
        const auto input = icu::UnicodeString::fromUTF8(
            icu::StringPiece(text.data(), static_cast<std::int32_t>(text.size())));
        UErrorCode status = U_ZERO_ERROR;
        std::unique_ptr<icu::RegexMatcher> matcher(pattern->matcher(status));
        if (U_FAILURE(status) || !matcher) {
            throw std::runtime_error("bridgetower regex matcher allocation failed");
        }
        matcher->reset(input);
        std::int32_t end = 0;
        while (matcher->find(status)) {
            const std::int32_t start = matcher->start(status);
            if (start > end) {
                merge_piece(utf8(input.tempSubStringBetween(end, start)), result);
            }
            end = matcher->end(status);
            merge_piece(utf8(input.tempSubStringBetween(start, end)), result);
        }
        if (U_FAILURE(status)) {
            throw std::runtime_error("bridgetower ByteLevel split failed");
        }
        if (end < input.length()) {
            merge_piece(utf8(input.tempSubString(end)), result);
        }
    }
    template <typename EmitSpan>
    static void split_added_tokens(std::string_view text, const std::vector<AddedToken>& group,
                                   Output& result, EmitSpan&& emit_unmatched) {
        if (text.empty()) {
            return;
        }
        if (group.empty()) {
            emit_unmatched(text);
            return;
        }
        std::vector<std::size_t> next(group.size());
        for (std::size_t i = 0; i < group.size(); ++i) {
            next[i] = text.find(group[i].content);
        }
        struct Match {
            std::size_t lit_start;
            std::size_t lit_end;
            std::size_t idx;
        };
        const auto find_next = [&](std::size_t search_pos, Match& out) -> bool {
            if (search_pos >= text.size()) {
                return false;
            }
            std::size_t best_lit = std::string_view::npos;
            std::size_t best_lit_len = 0;
            std::size_t best_idx = group.size();
            for (std::size_t i = 0; i < group.size(); ++i) {
                if (next[i] != std::string_view::npos && next[i] < search_pos) {
                    next[i] = text.find(group[i].content, search_pos);
                }
                const std::size_t lit = next[i];
                if (lit == std::string_view::npos) {
                    continue;
                }
                const std::size_t lit_len = group[i].content.size();
                if (lit < best_lit || (lit == best_lit && lit_len > best_lit_len)) {
                    best_lit = lit;
                    best_lit_len = lit_len;
                    best_idx = i;
                }
            }
            if (best_idx == group.size()) {
                return false;
            }
            out = {best_lit, best_lit + best_lit_len, best_idx};
            return true;
        };

        std::size_t offset = 0;
        Match curr{};
        bool has_curr = find_next(0, curr);
        while (has_curr) {
            Match lookahead{};
            const bool has_next = find_next(curr.lit_end, lookahead);
            const auto& chosen = group[curr.idx];
            const std::size_t start = chosen.lstrip
                                          ? lstrip_whitespace_start(text, offset, curr.lit_start)
                                          : curr.lit_start;
            const std::size_t next_limit = has_next ? lookahead.lit_start : text.size();
            const std::size_t end =
                chosen.rstrip ? std::min(rstrip_whitespace_end(text, curr.lit_end), next_limit)
                              : curr.lit_end;
            if (start > offset) {
                emit_unmatched(text.substr(offset, start - offset));
            }
            result.push(chosen.id);
            offset = end;
            curr = lookahead;
            has_curr = has_next;
        }
        if (offset < text.size()) {
            emit_unmatched(text.substr(offset));
        }
    }
};

Tokenizer::Tokenizer(std::string_view serialized_json)
    : impl_(std::make_unique<Impl>(serialized_json)) {}
Tokenizer::~Tokenizer() = default;

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, std::size_t max_tokens) const {
    if (max_tokens < 2) {
        throw std::invalid_argument("bridgetower max_tokens must be at least 2");
    }
    if (text.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("bridgetower text exceeds maximum byte length");
    }

    const auto length = static_cast<std::int32_t>(text.size());
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    for (std::int32_t i = 0; i < length;) {
        UChar32 cp = 0;
        U8_NEXT(bytes, i, length, cp);
        if (cp < 0) {
            throw std::invalid_argument("bridgetower input text is not valid UTF-8");
        }
    }

    Impl::Output result{{}, max_tokens - 1U};
    result.ids.push_back(impl_->cls_token_id);

    // Match Hugging Face tokenizers AddedVocabulary order: extract non-normalized added tokens
    // first, then normalized added tokens on remaining spans, then ByteLevel BPE on ordinary text.
    Impl::split_added_tokens(text, impl_->non_normalized_added, result, [&](std::string_view span) {
        Impl::split_added_tokens(
            span, impl_->normalized_added, result,
            [&](std::string_view ordinary) { impl_->encode_ordinary(ordinary, result); });
    });

    result.ids.push_back(impl_->sep_token_id);
    return result.ids;
}

std::int32_t Tokenizer::vocab_size() const noexcept {
    return static_cast<std::int32_t>(impl_->inverse.size());
}

std::int32_t Tokenizer::cls_id() const noexcept {
    return impl_->cls_token_id;
}

std::int32_t Tokenizer::sep_id() const noexcept {
    return impl_->sep_token_id;
}

std::vector<std::int32_t> make_position_ids(const std::vector<std::int32_t>& input_ids,
                                            std::int32_t pad_token_id) {
    std::vector<std::int32_t> positions;
    positions.reserve(input_ids.size());
    std::int32_t count = 0;
    for (const std::int32_t id : input_ids) {
        if (id != pad_token_id) {
            ++count;
            positions.push_back(count + pad_token_id);
        } else {
            positions.push_back(pad_token_id);
        }
    }
    return positions;
}

} // namespace trtmc::bridgetower
