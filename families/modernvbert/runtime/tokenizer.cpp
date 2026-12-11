/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/modernvbert/runtime/tokenizer.h"

#include "families/modernvbert/runtime/json.h"

#include <algorithm>
#include <array>
#include <functional>
#include <limits>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>
#include <unicode/utf8.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace trtmc::modernvbert {
namespace {

// GPT-2 / RoBERTa ByteLevel split pattern. Explicit Unicode whitespace set matches Rust regex \s.
#define MODERNVBERT_WS "\\t\\n\\x{0B}\\f\\r\\x{85}\\p{Z}"
constexpr const char* kByteLevelPattern =
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^" MODERNVBERT_WS "\\p{L}\\p{N}]+"
    "|[" MODERNVBERT_WS "]+(?![^" MODERNVBERT_WS "])|[" MODERNVBERT_WS "]+";
#undef MODERNVBERT_WS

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
    const icu::Normalizer2* nfc = nullptr;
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

    std::string normalize_nfc(std::string_view text) const {
        UErrorCode status = U_ZERO_ERROR;
        const auto unicode = icu::UnicodeString::fromUTF8(
            icu::StringPiece(text.data(), static_cast<std::int32_t>(text.size())));
        const auto normalized = utf8(nfc->normalize(unicode, status));
        if (U_FAILURE(status))
            throw std::runtime_error("ModernVBERT NFC normalization failed");
        return normalized;
    }

    explicit Impl(std::string_view serialized) {
        const auto doc = parse_object(serialized);
        if (doc.at("version") != "1.0") {
            throw std::invalid_argument("modernvbert tokenizer requires version '1.0'");
        }
        if (doc.at("normalizer") != nlohmann::json{{"type", "NFC"}} ||
            !doc.value("padding", nlohmann::json()).is_null() ||
            !doc.value("truncation", nlohmann::json()).is_null()) {
            throw std::invalid_argument(
                "modernvbert tokenizer requires NFC without fixed padding or truncation");
        }

        const auto& pre = doc.at("pre_tokenizer");
        if (!pre.is_object() || pre.at("type") != "ByteLevel" ||
            pre.at("add_prefix_space") != false ||
            (pre.contains("use_regex") && pre.at("use_regex") != true)) {
            throw std::invalid_argument("Unsupported modernvbert ByteLevel pre_tokenizer");
        }
        const auto& decoder = doc.at("decoder");
        if (!decoder.is_object() || decoder.at("type") != "ByteLevel") {
            throw std::invalid_argument("Unsupported modernvbert decoder");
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
            throw std::invalid_argument("Unsupported modernvbert BPE model configuration");
        }

        UErrorCode status = U_ZERO_ERROR;
        nfc = icu::Normalizer2::getNFCInstance(status);
        if (U_FAILURE(status) || !nfc) {
            throw std::runtime_error("Unable to initialize ModernVBERT NFC normalization");
        }
        pattern.reset(
            icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(kByteLevelPattern), 0, status));
        if (U_FAILURE(status) || !pattern) {
            throw std::runtime_error("modernvbert ByteLevel regex failed to compile");
        }

        const auto& entries = model.at("vocab");
        if (!entries.is_object() || entries.empty() ||
            entries.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
            throw std::invalid_argument("Invalid modernvbert vocabulary size");
        }
        for (auto it = entries.begin(); it != entries.end(); ++it) {
            const auto id = token_id(it.value(), entries.size());
            if (it.key().empty() || !inverse.emplace(id, it.key()).second) {
                throw std::invalid_argument("Duplicate modernvbert vocabulary ID or empty token");
            }
            vocab.emplace(it.key(), id);
        }

        const auto& specials = doc.at("added_tokens");
        if (!specials.is_array() || specials.size() > 256) {
            throw std::invalid_argument("modernvbert tokenizer supports up to 256 added tokens");
        }
        std::unordered_set<std::string> seen_added, normalized_keys;
        auto next_added_id = static_cast<std::int32_t>(entries.size());
        for (const auto& item : specials) {
            if (!item.is_object() || !item.at("special").is_boolean() ||
                !item.at("single_word").is_boolean() || item.at("single_word") != false ||
                !item.at("lstrip").is_boolean() || !item.at("rstrip").is_boolean() ||
                !item.at("normalized").is_boolean() || !item.at("content").is_string()) {
                throw std::invalid_argument("Invalid modernvbert added token entry");
            }
            const auto content = item.at("content").get<std::string>();
            if (content.empty() || content.size() > 256 || !seen_added.insert(content).second) {
                throw std::invalid_argument("Invalid ModernVBERT added token content");
            }
            const auto id = token_id(item.at("id"), 50408);
            const auto base = vocab.find(content);
            const auto expected_id = base == vocab.end() ? next_added_id++ : base->second;
            if (id != expected_id)
                throw std::invalid_argument(
                    "ModernVBERT added token does not match its vocabulary ID");
            if (!special_ids.insert(id).second) {
                throw std::invalid_argument("Duplicate ModernVBERT added token ID");
            }
            inverse.try_emplace(id, content);
            AddedToken parsed{content, id, item.at("lstrip").get<bool>(),
                              item.at("rstrip").get<bool>(), item.at("normalized").get<bool>()};
            if (parsed.normalized) {
                parsed.content = normalize_nfc(content);
                if (!normalized_keys.insert(parsed.content).second)
                    throw std::invalid_argument("ModernVBERT added tokens share an NFC match key");
                max_token_bytes = std::max(max_token_bytes, parsed.content.size());
                normalized_added.push_back(std::move(parsed));
            } else {
                non_normalized_added.push_back(std::move(parsed));
            }
            max_token_bytes = std::max(max_token_bytes, content.size());
        }

        if (inverse.size() != 50408 || entries.size() != 50280) {
            throw std::invalid_argument("Invalid V-SPLADE tokenizer vocabulary size");
        }
        const auto& post = doc.at("post_processor");
        const auto token = [](const char* id) {
            return nlohmann::json{{"SpecialToken", {{"id", id}, {"type_id", 0}}}};
        };
        const auto sequence = nlohmann::json{{"Sequence", {{"id", "A"}, {"type_id", 0}}}};
        if (post.at("type") != "TemplateProcessing" ||
            post.at("single") !=
                nlohmann::json::array({token("[CLS]"), sequence, token("[SEP]")})) {
            throw std::invalid_argument("Unsupported ModernVBERT post_processor");
        }
        cls_token_id = parse_post_special(post.at("special_tokens").at("[CLS]"), "[CLS]");
        sep_token_id = parse_post_special(post.at("special_tokens").at("[SEP]"), "[SEP]");
        if (cls_token_id != 50281 || sep_token_id != 50282 || inverse.at(50407) != "<image>") {
            throw std::invalid_argument("Unexpected V-SPLADE special token IDs");
        }

        std::unordered_set<UChar32> byte_alphabet;
        int extra = 256;
        for (int value = 0; value < 256; ++value) {
            const bool literal =
                (value >= 33 && value <= 126) || (value >= 161 && value <= 172) || value >= 174;
            const UChar32 cp = literal ? value : extra++;
            const auto found = vocab.find(utf8(icu::UnicodeString(cp)));
            // Invalid UTF-8 bytes do not occur in the checkpoint's ByteLevel vocabulary.
            const bool invalid_utf8_byte = value == 0xc0 || value == 0xc1 || value >= 0xf5;
            if (found == vocab.end() && !invalid_utf8_byte) {
                throw std::invalid_argument("V-SPLADE tokenizer lacks a valid UTF-8 byte symbol");
            }
            byte_id[static_cast<std::size_t>(value)] = found == vocab.end() ? -1 : found->second;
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
                        "modernvbert ordinary token is outside the byte alphabet");
                }
                i += U16_LENGTH(cp);
            }
            max_token_bytes =
                std::max(max_token_bytes, static_cast<std::size_t>(token.countChar32()));
        }

        const auto& rules = model.at("merges");
        if (!rules.is_array() ||
            rules.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
            throw std::invalid_argument("Invalid modernvbert BPE merges");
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
                throw std::invalid_argument("modernvbert mixes string and pair merges");
            }
            const auto [left, right] = merge_pair(merge, is_pair);
            const auto left_id = ordinary_id(left);
            const auto right_id = ordinary_id(right);
            const auto merged_id = ordinary_id(left + right);
            if (!merges.emplace(id_pair(left_id, right_id), Merge{rank++, merged_id}).second) {
                throw std::invalid_argument("Duplicate modernvbert BPE merge");
            }
        }
        vocab.clear();
        vocab.rehash(0);
    }

    static std::int32_t token_id(const nlohmann::json& value, std::size_t size) {
        if (!value.is_number_unsigned() || value.get<std::uint64_t>() >= size) {
            throw std::invalid_argument("modernvbert token ID is outside the vocabulary");
        }
        return static_cast<std::int32_t>(value.get<std::uint64_t>());
    }

    std::int32_t parse_post_special(const nlohmann::json& spec, const char* name) const {
        if (spec.at("id") != name || spec.at("tokens") != nlohmann::json::array({name}) ||
            !spec.at("ids").is_array() || spec.at("ids").size() != 1) {
            throw std::invalid_argument("Invalid ModernVBERT post-processor special token");
        }
        const auto id = token_id(spec.at("ids").at(0), inverse.size());
        if (inverse.at(id) != name) {
            throw std::invalid_argument(
                "ModernVBERT post-processor token disagrees with vocabulary");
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
        throw std::invalid_argument("Malformed modernvbert BPE merge");
    }

    std::int32_t ordinary_id(const std::string& token) const {
        const auto found = vocab.find(token);
        if (found == vocab.end()) {
            throw std::invalid_argument("modernvbert BPE merge outside ordinary vocabulary");
        }
        return found->second;
    }

    struct Output {
        std::vector<std::int32_t> ids;
        std::size_t limit;

        void push(std::int32_t id) {
            if (ids.size() >= limit) {
                throw std::invalid_argument("modernvbert text exceeds max_sequence_length");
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
            if (byte_id[value] < 0)
                throw std::invalid_argument("V-SPLADE received an invalid UTF-8 byte");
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
            throw std::invalid_argument("modernvbert text exceeds max_sequence_length");
        }
        const auto input = icu::UnicodeString::fromUTF8(
            icu::StringPiece(text.data(), static_cast<std::int32_t>(text.size())));
        UErrorCode status = U_ZERO_ERROR;
        std::unique_ptr<icu::RegexMatcher> matcher(pattern->matcher(status));
        if (U_FAILURE(status) || !matcher) {
            throw std::runtime_error("modernvbert regex matcher allocation failed");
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
            throw std::runtime_error("modernvbert ByteLevel split failed");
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
        throw std::invalid_argument("modernvbert max_tokens must be at least 2");
    }
    if (text.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("modernvbert text exceeds maximum byte length");
    }

    const auto length = static_cast<std::int32_t>(text.size());
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    for (std::int32_t i = 0; i < length;) {
        UChar32 cp = 0;
        U8_NEXT(bytes, i, length, cp);
        if (cp < 0) {
            throw std::invalid_argument("modernvbert input text is not valid UTF-8");
        }
    }

    Impl::Output result{{}, max_tokens - 1U};
    result.ids.push_back(impl_->cls_token_id);

    // Match Hugging Face tokenizers AddedVocabulary order: extract non-normalized added tokens
    // first, then normalized added tokens on remaining spans, then ByteLevel BPE on ordinary text.
    Impl::split_added_tokens(text, impl_->non_normalized_added, result, [&](std::string_view span) {
        const auto normalized = impl_->normalize_nfc(span);
        Impl::split_added_tokens(
            normalized, impl_->normalized_added, result,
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

} // namespace trtmc::modernvbert
