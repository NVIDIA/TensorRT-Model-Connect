/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/hunyuan_video1_5/runtime/tokenizer.h"

#include "families/hunyuan_video1_5/runtime/json_config.h"

#include <algorithm>
#include <memory>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/unistr.h>
#include <unicode/utf8.h>
#include <unordered_set>

namespace trtmc::hunyuan_video1_5 {
namespace {

std::string as_utf8(const icu::UnicodeString& input) {
    std::string result;
    input.toUTF8String(result);
    return result;
}

icu::UnicodeString as_unicode(std::string_view text) {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    for (std::int32_t cursor = 0, size = static_cast<std::int32_t>(text.size()); cursor < size;) {
        UChar32 cp = 0;
        U8_NEXT(bytes, cursor, size, cp);
        if (cp < 0)
            throw std::invalid_argument("HunyuanVideo 1.5 prompts must be valid UTF-8");
    }
    return icu::UnicodeString::fromUTF8(
        icu::StringPiece(text.data(), static_cast<std::int32_t>(text.size())));
}

std::vector<AddedToken> special_tokens(const nlohmann::json& source, int vocab_size,
                                       bool allow_normalized) {
    if (!source.is_array())
        throw std::invalid_argument("HunyuanVideo 1.5 special tokens must be a JSON array");
    std::vector<AddedToken> values;
    std::unordered_set<std::int32_t> seen_ids;
    std::unordered_set<std::string> seen_literals;
    for (const auto& entry : source) {
        if (entry.contains("single_word") && entry.at("single_word").get<bool>())
            throw std::invalid_argument("HunyuanVideo 1.5 does not support single_word tokens");
        if (!allow_normalized && entry.contains("normalized") && entry.at("normalized").get<bool>())
            throw std::invalid_argument("HunyuanVideo 1.5 Qwen does not support normalized tokens");
        AddedToken token{entry.at("content").get<std::string>(),
                         nonnegative_integer<std::int32_t>(entry.at("id"), "added token id"),
                         entry.at("lstrip").get<bool>(), entry.at("rstrip").get<bool>()};
        if (token.text.empty() || token.id >= vocab_size || !seen_ids.insert(token.id).second ||
            !seen_literals.insert(token.text).second)
            throw std::invalid_argument("HunyuanVideo 1.5 added token invalid or duplicated");
        values.push_back(std::move(token));
    }
    return values;
}

void strip_left(std::string_view& chunk) {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(chunk.data());
    std::int32_t trimmed = 0;
    for (std::int32_t cursor = 0, size = static_cast<std::int32_t>(chunk.size()); cursor < size;) {
        UChar32 cp = 0;
        U8_NEXT(bytes, cursor, size, cp);
        if (!u_isUWhiteSpace(cp))
            break;
        trimmed = cursor;
    }
    chunk.remove_prefix(static_cast<std::size_t>(trimmed));
}

void strip_right(std::string_view& chunk) {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(chunk.data());
    std::int32_t trimmed = static_cast<std::int32_t>(chunk.size());
    for (std::int32_t cursor = trimmed; cursor > 0;) {
        UChar32 cp = 0;
        U8_PREV(bytes, 0, cursor, cp);
        if (!u_isUWhiteSpace(cp))
            break;
        trimmed = cursor;
    }
    chunk = chunk.substr(0, static_cast<std::size_t>(trimmed));
}

template <class Append>
std::vector<std::int32_t> split_special(std::string_view text,
                                        const std::vector<AddedToken>& specials, Append append) {
    std::vector<std::int32_t> ids;
    while (!text.empty()) {
        const AddedToken* best = nullptr;
        std::size_t offset = text.size();
        for (const auto& token : specials) {
            const auto pos = text.find(token.text);
            if (pos < offset ||
                (best != nullptr && pos == offset && token.text.size() > best->text.size())) {
                best = &token;
                offset = pos;
            }
        }
        auto ordinary = text.substr(0, offset);
        if (best != nullptr && best->lstrip)
            strip_right(ordinary);
        append(ids, ordinary);
        if (best == nullptr)
            break;
        ids.push_back(best->id);
        text.remove_prefix(offset + best->text.size());
        if (best->rstrip)
            strip_left(text);
    }
    return ids;
}

} // namespace

Tokenizer::Tokenizer(const nlohmann::json& description, int text_vocab, int glyph_vocab)
    : text_special_(special_tokens(description.at("text_special"), text_vocab, false)),
      glyph_special_(special_tokens(description.at("glyph_special"), glyph_vocab, true)),
      text_pad_(nonnegative_integer<std::int32_t>(description.at("text_pad"), "pad id")) {
    const auto& vocabulary = description.at("vocab");
    if (!vocabulary.is_object() || vocabulary.size() > static_cast<std::size_t>(text_vocab) ||
        text_pad_ >= text_vocab || glyph_vocab <= 258)
        throw std::invalid_argument("Invalid HunyuanVideo 1.5 tokenizer vocabulary");
    std::map<std::string, std::int32_t> vocab;
    std::vector<std::string> id_to_token(vocabulary.size());
    std::vector<bool> seen(vocabulary.size());
    for (const auto& [token, value] : vocabulary.items()) {
        const auto id = nonnegative_integer<std::int32_t>(value, "vocab id");
        if (static_cast<std::size_t>(id) >= seen.size() || seen[static_cast<std::size_t>(id)])
            throw std::invalid_argument("Invalid or duplicate HunyuanVideo 1.5 vocabulary id");
        seen[static_cast<std::size_t>(id)] = true;
        id_to_token[static_cast<std::size_t>(id)] = token;
        vocab.emplace(token, id);
    }
    for (const auto& token : text_special_) {
        if (static_cast<std::size_t>(token.id) < id_to_token.size() &&
            id_to_token[static_cast<std::size_t>(token.id)] != token.text)
            throw std::invalid_argument(
                "HunyuanVideo 1.5 added token id collides with base vocabulary");
    }

    int extra = 0;
    for (std::size_t byte = 0; byte < bytes_.size(); ++byte) {
        const bool direct =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        const auto code = direct ? static_cast<int>(byte) : 256 + extra++;
        bytes_[byte] = vocab.at(as_utf8(icu::UnicodeString(static_cast<UChar32>(code))));
    }
    const auto& merges = description.at("merges");
    if (!merges.is_array())
        throw std::invalid_argument("Invalid HunyuanVideo 1.5 merges array");
    int rank = 0;
    for (const auto& merge : merges) {
        if (!merge.is_array() || merge.size() != 2)
            throw std::invalid_argument("Invalid HunyuanVideo 1.5 merge pair");
        const auto first = merge.at(0).get<std::string>();
        const auto second = merge.at(1).get<std::string>();
        const auto pair = std::make_pair(vocab.at(first), vocab.at(second));
        const auto value = std::make_pair(rank++, vocab.at(first + second));
        if (!merges_.emplace(pair, value).second)
            throw std::invalid_argument("Duplicate HunyuanVideo 1.5 merge pair");
    }
}

std::vector<std::int32_t> Tokenizer::bpe(std::string_view ordinary) const {
    static const auto pattern = [] {
        UErrorCode status = U_ZERO_ERROR;
        const auto expression = icu::UnicodeString::fromUTF8(
            R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)");
        std::unique_ptr<icu::RegexPattern> compiled(
            icu::RegexPattern::compile(expression, 0, status));
        if (U_FAILURE(status) || !compiled)
            throw std::runtime_error("Failed to compile HunyuanVideo 1.5 tokenizer regex");
        return compiled;
    }();
    UErrorCode status = U_ZERO_ERROR;
    const auto unicode = as_unicode(ordinary);
    const std::unique_ptr<icu::RegexMatcher> matcher(pattern->matcher(unicode, status));
    if (U_FAILURE(status) || !matcher)
        throw std::runtime_error("Failed to initialize HunyuanVideo 1.5 tokenizer matcher");
    std::vector<std::int32_t> encoded;
    while (matcher->find(status)) {
        std::vector<std::int32_t> ids;
        for (unsigned char byte : as_utf8(matcher->group(status)))
            ids.push_back(bytes_[byte]);
        const auto end = ids.size();
        if (end == 0)
            continue;
        std::vector<std::size_t> next(end), previous(end, end), version(end);
        for (std::size_t i = 0; i < end; ++i) {
            next[i] = i + 1;
            if (i > 0)
                previous[i] = i - 1;
        }
        using Entry = std::tuple<int, std::size_t, std::size_t, std::size_t, std::int32_t>;
        std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
        auto push = [&](std::size_t left) {
            if (left == end || next[left] == end)
                return;
            const auto right = next[left];
            const auto found = merges_.find({ids[left], ids[right]});
            if (found != merges_.end())
                queue.emplace(found->second.first, left, version[left], version[right],
                              found->second.second);
        };
        for (std::size_t i = 0; i < end; ++i)
            push(i);
        while (!queue.empty()) {
            const auto [rank, left, left_version, right_version, replacement] = queue.top();
            queue.pop();
            const auto right = next[left];
            if (right == end || version[left] != left_version || version[right] != right_version)
                continue;
            ids[left] = replacement;
            ++version[left];
            ++version[right];
            next[left] = next[right];
            next[right] = end;
            if (next[left] != end)
                previous[next[left]] = left;
            push(left);
            push(previous[left]);
        }
        for (std::size_t i = 0; i < end; i = next[i])
            encoded.push_back(ids[i]);
    }
    if (U_FAILURE(status))
        throw std::runtime_error("HunyuanVideo 1.5 tokenizer matching failed");
    return encoded;
}

TokenBatch Tokenizer::text(std::string_view prompt, std::size_t tokens) const {
    const std::string_view user_content = prompt.empty() ? std::string_view(" ") : prompt;
    const std::string framed =
        std::string(kPromptPrefix) + std::string(user_content) + std::string(kPromptSuffix);
    UErrorCode status = U_ZERO_ERROR;
    const auto* nfc = icu::Normalizer2::getNFCInstance(status);
    if (U_FAILURE(status) || !nfc)
        throw std::runtime_error("HunyuanVideo 1.5 NFC normalizer is unavailable");
    // Validate UTF-8 up front, then split literal non-normalized special tokens before NFC
    // normalization of ordinary text segments (matching HuggingFace tokenizers).
    (void)as_unicode(framed);
    auto ids = split_special(framed, text_special_, [&](auto& result, std::string_view plain) {
        if (!plain.empty()) {
            UErrorCode norm_status = U_ZERO_ERROR;
            const auto normalized = as_utf8(nfc->normalize(as_unicode(plain), norm_status));
            if (U_FAILURE(norm_status))
                throw std::runtime_error("HunyuanVideo 1.5 prompt normalization failed");
            const auto piece = bpe(normalized);
            result.insert(result.end(), piece.begin(), piece.end());
        }
    });
    if (ids.size() <= static_cast<std::size_t>(kPrefixTokens))
        throw std::runtime_error("HunyuanVideo 1.5 tokenizer did not preserve the prompt prefix");
    const auto valid = std::min(tokens, ids.size() - static_cast<std::size_t>(kPrefixTokens));
    ids.resize(static_cast<std::size_t>(kPrefixTokens) + tokens, text_pad_);
    std::vector<float> mask(tokens, 0.0F);
    std::fill_n(mask.begin(), valid, 1.0F);
    return {std::move(ids), std::move(mask)};
}

std::string glyph_text(std::string_view prompt) {
    // Matches Diffusers extract_glyph_texts: re.findall(r'"(.*?)"|“(.*?)”', prompt)
    // where Python '.' excludes only LF ('\n'), followed by order-preserving deduplication.
    static const auto pattern = [] {
        UErrorCode status = U_ZERO_ERROR;
        const auto expression =
            icu::UnicodeString::fromUTF8("\"([^\\n]*?)\"|\xE2\x80\x9C([^\\n]*?)\xE2\x80\x9D");
        std::unique_ptr<icu::RegexPattern> compiled(
            icu::RegexPattern::compile(expression, 0, status));
        if (U_FAILURE(status) || !compiled)
            throw std::runtime_error("Failed to compile HunyuanVideo 1.5 glyph regex");
        return compiled;
    }();
    UErrorCode status = U_ZERO_ERROR;
    const auto unicode = as_unicode(prompt);
    const std::unique_ptr<icu::RegexMatcher> matcher(pattern->matcher(unicode, status));
    if (U_FAILURE(status) || !matcher)
        throw std::runtime_error("Failed to initialize HunyuanVideo 1.5 glyph matcher");

    std::vector<std::string> unique;
    std::unordered_set<std::string> seen;
    while (matcher->find(status)) {
        std::string extracted;
        if (matcher->start(1, status) >= 0) {
            extracted = as_utf8(matcher->group(1, status));
        } else if (matcher->start(2, status) >= 0) {
            extracted = as_utf8(matcher->group(2, status));
        }
        if (U_FAILURE(status))
            throw std::runtime_error("HunyuanVideo 1.5 glyph extraction failed");
        if (seen.insert(extracted).second)
            unique.push_back(std::move(extracted));
    }
    if (U_FAILURE(status))
        throw std::runtime_error("HunyuanVideo 1.5 glyph matching failed");
    if (unique.empty())
        return {};
    std::string formatted;
    for (std::size_t i = 0; i < unique.size(); ++i) {
        if (i > 0)
            formatted += ". ";
        formatted += "Text \"";
        formatted += unique[i];
        formatted += "\"";
    }
    formatted += ". ";
    return formatted;
}

TokenBatch Tokenizer::glyph(std::string_view prompt) const {
    const auto content = glyph_text(prompt);
    TokenBatch batch;
    batch.mask.resize(static_cast<std::size_t>(kGlyphTokens), 0.0F);
    if (content.empty())
        return batch;
    batch.ids = split_special(content, glyph_special_, [](auto& ids, std::string_view plain) {
        for (unsigned char byte : plain)
            ids.push_back(static_cast<std::int32_t>(byte) + 3);
    });
    if (batch.ids.size() >= static_cast<std::size_t>(kGlyphTokens))
        batch.ids.resize(static_cast<std::size_t>(kGlyphTokens) - 1);
    if (batch.ids.empty() || batch.ids.back() != 1)
        batch.ids.push_back(1);
    std::fill_n(batch.mask.begin(), batch.ids.size(), 1.0F);
    batch.ids.resize(static_cast<std::size_t>(kGlyphTokens), 0);
    return batch;
}

} // namespace trtmc::hunyuan_video1_5
