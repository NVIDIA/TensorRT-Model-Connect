/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Adapted from diffusers GlmImagePipeline and transformers ByT5/T5; see NOTICE.
#include "families/glm_image/runtime/glyph_tokenizer.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace trtmc::glm_image {
namespace {

void collect_delimited(std::string_view text, std::string_view open, std::string_view close,
                       std::vector<std::string>& out) {
    // Matches re.findall(f"{open}([^{open}{close}]*){close}", text) in linear time.
    if (open == close) {
        std::size_t pos = 0;
        while (pos < text.size()) {
            const std::size_t start = text.find(open, pos);
            if (start == std::string_view::npos)
                break;
            const std::size_t content_start = start + open.size();
            const std::size_t end = text.find(close, content_start);
            if (end == std::string_view::npos)
                break;
            out.emplace_back(text.substr(content_start, end - content_start));
            pos = end + close.size();
        }
        return;
    }

    // Asymmetric delimiters: strict O(N) scan — each cursor only searches forward when passed.
    std::size_t pos = 0;
    std::size_t active_content = std::string_view::npos;
    std::size_t next_open = text.find(open, 0);
    std::size_t next_close = text.find(close, 0);
    while (next_open != std::string_view::npos || next_close != std::string_view::npos) {
        if (next_open != std::string_view::npos &&
            (next_close == std::string_view::npos || next_open < next_close)) {
            active_content = next_open + open.size();
            pos = active_content;
            next_open = text.find(open, pos);
            if (next_close != std::string_view::npos && next_close < pos)
                next_close = text.find(close, pos);
        } else {
            if (active_content != std::string_view::npos) {
                out.emplace_back(text.substr(active_content, next_close - active_content));
                active_content = std::string_view::npos;
            }
            pos = next_close + close.size();
            next_close = text.find(close, pos);
            if (next_open != std::string_view::npos && next_open < pos)
                next_open = text.find(open, pos);
        }
    }
}

struct SpecialToken {
    std::string text;
    std::int32_t id;
};

std::vector<SpecialToken> byt5_special_tokens(std::int32_t vocab_size) {
    if (vocab_size < 259 || vocab_size > 4096)
        throw std::invalid_argument("ByT5 vocab_size must be in [259, 4096]");
    // ByT5 special tokens: <pad>=0, </s>=1, <unk>=2, <extra_id_i>=259+i.
    std::vector<SpecialToken> list;
    list.reserve(static_cast<std::size_t>(vocab_size - 256));
    list.push_back({"<pad>", 0});
    list.push_back({"</s>", 1});
    list.push_back({"<unk>", 2});
    for (std::int32_t id = 259; id < vocab_size; ++id)
        list.push_back({"<extra_id_" + std::to_string(id - 259) + ">", id});
    // Sort longest first so <extra_id_10> matches before <extra_id_1>.
    std::sort(list.begin(), list.end(), [](const SpecialToken& a, const SpecialToken& b) {
        return a.text.size() != b.text.size() ? a.text.size() > b.text.size() : a.text < b.text;
    });
    return list;
}

} // namespace

std::vector<std::string> extract_glyph_texts(std::string_view prompt) {
    std::vector<std::string> matches;
    collect_delimited(prompt, "'", "'", matches);
    // U+201C (\xE2\x80\x9C) and U+201D (\xE2\x80\x9D)
    collect_delimited(prompt, "\xE2\x80\x9C", "\xE2\x80\x9D", matches);
    collect_delimited(prompt, "\"", "\"", matches);
    // U+300C (\xE3\x80\x8C) and U+300D (\xE3\x80\x8D)
    collect_delimited(prompt, "\xE3\x80\x8C", "\xE3\x80\x8D", matches);
    if (matches.empty())
        matches.emplace_back("");
    return matches;
}

std::vector<std::int32_t> encode_byt5_string(std::string_view text,
                                             std::int32_t max_sequence_length,
                                             std::int32_t vocab_size) {
    if (max_sequence_length < 1)
        throw std::invalid_argument("ByT5 max_sequence_length must be >= 1");
    const auto& specials = byt5_special_tokens(vocab_size);
    const std::size_t max_content = static_cast<std::size_t>(max_sequence_length - 1);

    std::vector<std::int32_t> ids;
    ids.reserve(
        std::min<std::size_t>(text.size() + 1, static_cast<std::size_t>(max_sequence_length)));

    std::size_t pos = 0;
    while (pos < text.size() && ids.size() < max_content) {
        const SpecialToken* matched = nullptr;
        for (const auto& sp : specials) {
            if (sp.id >= vocab_size)
                continue;
            if (text.compare(pos, sp.text.size(), sp.text) == 0) {
                matched = &sp;
                break;
            }
        }
        if (matched != nullptr) {
            ids.push_back(matched->id);
            pos += matched->text.size();
        } else {
            const auto byte = static_cast<unsigned char>(text[pos]);
            ids.push_back(static_cast<std::int32_t>(byte) + 3);
            ++pos;
        }
    }
    if (ids.empty() || ids.back() != 1)
        ids.push_back(1); // ByT5._add_eos_if_not_present
    return ids;
}

std::vector<std::vector<std::int32_t>> encode_glyph_prompt(std::string_view prompt,
                                                           std::int32_t max_sequence_length,
                                                           std::int32_t vocab_size,
                                                           std::int32_t pad_token_id) {
    const auto texts = extract_glyph_texts(prompt);
    const bool add_leading_pad = ((texts.size() + 1u) % 2u) == 1u;
    std::vector<std::vector<std::int32_t>> result;
    result.reserve(texts.size());
    for (const auto& span : texts) {
        auto ids = encode_byt5_string(span, max_sequence_length, vocab_size);
        if (add_leading_pad)
            ids.insert(ids.begin(), pad_token_id);
        result.push_back(std::move(ids));
    }
    return result;
}

std::vector<std::int32_t> compute_t5_relative_buckets(std::int32_t seq_len,
                                                      std::int32_t num_buckets,
                                                      std::int32_t max_distance) {
    if (seq_len <= 0 || num_buckets < 4 || (num_buckets % 4) != 0 ||
        max_distance <= num_buckets / 4)
        throw std::invalid_argument("invalid T5 relative bucket parameters");

    const std::int32_t half_buckets = num_buckets / 2;
    const std::int32_t max_exact = half_buckets / 2;
    const double log_denom =
        std::log(static_cast<double>(max_distance) / static_cast<double>(max_exact));
    const double bucket_span = static_cast<double>(half_buckets - max_exact);

    std::vector<std::int32_t> buckets(static_cast<std::size_t>(seq_len) *
                                      static_cast<std::size_t>(seq_len));
    for (std::int32_t q = 0; q < seq_len; ++q) {
        for (std::int32_t k = 0; k < seq_len; ++k) {
            const std::int32_t rel = k - q;
            std::int32_t bucket = (rel > 0) ? half_buckets : 0;
            const std::int32_t dist = rel < 0 ? -rel : rel;
            if (dist < max_exact) {
                bucket += dist;
            } else {
                const double ratio = static_cast<double>(dist) / static_cast<double>(max_exact);
                const auto val = max_exact + static_cast<std::int32_t>(std::log(ratio) / log_denom *
                                                                       bucket_span);
                bucket += std::min(val, half_buckets - 1);
            }
            buckets[static_cast<std::size_t>(q) * static_cast<std::size_t>(seq_len) +
                    static_cast<std::size_t>(k)] = bucket;
        }
    }
    return buckets;
}

} // namespace trtmc::glm_image
