/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace trtmc::anyflow {

inline constexpr std::size_t kPromptTokens = 512;

inline std::optional<int32_t> special_token(std::string_view surface) {
    if (surface == "<pad>")
        return 0;
    if (surface == "</s>")
        return 1;
    if (surface == "<s>")
        return 2;
    if (surface == "<unk>")
        return 3;
    constexpr std::string_view prefix = "<extra_id_";
    if (!surface.starts_with(prefix) || !surface.ends_with('>'))
        return std::nullopt;
    const auto digits = surface.substr(prefix.size(), surface.size() - prefix.size() - 1);
    if (digits.empty() || digits.size() > 3 || (digits.size() > 1 && digits.front() == '0'))
        return std::nullopt;
    unsigned number = 0;
    const auto [next, error] =
        std::from_chars(digits.data(), digits.data() + digits.size(), number);
    if (error != std::errc{} || next != digits.data() + digits.size() || number >= 300)
        return std::nullopt;
    return 256299 - static_cast<int32_t>(number);
}

template <class Encode>
std::vector<int32_t> prompt_ids(std::string_view clean_prompt, Encode encode) {
    std::vector<int32_t> ids;
    std::size_t chunk = 0;
    const auto append = [&](std::string_view text) {
        // Transformers' T5 pre-tokenizer separates words before applying Metaspace.
        auto start = text.find_first_not_of(' ');
        while (start != std::string_view::npos && ids.size() < kPromptTokens - 1) {
            const auto end = text.find(' ', start);
            const auto pieces = encode(text.substr(start, end - start));
            const auto count = std::min(pieces.size(), kPromptTokens - 1 - ids.size());
            ids.insert(ids.end(), pieces.begin(), pieces.begin() + count);
            if (end == std::string_view::npos)
                break;
            start = text.find_first_not_of(' ', end);
        }
    };
    for (std::size_t start = clean_prompt.find('<'); start != std::string_view::npos;
         start = clean_prompt.find('<', start + 1)) {
        // No supported literal is longer than "<extra_id_299>".
        const auto candidate = clean_prompt.substr(start, 14);
        const auto end = candidate.find('>');
        if (end == std::string_view::npos)
            continue;
        const auto token = special_token(candidate.substr(0, end + 1));
        if (!token)
            continue;
        append(clean_prompt.substr(chunk, start - chunk));
        if (ids.size() == kPromptTokens - 1)
            break;
        ids.push_back(*token);
        chunk = start + end + 1;
    }
    append(clean_prompt.substr(chunk));
    ids.push_back(1);
    return ids;
}

} // namespace trtmc::anyflow
