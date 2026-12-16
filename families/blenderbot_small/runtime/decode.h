/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/span.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace trtmc::blenderbot_small {

using NextLogits = std::function<Span<const float>(const std::vector<std::int32_t>&)>;

inline void block_repeated_ngram(const std::vector<std::int32_t>& prefix, std::size_t ngram_size,
                                 std::vector<bool>& blocked) {
    if (ngram_size == 0 || ngram_size > prefix.size())
        return;
    const auto suffix = prefix.end() - static_cast<std::ptrdiff_t>(ngram_size - 1);
    for (std::size_t offset = 0; offset + ngram_size <= prefix.size(); ++offset) {
        if (std::equal(suffix, prefix.end(), prefix.begin() + offset))
            blocked[prefix[offset + ngram_size - 1]] = true;
    }
}

inline std::vector<std::int32_t>
greedy_generate(std::int32_t decoder_start_token_id, std::int32_t eos_token_id,
                std::optional<std::int32_t> forced_eos_token_id, std::size_t max_new_tokens,
                std::int32_t vocab_size, std::size_t min_length, std::size_t ngram_size,
                const NextLogits& forward) {
    std::vector<std::int32_t> prefix{decoder_start_token_id};
    prefix.reserve(max_new_tokens + 1);
    std::vector<bool> blocked(vocab_size);

    for (std::size_t step = 0; step < max_new_tokens; ++step) {
        std::int32_t next = -1;
        if (forced_eos_token_id && step + 1 == max_new_tokens) {
            next = *forced_eos_token_id;
        } else {
            const auto logits = forward(prefix);
            if (logits.size() != static_cast<std::size_t>(vocab_size))
                throw std::runtime_error(
                    "BlenderBot Small decoder returned unexpected logits width");
            std::fill(blocked.begin(), blocked.end(), false);
            if (prefix.size() < min_length)
                blocked[eos_token_id] = true;
            block_repeated_ngram(prefix, ngram_size, blocked);
            float best = -std::numeric_limits<float>::infinity();
            for (std::int32_t id = 0; id < vocab_size; ++id) {
                const float score = logits[static_cast<std::size_t>(id)];
                if (!std::isfinite(score))
                    throw std::runtime_error("BlenderBot Small decoder produced non-finite logits");
                if (!blocked[id] && score > best) {
                    best = score;
                    next = id;
                }
            }
            if (next < 0)
                throw std::runtime_error(
                    "BlenderBot Small generation masked the entire vocabulary");
        }
        prefix.push_back(next);
        if (next == eos_token_id)
            break;
    }
    return {prefix.begin() + 1, prefix.end()};
}

} // namespace trtmc::blenderbot_small
