/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/span.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <vector>

namespace trtmc::plbart {

using NextLogits = std::function<Span<const float>(const std::vector<std::int32_t>&)>;

inline std::vector<std::int32_t>
greedy_generate(std::int32_t decoder_start_token_id, std::int32_t eos_token_id,
                std::optional<std::int32_t> forced_eos_token_id, std::size_t max_new_tokens,
                std::int32_t vocab_size, const NextLogits& forward) {
    if (vocab_size <= 0)
        throw std::invalid_argument("PLBART vocab_size must be positive");
    if (max_new_tokens == 0)
        return {};

    std::vector<std::int32_t> prefix;
    prefix.reserve(max_new_tokens + 1);
    prefix.push_back(decoder_start_token_id);

    std::vector<std::int32_t> generated;
    generated.reserve(max_new_tokens);

    for (std::size_t step = 0; step < max_new_tokens; ++step) {
        std::int32_t next_id = 0;
        if (forced_eos_token_id.has_value() && step + 1 == max_new_tokens) {
            next_id = *forced_eos_token_id;
        } else {
            const auto logits = forward(prefix);
            if (logits.size() != static_cast<std::size_t>(vocab_size))
                throw std::runtime_error("PLBART decoder returned unexpected logits width");
            float best_score = logits[0];
            if (!std::isfinite(best_score))
                throw std::runtime_error("PLBART decoder produced non-finite logits");
            std::int32_t best_id = 0;
            for (std::int32_t id = 1; id < vocab_size; ++id) {
                const float score = logits[static_cast<std::size_t>(id)];
                if (!std::isfinite(score))
                    throw std::runtime_error("PLBART decoder produced non-finite logits");
                if (score > best_score) {
                    best_score = score;
                    best_id = id;
                }
            }
            next_id = best_id;
        }
        generated.push_back(next_id);
        prefix.push_back(next_id);
        if (next_id == eos_token_id)
            break;
    }

    return generated;
}

} // namespace trtmc::plbart
