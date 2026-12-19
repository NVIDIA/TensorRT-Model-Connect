/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace trtmc::jetmoe {

constexpr std::int64_t kDefaultMaxNewTokens = 32;

inline std::size_t resolve_prefix_budget(std::int32_t capacity,
                                         std::optional<std::int64_t> explicit_max_new_tokens) {
    if (capacity < 2)
        throw std::invalid_argument("JetMoE capacity must be at least 2");
    if (explicit_max_new_tokens.has_value()) {
        const auto count = *explicit_max_new_tokens;
        if (count < 1 || count >= capacity)
            throw std::invalid_argument("JetMoE max_new_tokens is outside the profile");
        return static_cast<std::size_t>(capacity - count);
    }
    return static_cast<std::size_t>(capacity - 1);
}

inline std::int64_t resolve_max_new_tokens(std::int32_t capacity,
                                           std::optional<std::int64_t> explicit_max_new_tokens,
                                           std::size_t prefix_len) {
    if (prefix_len == 0 || prefix_len >= static_cast<std::size_t>(capacity))
        throw std::invalid_argument("JetMoE prefix exceeds the token budget");
    if (explicit_max_new_tokens.has_value()) {
        const auto count = *explicit_max_new_tokens;
        if (count < 1 ||
            prefix_len + static_cast<std::size_t>(count) > static_cast<std::size_t>(capacity))
            throw std::invalid_argument("JetMoE max_new_tokens is outside the profile");
        return count;
    }
    return std::min<std::int64_t>(kDefaultMaxNewTokens, static_cast<std::int64_t>(capacity) -
                                                            static_cast<std::int64_t>(prefix_len));
}

inline std::int32_t greedy_token(const float* logits, std::int32_t model_vocab_size) {
    if (logits == nullptr || model_vocab_size <= 0)
        throw std::invalid_argument("JetMoE requires a nonempty logits row");
    const auto* end = logits + model_vocab_size;
    if (std::any_of(logits, end, [](float value) { return !std::isfinite(value); }))
        throw std::runtime_error("Non-finite JetMoE logits");
    return static_cast<std::int32_t>(std::max_element(logits, end) - logits);
}

} // namespace trtmc::jetmoe
