/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace trtmc::cohere2_moe {

inline std::size_t prefix_budget(std::int64_t profile, std::optional<std::int64_t> requested) {
    const auto reserve = requested.value_or(1);
    if (reserve < 1 || reserve >= profile)
        throw std::invalid_argument("Cohere2 MoE generation length exceeds its profile");
    return static_cast<std::size_t>(profile - reserve);
}

inline std::int64_t generation_limit(std::int64_t profile, std::size_t prefix_size,
                                     std::optional<std::int64_t> requested) {
    return requested.value_or(
        std::min<std::int64_t>(32, profile - static_cast<std::int64_t>(prefix_size)));
}

inline std::int32_t greedy_id(const float* logits, std::int32_t vocabulary_size) {
    return static_cast<std::int32_t>(std::max_element(logits, logits + vocabulary_size) - logits);
}

} // namespace trtmc::cohere2_moe
