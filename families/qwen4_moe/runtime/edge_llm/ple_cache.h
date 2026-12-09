/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::qwen4_moe::edge_llm {

// The single-request Qwen4 profile can touch at most one lexical row per head per
// input token; speculative verification also fits the input profile. Slot zero is padding.
inline int32_t lexical_cache_slots(const nlohmann::json& pool, int32_t input_limit) {
    constexpr int64_t bound = std::numeric_limits<int32_t>::max();
    const auto dimension = [&](const char* name) {
        const auto& value = pool.at(name);
        if (!value.is_number_integer() || value < 1 || value >= bound)
            throw std::runtime_error("Invalid Qwen4 lexical table geometry");
        return value.get<int64_t>();
    };
    if (input_limit < 1)
        throw std::runtime_error("Invalid Qwen4 lexical input capacity");
    const int64_t rows = dimension("row_count");
    const int64_t heads = dimension("heads");
    return static_cast<int32_t>(1 + std::min(rows, heads * input_limit));
}

} // namespace trtmc::qwen4_moe::edge_llm
