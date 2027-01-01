/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::cpmant {

// The engine's KV-cache element type, from runtime.json "precision".
enum class CachePrecision { kFloat32, kFloat16 };

struct RuntimeConfig {
    std::int32_t vocab_size;
    std::int32_t num_layers;
    std::int32_t num_heads;
    std::int32_t head_dim;
    std::int32_t max_cache_length;
    std::int32_t prompt_length;
    std::int32_t bos_token_id;
    std::int32_t eos_token_id;
    CachePrecision cache_precision;
};

RuntimeConfig parse_runtime_config(std::string_view text);
std::vector<std::string> parse_vocabulary(std::string_view text, const RuntimeConfig& config);

} // namespace trtmc::cpmant
