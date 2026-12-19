/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

namespace trtmc::ctrl {

struct RuntimeConfig {
    std::int32_t vocab_size;
    std::int32_t num_layers;
    std::int32_t num_heads;
    std::int32_t head_dim;
    std::int32_t max_cache_length;
    std::vector<std::int32_t> eos_token_ids;
};

RuntimeConfig parse_runtime_config(std::string_view text);

} // namespace trtmc::ctrl
