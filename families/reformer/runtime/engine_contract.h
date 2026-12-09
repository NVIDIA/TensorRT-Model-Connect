/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/runtime/trt_module.h"

#include <cstdint>

namespace trtmc::reformer {

struct EngineShape {
    std::int32_t vocab_size;
    std::int32_t num_layers;
    std::int32_t num_heads;
    std::int32_t head_dim;
    std::int32_t max_cache_length;
};

// Verify exact tensor inventory, dtypes, shapes, and optimization profile bounds before first use.
void validate_engine(const EngineShape& shape, const ITrtModule& module, std::int64_t max_tokens);

} // namespace trtmc::reformer
