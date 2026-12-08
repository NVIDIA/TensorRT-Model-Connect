/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/musicflamingo/runtime/frontend.h"
#include "trtmc/runtime/tensor.h"

#include <cstdint>
#include <string>
#include <vector>

namespace trtmc::musicflamingo {

struct RuntimeConfig {
    FrontendConfig frontend;
    DType dtype{DType::kBFloat16};
    std::int64_t audio_tokens{0};
    std::int32_t audio_token_id{-1};
    std::int32_t audio_bos_token_id{-1};
    std::int32_t audio_eos_token_id{-1};
    std::string system_message;
    std::int64_t hidden_size{0};
    std::int64_t vocab_size{0};
    std::int64_t num_hidden_layers{0};
    std::int64_t kv_width{0};
    std::int64_t capacity{0};
    std::int64_t prefill_rows{0};
    std::vector<std::int32_t> eos_token_ids;
};

// The bundle's runtime.json. Every integer field must be a JSON integer within its range (no
// fraction, no wrap-around).
RuntimeConfig parse_runtime_config(const std::vector<char>& json);

} // namespace trtmc::musicflamingo
