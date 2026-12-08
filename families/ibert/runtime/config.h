/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace trtmc::ibert {

struct RuntimeConfig {
    std::int32_t sequence_length = 0;
    std::int32_t vocab_size = 0;
    std::int32_t max_position_embeddings = 0;
    std::int32_t pad_token_id = 0;
    std::int32_t bos_token_id = 0;
    std::int32_t eos_token_id = 0;
    std::int32_t mask_token_id = 0;
    std::string vocabulary_id;
};

RuntimeConfig parse_runtime_config(std::string_view json_text);

} // namespace trtmc::ibert
