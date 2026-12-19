/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <string_view>

namespace trtmc::deepseek_vl {

struct RuntimeConfig {
    std::int32_t capacity;
    std::int32_t default_output_tokens;
};

RuntimeConfig parse_runtime_config(std::string_view document);

} // namespace trtmc::deepseek_vl
