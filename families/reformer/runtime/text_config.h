/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/reformer/runtime/sampler.h"
#include "trtmc/internal/config.h"

#include <cstdint>

namespace trtmc::reformer {

Span<const internal::ConfigField> text_config_fields();

struct TextConfig {
    std::int64_t max_new_tokens{0};
    SamplingParams sampling;
};

TextConfig parse_text_config(internal::ConfigView supplied, std::int32_t capacity);

} // namespace trtmc::reformer
