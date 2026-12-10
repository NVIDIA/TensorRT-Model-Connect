/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/config.h"

#include <algorithm>
#include <array>

namespace trtmc::vaultgemma {

inline std::array<internal::ConfigField, 1> generation_fields(std::int32_t capacity) {
    // Reserve at least one slot for the prefix, including BOS for empty text.
    const auto count = std::min<std::int64_t>(32, capacity - 1);
    return {{{"max_new_tokens", internal::ConfigKind::I64, count, "Maximum generated tokens"}}};
}

} // namespace trtmc::vaultgemma
