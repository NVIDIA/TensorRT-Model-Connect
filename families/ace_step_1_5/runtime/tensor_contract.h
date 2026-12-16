/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace trtmc::ace_step_1_5 {

inline void require_finite(const float* values, std::size_t count, const char* name) {
    if (values == nullptr)
        throw std::runtime_error(std::string("ACE-Step 1.5 engine returned null output: ") + name);
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(values[i]))
            throw std::runtime_error(
                std::string("ACE-Step 1.5 engine returned non-finite output: ") + name);
    }
}

inline void require_tensors(const std::vector<TensorInfo>& actual,
                            std::initializer_list<TensorInfo> expected) {
    if (actual.size() != expected.size())
        throw std::runtime_error("ACE-Step 1.5 engine tensor count does not match its contract");
    for (const auto& wanted : expected) {
        const auto entry = std::find_if(actual.begin(), actual.end(), [&](const auto& value) {
            return value.name == wanted.name;
        });
        if (entry == actual.end() || entry->dtype != wanted.dtype || entry->shape != wanted.shape ||
            entry->is_input != wanted.is_input)
            throw std::runtime_error("Invalid ACE-Step 1.5 engine tensor: " + wanted.name);
    }
}

} // namespace trtmc::ace_step_1_5
