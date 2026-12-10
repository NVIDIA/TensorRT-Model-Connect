/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/tensor.h"

#include <algorithm>
#include <initializer_list>
#include <stdexcept>

namespace trtmc::ace_step {

inline void require_tensors(const std::vector<TensorInfo>& actual,
                            std::initializer_list<TensorInfo> expected) {
    if (actual.size() != expected.size())
        throw std::runtime_error("ACE-Step engine tensor count does not match its contract");
    for (const auto& wanted : expected) {
        const auto entry = std::find_if(actual.begin(), actual.end(), [&](const auto& value) {
            return value.name == wanted.name;
        });
        if (entry == actual.end() || entry->dtype != wanted.dtype || entry->shape != wanted.shape ||
            entry->is_input != wanted.is_input)
            throw std::runtime_error("Invalid ACE-Step engine tensor: " + wanted.name);
    }
}

} // namespace trtmc::ace_step
