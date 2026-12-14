/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>

namespace trtmc::clvp {
inline bool matches_engine_shape(const std::vector<std::int64_t>& actual,
                                 const std::vector<std::int64_t>& expected) {
    if (actual.size() != expected.size())
        return false;
    for (std::size_t axis = 0; axis < expected.size(); ++axis) {
        if (expected[axis] != -1 && actual[axis] != expected[axis])
            return false;
        if (expected[axis] == -1 && (actual[axis] < -1 || actual[axis] == 0))
            return false;
    }
    return true;
}
} // namespace trtmc::clvp
