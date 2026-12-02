/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <cstdint>

namespace trtmc::cohere2_moe {

inline std::int32_t greedy_id(const float* logits, std::int32_t vocabulary_size) {
    return static_cast<std::int32_t>(std::max_element(logits, logits + vocabulary_size) - logits);
}

} // namespace trtmc::cohere2_moe
