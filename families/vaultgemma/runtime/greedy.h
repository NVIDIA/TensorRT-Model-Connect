/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace trtmc::vaultgemma {

inline std::int32_t greedy_token(const float* logits, std::int32_t model_vocab_size) {
    if (logits == nullptr || model_vocab_size <= 0)
        throw std::invalid_argument("VaultGemma requires a nonempty logits row");
    const auto* end = logits + model_vocab_size;
    if (std::any_of(logits, end, [](float value) { return !std::isfinite(value); }))
        throw std::runtime_error("Non-finite VaultGemma logits");
    return static_cast<std::int32_t>(std::max_element(logits, end) - logits);
}

} // namespace trtmc::vaultgemma
