/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace trtmc::nanbeige {

inline std::int32_t greedy_token(const float* logits, std::int32_t vocab_size) {
    if (logits == nullptr || vocab_size <= 0)
        throw std::invalid_argument("Nanbeige requires a nonempty logits row");
    const auto* end = logits + vocab_size;
    if (std::any_of(logits, end, [](float value) { return !std::isfinite(value); }))
        throw std::runtime_error("Non-finite Nanbeige logits");
    return static_cast<std::int32_t>(std::max_element(logits, end) - logits);
}

inline std::int32_t select_next_token(const float* logits, std::int32_t model_vocab_size,
                                      std::int32_t tokenizer_vocab_size) {
    if (tokenizer_vocab_size <= 0 || tokenizer_vocab_size > model_vocab_size)
        throw std::invalid_argument("Invalid Nanbeige tokenizer vocabulary bound");
    return greedy_token(logits, tokenizer_vocab_size);
}

} // namespace trtmc::nanbeige
