/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/blenderbot_small/runtime/decode.h"

#include <array>
#include <iostream>
#include <limits>

using trtmc::Span;
using trtmc::blenderbot_small::greedy_generate;

int main() {
    std::array<float, 5> logits{0.0f, 0.0f, 5.0f, 4.0f, 3.0f};
    const auto forward = [&](const auto&) {
        return Span<const float>(logits.data(), logits.size());
    };
    if (greedy_generate(1, 2, 2, 8, 5, 4, 2, forward) != std::vector<std::int32_t>{3, 3, 4, 2}) {
        std::cerr << "Expected minimum decoder length and repeated bigram blocking\n";
        return 1;
    }
    if (greedy_generate(1, 2, 2, 2, 5, 4, 2, forward) != std::vector<std::int32_t>{3, 2}) {
        std::cerr << "Expected forced EOS to take precedence at the output cap\n";
        return 1;
    }
    logits[0] = std::numeric_limits<float>::quiet_NaN();
    try {
        (void)greedy_generate(1, 2, 2, 3, 5, 4, 2, forward);
    } catch (const std::runtime_error&) {
        return 0;
    }
    std::cerr << "Non-finite logits must fail the request\n";
    return 1;
}
