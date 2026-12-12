/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/prophetnet/runtime/search.h"

#include <array>
#include <limits>
#include <stdexcept>

using trtmc::Span;
using trtmc::prophetnet::generate;
using trtmc::prophetnet::Tokens;

int main() {
    const auto repeated = [](const Tokens&) {
        static constexpr std::array<float, 4> logits{-10, -5, 10, 3};
        return Span<const float>{logits.data(), logits.size()};
    };
    if (generate(1, 1, 4, 4, 1, repeated) != Tokens{2, 2, 2, 3})
        return 1;

    const auto extreme = [](const Tokens&) {
        constexpr auto limit = std::numeric_limits<float>::max();
        static constexpr std::array<float, 4> logits{-limit, limit, 0, -1};
        return Span<const float>{logits.data(), logits.size()};
    };
    if (generate(1, 1, 1, 4, 1, extreme) != Tokens{1})
        return 2;

    const auto invalid = [](const Tokens&) {
        static constexpr std::array<float, 4> logits{0, 0, 0,
                                                     std::numeric_limits<float>::quiet_NaN()};
        return Span<const float>{logits.data(), logits.size()};
    };
    try {
        (void)generate(1, 1, 1, 4, 1, invalid);
        return 3;
    } catch (const std::runtime_error&) {
    }
    return 0;
}
