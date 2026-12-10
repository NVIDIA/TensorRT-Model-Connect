/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/zaya/runtime/greedy.h"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

} // namespace

int main() {
    using namespace trtmc::zaya;

    require(prefix_budget(128, std::nullopt) == 127, "default prefix budget");
    require(prefix_budget(128, 8) == 120, "explicit prefix budget");
    require(generation_limit(128, 10, std::nullopt) == 32, "default generation limit");
    require(generation_limit(128, 120, std::nullopt) == 8, "clamped generation limit");
    require(generation_limit(128, 10, 5) == 5, "explicit generation limit");

    bool threw = false;
    try {
        (void)prefix_budget(128, 0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "zero max_new_tokens must throw");

    threw = false;
    try {
        (void)prefix_budget(128, 128);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "max_new_tokens == profile must throw");

    // Padded model logits beyond vocabulary_size must never be chosen by greedy_id.
    const std::vector<float> logits = {0.1f, 2.5f, 1.0f, 99.0f};
    require(greedy_id(logits.data(), 3) == 1, "greedy_id must respect vocabulary_size");
    return 0;
}
