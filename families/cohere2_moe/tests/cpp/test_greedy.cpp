/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/cohere2_moe/runtime/greedy.h"

int main() {
    const float logits[] = {0.1F, 0.4F, -0.3F, 100.0F, 123.0F};
    using namespace trtmc::cohere2_moe;
    if (greedy_id(logits, 3) != 1 || prefix_budget(8, std::nullopt) != 7 ||
        generation_limit(8, 1, std::nullopt) != 7 || generation_limit(8, 7, std::nullopt) != 1 ||
        generation_limit(128, 1, std::nullopt) != 32 || prefix_budget(8, 2) != 6 ||
        generation_limit(8, 1, 2) != 2)
        return 1;
    try {
        (void)prefix_budget(8, 8);
        return 1;
    } catch (const std::invalid_argument&) {
    }
    return 0;
}
