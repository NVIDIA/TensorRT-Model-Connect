/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/ldm_text2im/runtime/scheduler.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
void check(bool value) {
    if (!value)
        throw std::runtime_error("LDM DDIM scheduler contract failed");
}
} // namespace

int main() {
    trtmc::ldm_text2im::DdimScheduler scheduler({1.0F, 0.81F, 0.5F, 0.25F}, 4, 0);
    check(scheduler.timesteps(2) == std::vector<std::int32_t>({2, 0}));
    check(scheduler.timesteps(4) == std::vector<std::int32_t>({3, 2, 1, 0}));
    float value = 0.5F;
    const float zero = 0.0F;
    scheduler.step(&zero, &value, 1, 3, 1);
    check(std::abs(value - 0.9F) < 1e-6F);
    value = -0.5F;
    scheduler.step(&zero, &value, 1, 3, -1);
    check(std::abs(value + 1.0F) < 1e-6F);
    value = 0.75F;
    const float noise = 0.5F;
    scheduler.step(&noise, &value, 1, 3, -1);
    check(std::abs(value - 0.633974596F) < 1e-6F);
    for (const auto count : {0, 5}) {
        bool refused = false;
        try {
            scheduler.timesteps(count);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        check(refused);
    }
    std::cout << "DDIM spacing, intermediate/terminal updates, and invalid step counts passed\n";
}
