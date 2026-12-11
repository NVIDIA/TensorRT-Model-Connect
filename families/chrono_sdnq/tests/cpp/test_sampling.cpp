/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/chrono_sdnq/runtime/sampling.h"

#include <stdexcept>
int main() {
    trtmc::chrono_sdnq::NoiseStream whole(7), split(7);
    auto expected = whole.normal(25088);
    auto actual = split.normal(10000), tail = split.normal(15088);
    actual.insert(actual.end(), tail.begin(), tail.end());
    if (actual != expected)
        throw std::runtime_error("initial noise must be a continuous stream");
    using trtmc::chrono_sdnq::has_unique_initial_timestep;
    if (!has_unique_initial_timestep({999}) || !has_unique_initial_timestep({999, 998, 998}) ||
        has_unique_initial_timestep({999, 999, 998}))
        throw std::runtime_error(
            "only duplicate initial timesteps make reference startup ambiguous");
    return 0;
}
