/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/autoformer/runtime/forecast_input.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

using trtmc::autoformer::prepare_forecast;

int main() {
    const float large = std::numeric_limits<float>::max();
    std::vector<float> history(61, large);
    std::vector<std::uint8_t> observed(61, 1);
    history[5] = std::numeric_limits<float>::quiet_NaN();
    observed[5] = 0;
    auto input = prepare_forecast({history.data(), history.size()},
                                  {observed.data(), observed.size()}, 12, 61, 61, 24, 24);
    if (input.scale != large || input.values[0] != 1.0F || input.values[5] != 0.0F)
        throw std::logic_error("overflow-safe normalization or masking failed");
    if (input.calendar[46] != 0.5F || input.calendar[48] != -0.5F ||
        std::abs(input.calendar[49] - std::log10(63.F)) > 1e-6F)
        throw std::logic_error("month wrap or age features differ from the reference");
    history[7] = std::numeric_limits<float>::infinity();
    try {
        prepare_forecast({history.data(), history.size()}, {observed.data(), observed.size()}, 12,
                         61, 61, 24, 24);
    } catch (const std::invalid_argument&) {
        return 0;
    }
    throw std::logic_error("non-finite observed value was accepted");
}
