/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/span.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace trtmc::autoformer {

struct ForecastInput {
    std::vector<float> values;
    std::vector<float> calendar;
    double scale;
};

inline ForecastInput prepare_forecast(Span<const float> values, Span<const std::uint8_t> observed,
                                      std::int64_t month, std::int64_t age, std::size_t history,
                                      std::size_t context, std::size_t horizon) {
    if (!values.data() || values.size() != history ||
        (!observed.empty() && (!observed.data() || observed.size() != history)))
        throw std::invalid_argument(
            "Autoformer requires a complete history window and matching mask");
    if (month < 1 || month > 12 || age < static_cast<std::int64_t>(history))
        throw std::invalid_argument("Autoformer requires a valid last month and series age");

    ForecastInput input{std::vector<float>(history), std::vector<float>(2 * (context + horizon)),
                        0};
    double sum = 0;
    std::size_t count = 0;
    for (std::size_t i = 0; i < history; ++i) {
        const auto flag = observed.empty() ? 1 : observed[i];
        if (flag > 1 || (flag && !std::isfinite(values[i])))
            throw std::invalid_argument(
                "Autoformer requires a binary mask and finite observed values");
        if (!flag)
            continue;
        input.values[i] = values[i];
        if (i >= history - context) {
            sum += std::abs(static_cast<double>(values[i]));
            ++count;
        }
    }

    // Accumulate before dividing in double so a finite mean remains finite.
    input.scale = std::max(1e-10, sum / static_cast<double>(std::max(count, std::size_t{1})));
    for (auto& value : input.values) {
        const double normalized = value / input.scale;
        if (std::abs(normalized) > std::numeric_limits<float>::max())
            throw std::invalid_argument("Autoformer normalized history exceeds float32 range");
        value = static_cast<float>(normalized);
    }
    for (std::size_t i = 0; i < context + horizon; ++i) {
        const auto offset = static_cast<std::int64_t>(i + 1) - static_cast<std::int64_t>(context);
        const auto zero_based_month = ((month - 1 + offset) % 12 + 12) % 12;
        input.calendar[2 * i] = static_cast<float>(zero_based_month) / 11.0F - 0.5F;
        // GluonTS log age starts at log10(2) for the first observation.
        input.calendar[2 * i + 1] =
            static_cast<float>(std::log10(static_cast<double>(age) + offset + 1));
    }
    return input;
}

} // namespace trtmc::autoformer
