/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/time_series_transformer/runtime/preprocess.h"

#include <cmath>
#include <limits>
#include <stdexcept>

int main() {
    using namespace trtmc::time_series_transformer;
    History history{};
    ObservationMask observed{};
    observed.fill(1.F);

    // A FP32 sum of this context overflows although its mean is representable.
    history.fill(std::numeric_limits<float>::max());
    const auto large = normalize(history, observed);
    if (large.scale != std::numeric_limits<float>::max() || large.values.back() != 1.F)
        return 1;

    history.fill(1'000'000.F);
    history.back() = 0.F;
    observed.back() = 0.F;
    const auto missing = normalize(history, observed);
    if (missing.scale != 1'000'000.F || missing.values.back() != 0.F ||
        missing.values.front() != 1.F)
        return 2;

    history.fill(0.F);
    observed.fill(0.F);
    if (normalize(history, observed).scale != 1e-10)
        return 3;

    try {
        static_cast<void>(checked_float(2.0 * std::numeric_limits<float>::max()));
        return 4;
    } catch (const std::overflow_error&) {
    }
    return 0;
}
