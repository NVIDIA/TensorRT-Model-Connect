/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/sew/runtime/audio_preprocess.h"

#include <iostream>
#include <limits>
int main() {
    const float samples[]{1, 2, 3};
    const auto normalized = trtmc::sew::normalize({samples, 3});
    const float wanted = static_cast<float>(1 / std::sqrt(2.0 / 3 + 1e-7));
    int errors = 0;
    if (std::abs(normalized[0] + wanted) > 1e-6F || normalized[1] != 0 ||
        std::abs(normalized[2] - wanted) > 1e-6F)
        ++errors;
    const float constant[]{4, 4, 4};
    for (const auto value : trtmc::sew::normalize({constant, 3}))
        if (value != 0)
            ++errors;
    const float invalid[]{std::numeric_limits<float>::infinity()};
    bool failed = false;
    try {
        trtmc::sew::normalize({invalid, 1});
    } catch (const std::invalid_argument&) {
        failed = true;
    }
    if (!failed)
        ++errors;
    if (errors)
        std::cerr << errors << " normalization checks failed\n";
    return errors ? 1 : 0;
}
