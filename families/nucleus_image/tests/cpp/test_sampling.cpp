/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/nucleus_image/runtime/sampling.h"

#include <algorithm>
int main() {
    // Official FlowMatchEulerDiscreteScheduler, sigmas [1, .5, 0], with the
    // checkpoint pipeline's negated raw transformer predictions.
    const float sample[]{-2.F, .5F, 1.F}, raw_prediction[]{.2F, -.4F, .7F};
    const float euler_expected[]{-1.9F, .3F, 1.35F};
    for (size_t i = 0; i < 3; ++i)
        if (!(std::abs(trtmc::nucleus_image::euler_step(sample[i], raw_prediction[i], -.5F) -
                       euler_expected[i]) <= 2e-7F))
            return 1;
    const float expected[]{1.364992297F, -.3965239753F, .0044985262F, -.5806130553F};
    auto actual = trtmc::nucleus_image::initial_noise(7, 4);
    for (size_t i = 0; i < 4; ++i)
        if (!(std::abs(actual[i] - expected[i]) <= 2e-7F))
            return 1;
    if (trtmc::nucleus_image::initial_noise(8, 4) == actual)
        return 1;
    // Recorded from the public pipeline's packed-patch torch.norm CFG rule.
    std::vector<float> conditional(65536), negative(65536);
    for (size_t i = 0; i < conditional.size(); ++i) {
        conditional[i] = static_cast<float>(static_cast<int>(i % 97) - 48) / 32;
        negative[i] = static_cast<float>(static_cast<int>(i % 53) - 26) / 16;
    }
    trtmc::nucleus_image::normalized_guidance(conditional, negative, 4.0F);
    const size_t indices[]{0, 1, 2, 127, 128, 4096, 32000, 65535};
    const float guided[]{-0.2063667476F, -0.2178315669F, -0.2386824489F, -0.2323628217F,
                         -0.2730786800F, -0.2178315669F, 0.3740787804F,  0.2497081757F};
    for (size_t i = 0; i < 8; ++i)
        if (!(std::abs(conditional[indices[i]] - guided[i]) <= 1e-6F))
            return 1;
    std::fill(conditional.begin(), conditional.end(), 1.F);
    std::fill(negative.begin(), negative.end(), 0.F);
    trtmc::nucleus_image::normalized_guidance(conditional, negative, 1e20F);
    for (float sample_value : conditional)
        if (!(std::abs(sample_value - 1.F) <= 1e-6F))
            return 1;
    return 0;
}
