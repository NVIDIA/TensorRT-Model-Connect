/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/motif_video/runtime/guidance.h"
#include "families/motif_video/runtime/sampling.h"
int main() {
    const float expected[]{1.364992297F, -.3965239753F, .0044985262F, -.5806130553F};
    auto actual = trtmc::motif_video::initial_noise(7, 4);
    for (size_t i = 0; i < 4; ++i)
        if (!(std::abs(actual[i] - expected[i]) <= 2e-7F))
            return 1;
    if (trtmc::motif_video::initial_noise(8, 4) == actual)
        return 1;
    const float guidance_expected[3][6] = {
        {-1.8010599613189697F, 2.1858253479003906F, 1.259765386581421F, -0.7913779616355896F,
         0.2185969054698944F, -0.9371938109397888F},
        {-1.7359583377838135F, 2.2488646507263184F, 1.3235869407653809F, -0.7267669439315796F,
         0.28272563219070435F, -0.8724346160888672F},
        {-1.6666018962860107F, 2.3114259243011475F, 1.3887256383895874F, -0.6590418815612793F,
         0.3488263785839081F, -0.8042330741882324F}};
    const size_t probes[]{0, 100, 1000, 1024, 2048, 49151};
    std::vector<float> conditional(49152), unconditional(49152), state;
    for (size_t i = 0; i < 49152; ++i)
        unconditional[i] = (static_cast<int>(i % 11) - 5) * .0625F;
    for (size_t step = 0; step < 3; ++step) {
        for (size_t i = 0; i < 49152; ++i)
            conditional[i] = (static_cast<int>(i % 17) - 8) * .125F + step * .03125F;
        auto guided = trtmc::motif_video::adaptive_guidance(conditional, unconditional, state);
        for (size_t j = 0; j < 6; ++j)
            if (!(std::abs(guided[probes[j]] - guidance_expected[step][j]) <= 2e-6F))
                return 1;
    }
    return 0;
}
