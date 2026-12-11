/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ovis_image/runtime/sampling.h"
int main() {
    const float expected[]{1.364992297F, -.3965239753F, .0044985262F, -.5806130553F};
    auto actual = trtmc::ovis_image::initial_noise(7, 4);
    for (size_t i = 0; i < 4; ++i)
        if (!(std::abs(actual[i] - expected[i]) <= 2e-7F))
            return 1;
    if (trtmc::ovis_image::initial_noise(8, 4) == actual)
        return 1;
    return 0;
}
