/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/dreamlite/runtime/sampling.h"
int main() {
    const float expected[]{-.8201345205F, .3956311643F, .8989084959F, -1.3884038925F};
    const auto values = trtmc::dreamlite::initial_noise(7);
    if (values.size() != 16384)
        return 1;
    for (size_t i = 0; i < 4; ++i)
        if (std::abs(values[i] - expected[i]) > 5e-7F)
            return 1;
    return trtmc::dreamlite::initial_noise(8) == values ? 1 : 0;
}
