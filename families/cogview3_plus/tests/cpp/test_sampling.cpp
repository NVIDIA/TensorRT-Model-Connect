/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/cogview3_plus/runtime/sampling.h"
#include "families/cogview3_plus/runtime/scheduler.h"
int main() {
    const float expected[]{1.364992297F, -.3965239753F, .0044985262F, -.5806130553F};
    auto actual = trtmc::cogview3_plus::initial_noise(7, 4);
    for (size_t i = 0; i < 4; ++i)
        if (!(std::abs(actual[i] - expected[i]) <= 2e-7F))
            return 1;
    if (trtmc::cogview3_plus::initial_noise(8, 4) == actual)
        return 1;
    std::vector<float> sample{.5F, -1.25F, 2.F, -.75F};
    {
        const trtmc::cogview3_plus::ScheduleStep step{999, 0.0F, 1.0F, 0.9902282953262329F,
                                                      0.13945569097995758F};
        trtmc::cogview3_plus::advance(sample,
                                      {0.10000000149011612F, -0.20000000298023224F,
                                       0.30000001192092896F, -0.4000000059604645F},
                                      step);
        const float expected_step[]{0.48116856813430786F, -1.2098941802978516F, 1.93861985206604F,
                                    -0.6868889927864075F};
        for (size_t j = 0; j < sample.size(); ++j)
            if (!(std::abs(sample[j] - expected_step[j]) <= 2e-6F))
                return 1;
    }
    {
        const trtmc::cogview3_plus::ScheduleStep step{666, 0.13945569097995758F,
                                                      0.9902282953262329F, 0.8998141288757324F,
                                                      0.32847699522972107F};
        trtmc::cogview3_plus::advance(sample,
                                      {0.20000000298023224F, -0.20000000298023224F,
                                       0.30000001192092896F, -0.4000000059604645F},
                                      step);
        const float expected_step[]{0.3899501860141754F, -1.0790492296218872F, 1.7356215715408325F,
                                    -0.5194305777549744F};
        for (size_t j = 0; j < sample.size(); ++j)
            if (!(std::abs(sample[j] - expected_step[j]) <= 2e-6F))
                return 1;
    }
    {
        const trtmc::cogview3_plus::ScheduleStep step{332, 0.4552454948425293F, 0.8903659582138062F,
                                                      0.0F, 1.0F};
        trtmc::cogview3_plus::advance(sample,
                                      {0.30000001192092896F, -0.20000000298023224F,
                                       0.30000001192092896F, -0.4000000059604645F},
                                      step);
        const float expected_step[]{-0.08958674967288971F, -0.31315910816192627F,
                                    0.5230240821838379F, 0.11967796087265015F};
        for (size_t j = 0; j < sample.size(); ++j)
            if (!(std::abs(sample[j] - expected_step[j]) <= 2e-6F))
                return 1;
    }
    return 0;
}
