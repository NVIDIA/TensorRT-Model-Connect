/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/granitemoehybrid/runtime/sampler.h"

#include <limits>
#include <stdexcept>

int main() {
    namespace hybrid = trtmc::granitemoehybrid;
    hybrid::SamplingParams params;
    params.temperature = std::numeric_limits<float>::max();
    params.top_k = 0;
    params.seed = 7;
    const float logits[]{-params.temperature, params.temperature};
    auto sampler = hybrid::create_sampler(params);
    int low = 0;
    for (int i = 0; i < 400; ++i)
        low += sampler->sample(logits, 2, params).token_id == 0;
    if (low < 25 || low > 75)
        throw std::runtime_error(
            "sampling must preserve probability after a large logit subtraction");
}
