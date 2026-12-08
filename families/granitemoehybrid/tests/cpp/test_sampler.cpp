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
    constexpr float largest = std::numeric_limits<float>::max();
    params.temperature = largest;
    params.top_k = 0;
    params.seed = 7;
    const float logits[]{-largest, largest};
    auto sampler = hybrid::create_sampler(params);
    int low = 0;
    for (int i = 0; i < 400; ++i)
        low += sampler->sample(logits, 2, params).token_id == 0;
    if (low < 25 || low > 75)
        throw std::runtime_error(
            "sampling must preserve probability after a large logit subtraction");

    const float tied[]{0, 0};
    for (const double temperature : {5e-7, 1e-200}) {
        params.temperature = temperature;
        auto tied_sampler = hybrid::create_sampler(params);
        int second = 0;
        for (int i = 0; i < 128; ++i)
            second += tied_sampler->sample(tied, 2, params).token_id == 1;
        if (second < 35 || second > 93)
            throw std::runtime_error("positive temperatures must sample tied logits");
    }
}
