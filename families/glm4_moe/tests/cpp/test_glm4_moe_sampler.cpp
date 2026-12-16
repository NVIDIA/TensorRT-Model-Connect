/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/glm4_moe/runtime/sampler.h"

#include <iostream>
#include <limits>
#include <stdexcept>

int main() {
    using trtmc::glm4_moe::Sampler;
    using trtmc::glm4_moe::SamplingParams;
    Sampler greedy(SamplingParams{});
    if (greedy.sample({1.0F, 3.0F, 3.0F}) != 1)
        return 1;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    try {
        greedy.sample({nan, 1.0F});
        std::cerr << "non-finite logits were accepted\n";
        return 1;
    } catch (const std::invalid_argument&) {
    }
    SamplingParams full_vocab;
    full_vocab.top_k = 0;
    full_vocab.seed = 7;
    Sampler first(full_vocab), second(full_vocab);
    bool sampled_other_token = false;
    for (int attempt = 0; attempt < 40; ++attempt) {
        const auto token = first.sample({3.0F, 3.0F, 3.0F});
        if (token != second.sample({3.0F, 3.0F, 3.0F}) || token < 0 || token > 2)
            return 1;
        sampled_other_token |= token != 0;
    }
    if (!sampled_other_token)
        return 1;
    Sampler extreme(full_vocab);
    const float max = std::numeric_limits<float>::max();
    if (extreme.sample({-max, max}) != 1)
        return 1;
    // Following website/docs/features/sampling.md: top_k <= 1 with active top_p (0 < top_p < 1)
    // or min_p > 0 uses the full vocabulary, while default top_k=1 with top_p=1, min_p=0 is greedy.
    SamplingParams default_greedy;
    default_greedy.top_k = 1;
    default_greedy.top_p = 1.0;
    default_greedy.min_p = 0.0;
    default_greedy.seed = 11;
    Sampler greedy_default(default_greedy);
    for (int attempt = 0; attempt < 40; ++attempt) {
        if (greedy_default.sample({3.0F, 3.0F, 3.0F}) != 0)
            return 1;
    }
    for (const std::int32_t k : {0, 1}) {
        SamplingParams nucleus_params;
        nucleus_params.top_k = k;
        nucleus_params.top_p = 0.9;
        nucleus_params.seed = 11;
        Sampler nucleus(nucleus_params);
        std::uint32_t seen_mask = 0;
        for (int attempt = 0; attempt < 40; ++attempt) {
            const auto token = nucleus.sample({3.0F, 3.0F, 3.0F});
            if (token < 0 || token > 2)
                return 1;
            seen_mask |= (1U << static_cast<unsigned>(token));
        }
        if (seen_mask != 0b111U)
            return 1;
    }
    // A tight nucleus threshold (top_p=0.2 < 1/3) must exclude tokens 1 and 2 on equal logits.
    for (const std::int32_t k : {0, 1}) {
        SamplingParams tight_nucleus;
        tight_nucleus.top_k = k;
        tight_nucleus.top_p = 0.2;
        tight_nucleus.seed = 11;
        Sampler tight(tight_nucleus);
        for (int attempt = 0; attempt < 40; ++attempt) {
            if (tight.sample({3.0F, 3.0F, 3.0F}) != 0)
                return 1;
        }
    }
    // Also verify top_k=1 with active min_p > 0 uses the full vocabulary (not greedy).
    SamplingParams minp_params;
    minp_params.top_k = 1;
    minp_params.top_p = 1.0;
    minp_params.min_p = 0.5;
    minp_params.seed = 11;
    Sampler minp_sampler(minp_params);
    bool minp_sampled_other = false;
    for (int attempt = 0; attempt < 40; ++attempt) {
        const auto token = minp_sampler.sample({3.0F, 3.0F, 0.0F});
        if (token < 0 || token > 1)
            return 1;
        minp_sampled_other |= token != 0;
    }
    if (!minp_sampled_other)
        return 1;
    return 0;
}
