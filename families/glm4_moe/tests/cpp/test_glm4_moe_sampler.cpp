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
    // Explicit top_k=1 stays greedy even when top_p < 1, whereas top_k=0 + top_p < 1 samples.
    SamplingParams explicit_k1;
    explicit_k1.top_k = 1;
    explicit_k1.top_p = 0.9;
    explicit_k1.seed = 11;
    Sampler greedy_k1(explicit_k1);
    for (int attempt = 0; attempt < 40; ++attempt) {
        if (greedy_k1.sample({3.0F, 3.0F, 3.0F}) != 0)
            return 1;
    }
    SamplingParams nucleus_unbounded;
    nucleus_unbounded.top_k = 0;
    nucleus_unbounded.top_p = 0.9;
    nucleus_unbounded.seed = 11;
    Sampler nucleus(nucleus_unbounded);
    bool nucleus_sampled_other = false;
    for (int attempt = 0; attempt < 40; ++attempt) {
        const auto token = nucleus.sample({3.0F, 3.0F, 3.0F});
        if (token < 0 || token > 2)
            return 1;
        nucleus_sampled_other |= token != 0;
    }
    if (!nucleus_sampled_other)
        return 1;
    // A tight nucleus threshold (top_p=0.2 < 1/3) must exclude tokens 1 and 2 on equal logits.
    SamplingParams tight_nucleus;
    tight_nucleus.top_k = 0;
    tight_nucleus.top_p = 0.2;
    tight_nucleus.seed = 11;
    Sampler tight(tight_nucleus);
    for (int attempt = 0; attempt < 40; ++attempt) {
        if (tight.sample({3.0F, 3.0F, 3.0F}) != 0)
            return 1;
    }
    return 0;
}
