/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/cohere/runtime/sampler.h"

#include <iostream>
#include <limits>
#include <stdexcept>

int main() {
    using trtmc::cohere::Sampler;
    using trtmc::cohere::SamplingParams;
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
    return 0;
}
