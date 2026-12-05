/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/cohere/runtime/sampler.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

namespace {

using trtmc::cohere::Sampler;
using trtmc::cohere::SamplingParams;

// Token probabilities 0.1, 0.4, 0.05, 0.3 and 0.15, deliberately out of rank order.
std::vector<float> ranked_logits() {
    std::vector<float> logits;
    for (const double probability : {0.1, 0.4, 0.05, 0.3, 0.15})
        logits.push_back(static_cast<float>(std::log(probability)));
    return logits;
}

std::set<std::int32_t> drawn(SamplingParams params) {
    params.seed = 11;
    Sampler sampler(params);
    std::set<std::int32_t> tokens;
    for (int attempt = 0; attempt < 2000; ++attempt)
        tokens.insert(sampler.sample(ranked_logits()));
    return tokens;
}

bool filters_match() {
    SamplingParams unfiltered;
    unfiltered.top_k = 0;
    auto top_k = unfiltered;
    top_k.top_k = 2;
    // Cumulative mass 0.4, 0.7, 0.85 first reaches 0.8 at the third token.
    auto top_p = unfiltered;
    top_p.top_p = 0.8;
    // The floor 0.2 * 0.4 = 0.08 keeps every token except the 0.05 one.
    auto min_p = unfiltered;
    min_p.min_p = 0.2;
    auto zero_temperature = unfiltered;
    zero_temperature.temperature = 0.0;
    return drawn(unfiltered) == std::set<std::int32_t>{0, 1, 2, 3, 4} &&
           drawn(top_k) == std::set<std::int32_t>{1, 3} &&
           drawn(top_p) == std::set<std::int32_t>{1, 3, 4} &&
           drawn(min_p) == std::set<std::int32_t>{0, 1, 3, 4} &&
           drawn(zero_temperature) == std::set<std::int32_t>{1};
}

} // namespace

int main() {
    if (!filters_match()) {
        std::cerr << "a sampling filter admitted the wrong tokens\n";
        return 1;
    }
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
