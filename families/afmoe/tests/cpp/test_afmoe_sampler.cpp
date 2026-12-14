/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/afmoe/runtime/sampler.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

std::vector<std::int32_t> sample(int top_k, int seed, float top_p = 1.0F) {
    trtmc::afmoe::SamplingParams config;
    config.top_k = top_k;
    config.seed = seed;
    config.top_p = top_p;
    const auto sampler = trtmc::afmoe::create_sampler(config);
    const std::array<float, 4> logits{1.0F, 0.9F, 0.6F, 0.1F};
    std::vector<std::int32_t> sequence;
    for (int draw = 0; draw < 64; ++draw)
        sequence.push_back(sampler->sample(logits.data(), logits.size(), config).token_id);
    return sequence;
}

} // namespace

int main() {
    const auto unlimited = sample(0, -1);
    const auto limited = sample(4, -1);
    if (unlimited != limited ||
        std::none_of(unlimited.begin(), unlimited.end(), [](int id) { return id != 0; })) {
        std::cerr << "top_k=0 did not sample the full vocabulary\n";
        return 1;
    }
    const auto zero = sample(0, 0);
    if (zero != sample(0, 0) || zero == sample(0, 1)) {
        std::cerr << "seed zero was not reproducible and distinct from seed one\n";
        return 1;
    }
    const auto nucleus = sample(1, 0, 0.98F);
    if (nucleus != sample(0, 0, 0.98F) ||
        std::none_of(nucleus.begin(), nucleus.end(), [](int id) { return id != 0; })) {
        std::cerr << "nucleus sampling did not expand the default candidate set\n";
        return 1;
    }
    const auto restricted = sample(2, 0, 0.98F);
    if (std::any_of(restricted.begin(), restricted.end(), [](int id) { return id >= 2; })) {
        std::cerr << "nucleus sampling ignored top_k=2\n";
        return 1;
    }
    try {
        sample(-1, 0);
        std::cerr << "sampler accepted a negative top_k\n";
        return 1;
    } catch (const std::invalid_argument&) {
    }
    try {
        sample(0, -7);
        std::cerr << "sampler accepted a seed below its sentinel\n";
        return 1;
    } catch (const std::invalid_argument&) {
    }
    using trtmc::afmoe::SamplingParams;
    for (auto field :
         {&SamplingParams::temperature, &SamplingParams::top_p, &SamplingParams::min_p}) {
        for (const float invalid : {-1.0F, std::numeric_limits<float>::quiet_NaN(),
                                    std::numeric_limits<float>::infinity()}) {
            SamplingParams params;
            params.*field = invalid;
            try {
                trtmc::afmoe::create_sampler(params);
                std::cerr << "sampler accepted an invalid floating-point parameter\n";
                return 1;
            } catch (const std::invalid_argument&) {
            }
        }
    }
    for (const int top_k : {0, 1}) {
        trtmc::afmoe::SamplingParams config;
        config.top_k = top_k;
        const auto sampler = trtmc::afmoe::create_sampler(config);
        const std::array<float, 2> logits{1.0F, std::numeric_limits<float>::quiet_NaN()};
        try {
            sampler->sample(logits.data(), logits.size(), config);
        } catch (const std::runtime_error&) {
            continue;
        }
        std::cerr << "sampler accepted nonfinite logits\n";
        return 1;
    }
    return 0;
}
