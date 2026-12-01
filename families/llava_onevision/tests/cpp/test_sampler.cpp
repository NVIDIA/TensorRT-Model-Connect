/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llava_onevision/runtime/sampler.h"

#include <array>
#include <cstdlib>
#include <iostream>
#include <set>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}

} // namespace

int main() {
    using namespace trtmc::llava_onevision;
    const std::array<float, 4> logits{0.5F, 0.5F, 0.1F, -0.5F};
    SamplingParams params;
    params.seed = 0;
    params.temperature = 1.0;
    params.top_k = 0;
    params.top_p = 0.85;
    Sampler full(params);
    Sampler repeat(params);
    params.top_k = logits.size();
    Sampler explicit_full(params);
    std::set<int32_t> used;
    for (int i = 0; i < 128; ++i) {
        const auto token = full.next(logits.data(), logits.size());
        require(token == explicit_full.next(logits.data(), logits.size()),
                "top_k=0 truncates vocabulary");
        require(token == repeat.next(logits.data(), logits.size()), "Equal seeds diverged");
        used.insert(token);
    }
    require(used.size() == 3 && used.count(3) == 0,
            "top_p failed to retain the smallest sufficient prefix");

    params.top_k = 0;
    params.top_p = 1.0;
    Sampler unfiltered(params);
    require(unfiltered.next(logits.data(), logits.size()) == 3, "Full vocabulary omits its tail");

    const std::array<float, 10> tied{};
    params.top_p = 0.9;
    Sampler tied_nucleus(params);
    require(tied_nucleus.next(tied.data(), tied.size()) == 7,
            "Nucleus threshold rounded up on uniform logits");

    params.top_p = 0.2;
    Sampler nucleus(params);
    require(nucleus.next(logits.data(), logits.size()) == 0,
            "Nucleus did not keep the first tied token");
    params.temperature = 0.0;
    Sampler greedy(params);
    require(greedy.next(logits.data(), logits.size()) == 0, "Greedy tie must prefer the lowest id");
}
