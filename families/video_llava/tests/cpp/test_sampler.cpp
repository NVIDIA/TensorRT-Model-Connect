/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/video_llava/runtime/sampler.h"

#include <array>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>

namespace {

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        std::exit(1);
    }
}

template <typename Fn>
void require_throws(Fn&& fn, const char* msg) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    std::cerr << "FAIL (expected invalid_argument): " << msg << '\n';
    std::exit(1);
}

} // namespace

int main() {
    using trtmc::video_llava::Sampler;
    using trtmc::video_llava::SamplingParams;

    // Greedy tie-breaking picks lowest index.
    const std::array<float, 4> tied{1.0F, 3.0F, 3.0F, 2.0F};
    Sampler greedy(SamplingParams{0.0, 0, 1.0, 0});
    require(greedy.greedy(), "temperature 0 is greedy");
    require(greedy.next(tied.data(), 4) == 1, "greedy breaks ties to lower index");

    // top_k=0 samples across the full vocabulary deterministically by seed.
    const std::array<float, 4> flat{0.0F, 0.0F, 0.0F, 0.0F};
    Sampler s1(SamplingParams{1.0, 0, 1.0, 123});
    Sampler s2(SamplingParams{1.0, 0, 1.0, 123});
    std::set<int32_t> seen;
    for (int i = 0; i < 64; ++i) {
        const auto a = s1.next(flat.data(), 4);
        const auto b = s2.next(flat.data(), 4);
        require(a == b, "seeded sampling is deterministic");
        seen.insert(a);
    }
    require(seen.size() == 4, "top_k=0 reaches entire vocabulary");

    // Invalid parameters and non-finite logits rejected.
    require_throws([] { Sampler s(SamplingParams{-0.1, 1, 1.0, 0}); }, "negative temperature");
    require_throws([] { Sampler s(SamplingParams{1.0, -1, 1.0, 0}); }, "negative top_k");
    require_throws([] { Sampler s(SamplingParams{1.0, 1, 0.0, 0}); }, "zero top_p");
    require_throws([] { Sampler s(SamplingParams{1.0, 1, 1.1, 0}); }, "top_p > 1");
    require_throws([] { Sampler s(SamplingParams{1.0, 1, 1.0, -2}); }, "seed < -1");
    const std::array<float, 2> nan_logits{0.0F, std::numeric_limits<float>::quiet_NaN()};
    require_throws([&] { static_cast<void>(greedy.next(nan_logits.data(), 2)); }, "NaN logits");
    return 0;
}
