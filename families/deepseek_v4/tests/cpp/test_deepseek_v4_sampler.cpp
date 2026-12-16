/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deepseek_v4/runtime/sampler.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

void check(bool ok, const char* msg) {
    if (!ok) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

template <typename Fn>
void expect_throw(Fn fn, const char* msg) {
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    std::cerr << "FAIL (expected throw): " << msg << "\n";
    std::exit(1);
}

} // namespace

int main() {
    using namespace trtmc::deepseek_v4;

    {
        SamplingParams p;
        p.eos_token_ids = {1};
        auto s = create_sampler(p);
        std::vector<float> logits{-1.0F, 3.5F, 2.0F};
        auto r = s->sample(logits.data(), 3, p);
        check(r.token_id == 1 && r.is_eos, "greedy selects argmax and detects eos");
    }
    {
        SamplingParams p;
        p.temperature = 1.0F;
        p.top_k = 0;
        p.top_p = 1.0F;
        p.eos_token_ids = {1};
        // Equal-ish logits so full-vocab sampling across seeds must produce non-argmax draws
        // (including index 3, which top_k=1/2/3 would never reach) and match deterministic seed
        // replay.
        std::vector<float> logits{0.1F, 0.2F, 0.15F, 0.12F};
        std::vector<int> seen(4, 0);
        for (std::int32_t seed = 0; seed < 40; ++seed) {
            p.seed = seed;
            auto s1 = create_sampler(p);
            auto s2 = create_sampler(p);
            auto r1 = s1->sample(logits.data(), 4, p);
            auto r2 = s2->sample(logits.data(), 4, p);
            check(r1.token_id == r2.token_id && r1.token_id >= 0 && r1.token_id < 4,
                  "seeded top_k=0 full-vocab sampling is deterministic");
            seen[static_cast<std::size_t>(r1.token_id)]++;
        }
        check(seen[0] > 0 && seen[1] > 0 && seen[2] > 0 && seen[3] > 0,
              "top_k=0 full-vocab sampling draws non-argmax tokens across entire vocabulary");
    }
    {
        // Opposing extreme finite FP32 logits (+2e38 vs -2e38) overflow float subtraction
        // unless computed in double precision before dividing by a large temperature.
        SamplingParams p;
        p.temperature = 3.0e38F;
        p.top_k = 0;
        p.top_p = 1.0F;
        p.eos_token_ids = {1};
        std::vector<float> logits{2.0e38F, -2.0e38F};
        int seen_low = 0;
        for (std::int32_t seed = 0; seed < 200; ++seed) {
            p.seed = seed;
            auto s = create_sampler(p);
            auto r = s->sample(logits.data(), 2, p);
            if (r.token_id == 1)
                ++seen_low;
        }
        check(seen_low > 10, "opposing extreme logits remain sampleable under large temperature");
    }
    {
        // Tiny positive temperature below 1e-6 must still sample near-tied logits instead of
        // silently collapsing to greedy argmax.
        SamplingParams p;
        p.temperature = 1.0e-7F;
        p.top_k = 0;
        p.top_p = 1.0F;
        p.eos_token_ids = {1};
        std::vector<float> logits{1.0e-7F, 0.0F};
        int seen_second = 0;
        for (std::int32_t seed = 0; seed < 200; ++seed) {
            p.seed = seed;
            auto s = create_sampler(p);
            auto r = s->sample(logits.data(), 2, p);
            if (r.token_id == 1)
                ++seen_second;
        }
        check(seen_second > 10, "tiny positive temperature samples near-tied logits");
    }
    {
        SamplingParams p;
        auto s = create_sampler(p);
        std::vector<float> bad{0.0F, std::numeric_limits<float>::quiet_NaN()};
        expect_throw([&] { s->sample(bad.data(), 2, p); }, "reject NaN logits");
    }
    {
        SamplingParams bad;
        bad.temperature = -0.1F;
        expect_throw([&] { create_sampler(bad); }, "reject negative temperature");
    }
    return 0;
}
