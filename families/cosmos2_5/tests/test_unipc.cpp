/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "unipc.h"

#include <array>
#include <cmath>
#include <stdexcept>

namespace {

using trtmc::cosmos2_5::make_unipc_schedule;
using trtmc::cosmos2_5::SampleMix;

void expect_close(double actual, double expected, double tolerance = 2e-6) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
        throw std::runtime_error("UniPC reference mismatch");
    }
}

double apply(const SampleMix& mix, double source, double newest, double previous, double older) {
    return (mix.source * source) + (mix.newest * newest) + (mix.previous * previous) +
           (mix.older * older);
}

void check_rollout() {
    const auto schedule = make_unipc_schedule(4);
    const std::array expected_sigmas{0.995024876, 0.963125477, 0.593979391, 0.009900990};
    // Independent scalar rollout of the Diffusers order-two BH2 formulas.
    const std::array expected_samples{0.741227665, 0.640835348, 0.503556264, 0.501321499};
    double sample = 0.75;
    double last_sample = 0.0;
    double previous = 0.0;
    double older = 0.0;
    for (std::size_t i = 0; i < schedule.size(); ++i) {
        const auto& step = schedule[i];
        expect_close(step.sigma, expected_sigmas.at(i));
        const auto denoised = sample - step.sigma * (0.125 + 0.2 * sample);
        if (step.corrector) {
            sample = apply(*step.corrector, last_sample, denoised, previous, older);
        }
        last_sample = sample;
        sample = apply(step.predictor, sample, denoised, previous, older);
        expect_close(sample, expected_samples.at(i));
        older = previous;
        previous = denoised;
    }
}

} // namespace

int main() {
    check_rollout();
    const auto one = make_unipc_schedule(1);
    if (one.size() != 1 || one[0].corrector) {
        throw std::runtime_error("Unexpected one-step schedule");
    }
    expect_close(apply(one[0].predictor, 10.0, 3.25, 2.0, 1.0), 3.25);
    try {
        make_unipc_schedule(0);
    } catch (const std::invalid_argument&) {
        return 0;
    }
    throw std::runtime_error("The schedule accepted zero steps");
}
