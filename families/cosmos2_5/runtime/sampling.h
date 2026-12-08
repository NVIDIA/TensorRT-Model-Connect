/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "unipc.h"

#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace trtmc::cosmos2_5 {

inline void mix_sample(std::span<float> output, const SampleMix& mix, std::span<const float> source,
                       std::span<const float> newest, std::span<const float> previous,
                       std::span<const float> older) {
    for (std::size_t i = 0; i < output.size(); ++i) {
        const auto previous_value = previous.empty() ? 0.0F : previous[i];
        const auto older_value = older.empty() ? 0.0F : older[i];
        const auto result = mix.source * source[i] + mix.newest * newest[i] +
                            mix.previous * previous_value + mix.older * older_value;
        output[i] = static_cast<float>(result);
        if (!std::isfinite(output[i])) {
            throw std::runtime_error("Cosmos Transfer2.5 sampler produced a non-finite latent");
        }
    }
}

template <typename Predict>
std::vector<float> sample_velocity(std::vector<float> sample, std::size_t steps,
                                   Predict&& predict) {
    if (sample.empty()) {
        throw std::invalid_argument("Cosmos Transfer2.5 requires a non-empty latent");
    }
    auto prior_sample = std::vector<float>(sample.size());
    std::vector<float> previous;
    std::vector<float> older;
    for (const auto& step : make_unipc_schedule(steps)) {
        auto denoised = predict(std::span<const float>(sample), step.sigma);
        if (denoised.size() != sample.size()) {
            throw std::runtime_error("Cosmos Transfer2.5 velocity does not match the latent shape");
        }
        for (std::size_t i = 0; i < sample.size(); ++i) {
            const auto result =
                static_cast<double>(sample[i]) - static_cast<double>(step.sigma) * denoised[i];
            denoised[i] = static_cast<float>(result);
            if (!std::isfinite(denoised[i])) {
                throw std::runtime_error(
                    "Cosmos Transfer2.5 produced a non-finite velocity or latent");
            }
        }
        if (step.corrector) {
            mix_sample(sample, *step.corrector, prior_sample, denoised, previous, older);
        }
        sample.swap(prior_sample);
        mix_sample(sample, step.predictor, prior_sample, denoised, previous, older);
        older = std::move(previous);
        previous = std::move(denoised);
    }
    return sample;
}

} // namespace trtmc::cosmos2_5
