/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/glm4_moe/runtime/sampler.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace trtmc::glm4_moe {
namespace {

constexpr std::uint64_t kDefaultSeed = 42;

std::int32_t argmax(const std::vector<float>& logits) {
    return static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                     logits.begin());
}

} // namespace

Sampler::Sampler(const SamplingParams& params)
    : params_(params), greedy_(params.temperature <= 0.0 || params.top_p <= 0.0 ||
                               (params.top_k == 1 && params.top_p >= 1.0 && params.min_p <= 0.0)),
      state_(params.seed >= 0 ? static_cast<std::uint64_t>(params.seed) : kDefaultSeed) {}

// SplitMix64 generator (Sebastiano Vigna, public domain; see families/glm4_moe/NOTICE).
double Sampler::uniform() {
    state_ += 0x9e3779b97f4a7c15ULL;
    auto bits = (state_ ^ (state_ >> 30)) * 0xbf58476d1ce4e5b9ULL;
    bits = (bits ^ (bits >> 27)) * 0x94d049bb133111ebULL;
    bits ^= bits >> 31;
    return static_cast<double>(bits >> 11) * 0x1.0p-53;
}

std::int32_t Sampler::sample(const std::vector<float>& logits) {
    if (logits.empty() || logits.size() > static_cast<std::size_t>(INT32_MAX) ||
        !std::all_of(logits.begin(), logits.end(),
                     [](float value) { return std::isfinite(value); }))
        throw std::invalid_argument("GLM-4 MoE sampler requires a finite, nonempty logits row");
    if (greedy_)
        return argmax(logits);
    const auto vocab = static_cast<std::int32_t>(logits.size());
    const bool use_full_vocab =
        params_.top_k <= 0 || (params_.top_k == 1 && (params_.top_p < 1.0 || params_.min_p > 0.0));
    const std::int32_t k = use_full_vocab ? vocab : std::min(params_.top_k, vocab);
    std::vector<std::int32_t> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](std::int32_t a, std::int32_t b) {
                          const auto la = logits[static_cast<std::size_t>(a)];
                          const auto lb = logits[static_cast<std::size_t>(b)];
                          return la > lb || (la == lb && a < b);
                      });
    std::vector<double> probabilities(static_cast<std::size_t>(k));
    const double top = logits[static_cast<std::size_t>(order[0])];
    double total = 0.0;
    for (std::int32_t index = 0; index < k; ++index) {
        const auto value = std::exp(
            (logits[static_cast<std::size_t>(order[static_cast<std::size_t>(index)])] - top) /
            params_.temperature);
        probabilities[static_cast<std::size_t>(index)] = value;
        total += value;
    }
    for (auto& probability : probabilities)
        probability /= total;
    std::int32_t keep = k;
    if (params_.min_p > 0.0) {
        const double floor = params_.min_p * probabilities[0];
        keep = 1;
        while (keep < k && probabilities[static_cast<std::size_t>(keep)] >= floor)
            ++keep;
    }
    if (params_.top_p < 1.0) {
        double cumulative = 0.0;
        std::int32_t nucleus = 0;
        while (nucleus < keep) {
            cumulative += probabilities[static_cast<std::size_t>(nucleus++)];
            if (cumulative >= params_.top_p)
                break;
        }
        keep = std::max(nucleus, 1);
    }
    const double kept = std::accumulate(probabilities.begin(), probabilities.begin() + keep, 0.0);
    const double target = uniform() * kept;
    double cumulative = 0.0;
    for (std::int32_t index = 0; index < keep; ++index) {
        cumulative += probabilities[static_cast<std::size_t>(index)];
        if (target < cumulative)
            return order[static_cast<std::size_t>(index)];
    }
    return order[static_cast<std::size_t>(keep - 1)];
}

} // namespace trtmc::glm4_moe
