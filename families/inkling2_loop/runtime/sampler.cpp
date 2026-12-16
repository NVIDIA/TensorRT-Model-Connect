/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sampler.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace trtmc::inkling2_loop {
namespace {
constexpr std::uint64_t kDefaultSeed = 42ULL;
} // namespace

Sampler::Sampler(const SamplingParams& params)
    : params_(params),
      state_(params.seed < 0 ? kDefaultSeed : static_cast<std::uint64_t>(params.seed)) {
    if (!std::isfinite(params.temperature) || params.temperature < 0.0 || params.top_k < 0 ||
        !std::isfinite(params.top_p) || params.top_p <= 0.0 || params.top_p > 1.0 ||
        params.seed < -1)
        throw std::invalid_argument("Inkling2-Loop sampling requires temperature >= 0, top_k >= 0, "
                                    "0 < top_p <= 1, seed >= -1");
}

bool Sampler::greedy() const noexcept {
    return params_.temperature == 0.0 || params_.top_k == 1;
}

std::int32_t Sampler::next(const float* logits, std::int32_t vocab_size) {
    if (logits == nullptr || vocab_size <= 0)
        throw std::invalid_argument("Inkling2-Loop sampler requires non-empty logits");
    for (std::int32_t i = 0; i < vocab_size; ++i) {
        if (!std::isfinite(logits[i]))
            throw std::runtime_error("Inkling2-Loop decoder produced non-finite logits");
    }
    if (greedy())
        return static_cast<std::int32_t>(std::max_element(logits, logits + vocab_size) - logits);

    const std::int32_t keep =
        params_.top_k == 0
            ? vocab_size
            : static_cast<std::int32_t>(std::min<std::int64_t>(params_.top_k, vocab_size));
    std::vector<std::int32_t> order(static_cast<std::size_t>(vocab_size));
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + keep, order.end(),
                      [&](std::int32_t a, std::int32_t b) {
                          return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
                      });

    std::vector<double> probs(static_cast<std::size_t>(keep));
    const double top = static_cast<double>(logits[order[0]]);
    double total = 0.0;
    for (std::int32_t i = 0; i < keep; ++i) {
        const double p =
            std::exp((static_cast<double>(logits[order[static_cast<std::size_t>(i)]]) - top) /
                     params_.temperature);
        probs[static_cast<std::size_t>(i)] = p;
        total += p;
    }
    if (!(total > 0.0) || !std::isfinite(total))
        throw std::runtime_error("Inkling2-Loop sampler softmax normalization underflowed");

    std::int32_t kept = keep;
    double mass = 0.0;
    for (std::int32_t i = 0; i < keep; ++i) {
        mass += probs[static_cast<std::size_t>(i)];
        if (mass >= params_.top_p * total) {
            kept = i + 1;
            break;
        }
    }
    double kept_total = 0.0;
    for (std::int32_t i = 0; i < kept; ++i)
        kept_total += probs[static_cast<std::size_t>(i)];

    // SplitMix64 mixing step (Sebastiano Vigna, public domain).
    state_ += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state_;
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    z ^= z >> 31U;
    const double draw = static_cast<double>(z >> 11U) / 9007199254740992.0 * kept_total;

    double cumulative = 0.0;
    for (std::int32_t i = 0; i < kept; ++i) {
        cumulative += probs[static_cast<std::size_t>(i)];
        if (draw < cumulative)
            return order[static_cast<std::size_t>(i)];
    }
    return order[static_cast<std::size_t>(kept - 1)];
}

} // namespace trtmc::inkling2_loop
