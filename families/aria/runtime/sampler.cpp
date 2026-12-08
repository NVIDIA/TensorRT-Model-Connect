/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/aria/runtime/sampler.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>

namespace trtmc::aria {
namespace {

uint64_t splitmix64(uint64_t x) {
    uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

} // namespace

int64_t generation_budget(std::optional<int64_t> requested, int64_t capacity,
                          int64_t prompt_tokens) {
    if (capacity < 1 || prompt_tokens < 1 || prompt_tokens > capacity)
        throw std::invalid_argument("Aria prompt exceeds the decoder capacity");
    const int64_t room = capacity + 1 - prompt_tokens;
    const int64_t budget = requested ? *requested : std::min(kDefaultMaxNewTokens, room);
    if (budget < 1 || budget > room)
        throw std::invalid_argument("Aria prompt and output exceed the decoder capacity");
    return budget;
}

Sampler::Sampler(const SamplingConfig& config) : config_(config) {
    if (!std::isfinite(config.temperature) || config.temperature < 0.0 || config.top_k < 0 ||
        !std::isfinite(config.top_p) || !(config.top_p > 0.0 && config.top_p <= 1.0) ||
        config.seed < -1) {
        throw std::invalid_argument("Aria sampling requires finite temperature >= 0, top_k >= 0, 0 "
                                    "< top_p <= 1, seed >= -1");
    }
    const uint64_t raw_seed = config.seed >= 0
                                  ? static_cast<uint64_t>(config.seed)
                                  : (static_cast<uint64_t>(std::random_device{}()) << 32) ^
                                        static_cast<uint64_t>(std::random_device{}());
    rng_.seed(splitmix64(raw_seed));
}

int32_t Sampler::sample(const std::vector<float>& logits) {
    if (logits.empty())
        throw std::invalid_argument("Aria sampler received empty logits");
    if (!std::all_of(logits.begin(), logits.end(),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("Aria decoder produced non-finite logits");

    const bool nucleus_active = config_.top_p > 0.0 && config_.top_p < 1.0;
    if (config_.temperature == 0.0 || (config_.top_k == 1 && !nucleus_active)) {
        return static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) -
                                    logits.begin());
    }

    std::vector<int32_t> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    std::size_t keep = order.size();
    if (config_.top_k > 1)
        keep = std::min<std::size_t>(keep, static_cast<std::size_t>(config_.top_k));

    const auto cmp = [&](int32_t a, int32_t b) {
        const float la = logits[static_cast<std::size_t>(a)];
        const float lb = logits[static_cast<std::size_t>(b)];
        return la > lb || (la == lb && a < b);
    };
    if (keep < order.size()) {
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(keep),
                          order.end(), cmp);
    } else {
        std::sort(order.begin(), order.end(), cmp);
    }

    const double max_logit = static_cast<double>(logits[static_cast<std::size_t>(order.front())]);
    std::vector<double> weights(keep);
    double total = 0.0;
    for (std::size_t i = 0; i < keep; ++i) {
        weights[i] =
            std::exp((static_cast<double>(logits[static_cast<std::size_t>(order[i])]) - max_logit) /
                     config_.temperature);
        total += weights[i];
    }
    if (!std::isfinite(total) || total <= 0.0)
        return order.front();

    double cumulative = 0.0;
    std::size_t nucleus = keep;
    for (std::size_t i = 0; i < keep; ++i) {
        cumulative += weights[i] / total;
        if (cumulative >= config_.top_p) {
            nucleus = i + 1;
            break;
        }
    }
    std::discrete_distribution<std::size_t> dist(
        weights.begin(), weights.begin() + static_cast<std::ptrdiff_t>(nucleus));
    return order[dist(rng_)];
}

} // namespace trtmc::aria
