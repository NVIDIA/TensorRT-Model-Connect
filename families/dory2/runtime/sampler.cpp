/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/dory2/runtime/sampler.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace trtmc::dory2 {
namespace {

bool top_p_enabled(double top_p) {
    return top_p > 0.0 && top_p < 1.0;
}

SampleResult argmax(const float* logits, std::int32_t vocab_size, const SamplingParams& params) {
    const auto* best = std::max_element(logits, logits + vocab_size);
    const auto token = static_cast<std::int32_t>(best - logits);
    return {token, is_eos_token(params, token)};
}

class GreedySampler final : public Sampler {
  public:
    SampleResult sample(const float* logits, std::int32_t vocab_size,
                        const SamplingParams& params) override {
        return argmax(logits, vocab_size, params);
    }
};

std::uint64_t mix_seed(std::uint64_t seed) {
    seed += 0x9e3779b97f4a7c15ULL;
    seed = (seed ^ (seed >> 30)) * 0xbf58476d1ce4e5b9ULL;
    seed = (seed ^ (seed >> 27)) * 0x94d049bb133111ebULL;
    return seed ^ (seed >> 31);
}

class RandomSampler final : public Sampler {
  public:
    explicit RandomSampler(std::uint64_t seed) : state_(mix_seed(seed)) {
        if (state_ == 0)
            state_ = 1;
    }

    SampleResult sample(const float* logits, std::int32_t vocab_size,
                        const SamplingParams& params) override {
        const double temperature = params.temperature;
        const double top_p = params.top_p;
        const double min_p = params.min_p;
        if (temperature == 0.0 || top_p == 0.0 || params.top_k == 1)
            return argmax(logits, vocab_size, params);

        const std::int32_t k = params.top_k == 0 ? vocab_size : std::min(params.top_k, vocab_size);
        std::vector<std::int32_t> order(static_cast<std::size_t>(vocab_size));
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + k, order.end(),
                          [&](std::int32_t a, std::int32_t b) {
                              return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
                          });
        std::vector<double> probs(static_cast<std::size_t>(k));
        const double top = logits[order[0]];
        double total = 0.0;
        for (std::int32_t i = 0; i < k; ++i) {
            const double scaled = (logits[order[static_cast<std::size_t>(i)]] - top) / temperature;
            probs[static_cast<std::size_t>(i)] = std::exp(scaled);
            total += probs[static_cast<std::size_t>(i)];
        }
        for (auto& p : probs)
            p /= total;

        std::int32_t keep = k;
        if (min_p > 0.0) {
            keep = 0;
            while (keep < k && probs[static_cast<std::size_t>(keep)] >= min_p * probs[0])
                ++keep;
            keep = std::max(keep, 1);
        }
        if (top_p_enabled(top_p)) {
            double cumulative = 0.0;
            std::int32_t kept = 0;
            while (kept < keep) {
                cumulative += probs[static_cast<std::size_t>(kept++)];
                if (cumulative >= top_p)
                    break;
            }
            keep = std::max(kept, 1);
        }
        const double kept_total = std::accumulate(probs.begin(), probs.begin() + keep, 0.0);

        state_ ^= state_ << 13;
        state_ ^= state_ >> 7;
        state_ ^= state_ << 17;
        const double u = static_cast<double>(state_ & 0xFFFFFFFFULL) / 4294967296.0 * kept_total;
        double cumulative = 0.0;
        for (std::int32_t i = 0; i < keep; ++i) {
            cumulative += probs[static_cast<std::size_t>(i)];
            if (u < cumulative) {
                const auto token = order[static_cast<std::size_t>(i)];
                return {token, is_eos_token(params, token)};
            }
        }
        const auto token = order[static_cast<std::size_t>(keep - 1)];
        return {token, is_eos_token(params, token)};
    }

  private:
    std::uint64_t state_;
};

} // namespace

bool is_eos_token(const SamplingParams& params, std::int32_t token_id) {
    return std::find(params.eos_token_ids.begin(), params.eos_token_ids.end(), token_id) !=
           params.eos_token_ids.end();
}

std::unique_ptr<Sampler> create_sampler(const SamplingParams& params) {
    if (params.temperature == 0.0 || params.top_p == 0.0 || params.top_k == 1)
        return std::make_unique<GreedySampler>();
    std::uint64_t seed = 0;
    if (params.seed >= 0) {
        seed = static_cast<std::uint64_t>(params.seed);
    } else {
        std::random_device rd;
        seed = (static_cast<std::uint64_t>(rd()) << 32) ^ static_cast<std::uint64_t>(rd());
    }
    return std::make_unique<RandomSampler>(seed);
}

} // namespace trtmc::dory2
