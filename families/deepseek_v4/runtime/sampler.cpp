/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deepseek_v4/runtime/sampler.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace trtmc::deepseek_v4 {

namespace {

constexpr float kEpsilon = 1e-6F;

void require_sampling_params(const SamplingParams& params) {
    const auto unit = [](float value) { return value >= 0.0F && value <= 1.0F; };
    if (params.top_k < 0 || params.seed < -1 || !std::isfinite(params.temperature) ||
        params.temperature < 0.0F || !unit(params.top_p) || !unit(params.min_p))
        throw std::invalid_argument("Invalid DeepSeek-V4 sampling parameters");
}

bool top_p_enabled(float top_p) {
    return top_p > 0.0F && top_p < 1.0F;
}

void require_finite_logits(const float* logits, std::int32_t vocab_size) {
    if (logits == nullptr || vocab_size <= 0 ||
        !std::all_of(logits, logits + vocab_size, [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("DeepSeek-V4 sampler requires finite logits");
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
        require_sampling_params(params);
        require_finite_logits(logits, vocab_size);
        return argmax(logits, vocab_size, params);
    }
};

// SplitMix64 seed mixer adapted from Sebastiano Vigna's public-domain (CC0 1.0) implementation;
// see families/deepseek_v4/NOTICE.
std::uint64_t mix_seed(std::uint64_t seed) {
    seed += 0x9E3779B97F4A7C15ULL;
    seed = (seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9ULL;
    seed = (seed ^ (seed >> 27)) * 0x94D049BB133111EBULL;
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
        require_sampling_params(params);
        require_finite_logits(logits, vocab_size);
        const float temperature = params.temperature;
        const float top_p = params.top_p;
        const float min_p = params.min_p;
        if (temperature == 0.0F || top_p <= 0.0F)
            return argmax(logits, vocab_size, params);

        const bool full_vocab = params.top_k == 0 || (params.top_k == 1 && top_p_enabled(top_p));
        const std::int32_t k = full_vocab ? vocab_size : std::min(params.top_k, vocab_size);
        std::vector<std::int32_t> order(static_cast<std::size_t>(vocab_size));
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + k, order.end(),
                          [&](std::int32_t a, std::int32_t b) { return logits[a] > logits[b]; });
        std::vector<double> probs(static_cast<std::size_t>(k));
        const double top = static_cast<double>(logits[order[0]]);
        const double temp_d = static_cast<double>(temperature);
        double total = 0.0;
        for (std::int32_t i = 0; i < k; ++i) {
            const double scaled =
                (static_cast<double>(logits[order[static_cast<std::size_t>(i)]]) - top) / temp_d;
            probs[static_cast<std::size_t>(i)] = std::isfinite(scaled) ? std::exp(scaled) : 0.0;
            total += probs[static_cast<std::size_t>(i)];
        }
        for (auto& p : probs)
            p = total > 0.0 ? p / total : 1.0 / static_cast<double>(k);

        std::int32_t keep = k;
        if (min_p > 0.0F) {
            keep = 0;
            while (keep < k &&
                   probs[static_cast<std::size_t>(keep)] >= static_cast<double>(min_p) * probs[0])
                ++keep;
            keep = std::max(keep, 1);
        }
        if (top_p_enabled(top_p)) {
            double cumulative = 0.0;
            std::int32_t kept = 0;
            while (kept < keep) {
                cumulative += probs[static_cast<std::size_t>(kept++)];
                if (cumulative >= static_cast<double>(top_p))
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
    require_sampling_params(params);
    if (params.top_k == 1 && !top_p_enabled(params.top_p) && params.min_p == 0.0F &&
        params.seed < 0)
        return std::make_unique<GreedySampler>();
    return std::make_unique<RandomSampler>(
        params.seed >= 0 ? static_cast<std::uint64_t>(params.seed) : 42ULL);
}

} // namespace trtmc::deepseek_v4
