/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/qwen4_moe_fp8/runtime/sampler.h"

#include "trtmc/task.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace trtmc {

namespace {

Qwen4Fp8SampleResult argmax_over_logits(const float* logits, int32_t vocab_size,
                                        const Qwen4Fp8SamplingParams& params) {
    Qwen4Fp8SampleResult result;
    const float* best = logits;
    for (int32_t i = 1; i < vocab_size; ++i) {
        if (logits[i] > *best)
            best = logits + i;
    }
    result.token_id = static_cast<int32_t>(best - logits);
    result.logprob = 0.0F;
    result.is_eos = params.is_eos(result.token_id);
    return result;
}

struct FilteredDistribution {
    std::vector<int32_t> indices;
    std::vector<float> probs;
    int32_t keep{0};
};

constexpr float kSamplingEpsilon = 1e-6F;

float sanitized_temperature(float temperature) {
    if (!std::isfinite(temperature))
        return 1.0F;
    return std::max(temperature, 0.0F);
}

float sanitized_top_p(float top_p) {
    if (!std::isfinite(top_p))
        return 1.0F;
    return std::min(std::max(top_p, 0.0F), 1.0F);
}

float sanitized_min_p(float min_p) {
    if (!std::isfinite(min_p))
        return 0.0F;
    return std::min(std::max(min_p, 0.0F), 1.0F);
}

bool top_p_enabled(float top_p) {
    return top_p > 0.0F && top_p < 1.0F;
}

bool greedy_equivalent(const Qwen4Fp8SamplingParams& params) {
    const float temperature = sanitized_temperature(params.temperature);
    const float top_p = sanitized_top_p(params.top_p);
    return temperature < kSamplingEpsilon || top_p <= 0.0F ||
           (params.top_k == 1 && !top_p_enabled(top_p));
}

void topk_indices_and_softmax(FilteredDistribution& dist, const float* logits, int32_t n, int32_t k,
                              float temperature) {
    dist.indices.resize(static_cast<std::size_t>(n));
    std::iota(dist.indices.begin(), dist.indices.end(), 0);
    std::partial_sort(dist.indices.begin(), dist.indices.begin() + k, dist.indices.end(),
                      [&](int32_t a, int32_t b) {
                          return logits[static_cast<std::size_t>(a)] >
                                 logits[static_cast<std::size_t>(b)];
                      });
    const float max_logit = logits[static_cast<std::size_t>(dist.indices[0])];
    dist.probs.resize(static_cast<std::size_t>(k));
    float sum = 0.0F;
    for (int32_t i = 0; i < k; ++i) {
        const float scaled =
            (logits[static_cast<std::size_t>(dist.indices[static_cast<std::size_t>(i)])] -
             max_logit) /
            temperature;
        dist.probs[static_cast<std::size_t>(i)] = std::isfinite(scaled) ? std::exp(scaled) : 0.0F;
        sum += dist.probs[static_cast<std::size_t>(i)];
    }
    if (sum > 0.0F) {
        for (int32_t i = 0; i < k; ++i)
            dist.probs[static_cast<std::size_t>(i)] /= sum;
    } else {
        const float uniform = 1.0F / static_cast<float>(k);
        for (int32_t i = 0; i < k; ++i)
            dist.probs[static_cast<std::size_t>(i)] = uniform;
    }
}

int32_t apply_min_p(const FilteredDistribution& dist, int32_t k, float min_p) {
    if (min_p <= 0.0F)
        return k;
    const float max_prob = dist.probs.empty() ? 1.0F : dist.probs[0];
    if (max_prob <= 0.0F)
        return k;
    const float min_prob = min_p * max_prob;
    int32_t keep = 0;
    while (keep < k && dist.probs[static_cast<std::size_t>(keep)] >= min_prob)
        ++keep;
    return std::max(keep, 1);
}

int32_t apply_top_p(const FilteredDistribution& dist, int32_t keep, float top_p) {
    if (!top_p_enabled(top_p))
        return keep;
    float cumulative = 0.0F;
    int32_t top_p_keep = 0;
    while (top_p_keep < keep) {
        cumulative += dist.probs[static_cast<std::size_t>(top_p_keep)];
        ++top_p_keep;
        if (cumulative >= top_p)
            break;
    }
    return std::max(top_p_keep, 1);
}

void renormalize_kept_prefix(FilteredDistribution& dist, int32_t keep) {
    float kept_sum = 0.0F;
    for (int32_t i = 0; i < keep; ++i)
        kept_sum += dist.probs[static_cast<std::size_t>(i)];
    if (kept_sum > 0.0F) {
        for (int32_t i = 0; i < keep; ++i)
            dist.probs[static_cast<std::size_t>(i)] /= kept_sum;
    } else {
        const float uniform = 1.0F / static_cast<float>(keep);
        for (int32_t i = 0; i < keep; ++i)
            dist.probs[static_cast<std::size_t>(i)] = uniform;
    }
}

FilteredDistribution build_filtered_distribution(const float* logits, int32_t vocab_size,
                                                 const Qwen4Fp8SamplingParams& params) {
    const int32_t n = vocab_size;
    const float temperature = sanitized_temperature(params.temperature);
    const float top_p = sanitized_top_p(params.top_p);
    const float min_p = sanitized_min_p(params.min_p);
    const bool unrestricted_k = params.top_k <= 0 || (params.top_k == 1 && top_p_enabled(top_p));
    const int32_t k = unrestricted_k ? n : std::min(params.top_k, n);
    FilteredDistribution dist;
    topk_indices_and_softmax(dist, logits, n, k, temperature);
    int32_t keep = apply_min_p(dist, k, min_p);
    keep = apply_top_p(dist, keep, top_p);
    if (keep < k)
        renormalize_kept_prefix(dist, keep);
    dist.keep = keep;
    return dist;
}

class Qwen4Fp8GreedySampler final : public Qwen4Fp8ISampler {
  public:
    Qwen4Fp8SampleResult sample(const float* logits, int32_t vocab_size,
                                const Qwen4Fp8SamplingParams& params) override {
        if (vocab_size <= 0 || logits == nullptr) {
            Qwen4Fp8SampleResult result;
            result.token_id = 0;
            result.is_eos = params.is_eos(0);
            return result;
        }
        return argmax_over_logits(logits, vocab_size, params);
    }
};

class Qwen4Fp8TopKSampler final : public Qwen4Fp8ISampler {
  public:
    explicit Qwen4Fp8TopKSampler(uint64_t initial_seed)
        : rng_state_(initial_seed == 0 ? 1 : initial_seed),
          initial_seed_(initial_seed == 0 ? 1 : initial_seed) {}

    Qwen4Fp8SampleResult sample(const float* logits, int32_t vocab_size,
                                const Qwen4Fp8SamplingParams& params) override {
        Qwen4Fp8SampleResult result;
        if (vocab_size <= 0 || logits == nullptr) {
            result.token_id = 0;
            result.is_eos = params.is_eos(0);
            return result;
        }

        if (greedy_equivalent(params))
            return argmax_over_logits(logits, vocab_size, params);

        const FilteredDistribution dist = build_filtered_distribution(logits, vocab_size, params);

        rng_state_ ^= rng_state_ << 13;
        rng_state_ ^= rng_state_ >> 7;
        rng_state_ ^= rng_state_ << 17;
        const double u = static_cast<double>(rng_state_ & 0xFFFFFFFF) / 4294967296.0;

        double cumulative = 0.0;
        std::size_t selected = 0;
        for (int32_t i = 0; i < dist.keep; ++i) {
            const auto index = static_cast<std::size_t>(i);
            const auto probability = dist.probs[index];
            if (probability <= 0.0F)
                continue;
            selected = index;
            cumulative += probability;
            if (u < cumulative)
                break;
        }

        result.token_id = dist.indices[selected];
        result.logprob = std::log(dist.probs[selected]);
        result.is_eos = params.is_eos(result.token_id);
        return result;
    }
    void reset() override { rng_state_ = initial_seed_; }

  private:
    uint64_t rng_state_;
    uint64_t initial_seed_;
};

} // namespace

Qwen4Fp8SamplingParams
qwen4_fp8_sampling_params_from_config(const TextGenerationConfig& cfg, int32_t default_eos,
                                      const std::vector<int32_t>& default_eos_ids) {
    Qwen4Fp8SamplingParams p;
    p.temperature = cfg.temperature;
    p.top_k = cfg.top_k;
    p.top_p = cfg.top_p;
    p.min_p = cfg.min_p;
    p.seed = cfg.seed;
    p.eos_token_id = (cfg.eos_token_id >= 0) ? cfg.eos_token_id : default_eos;
    p.eos_token_ids =
        cfg.eos_token_id >= 0 ? std::vector<int32_t>{cfg.eos_token_id} : default_eos_ids;
    return p;
}

std::unique_ptr<Qwen4Fp8ISampler> create_qwen4_fp8_sampler(const Qwen4Fp8SamplingParams& params) {
    if (greedy_equivalent(params)) {
        return std::make_unique<Qwen4Fp8GreedySampler>();
    }

    const uint64_t seed = (params.seed >= 0) ? static_cast<uint64_t>(params.seed) : 42ULL;
    return std::make_unique<Qwen4Fp8TopKSampler>(seed);
}

} // namespace trtmc
