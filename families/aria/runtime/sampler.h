/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <optional>
#include <random>
#include <vector>

namespace trtmc::aria {

constexpr int64_t kDefaultMaxNewTokens = 128;

struct SamplingConfig {
    double temperature{1.0};
    int64_t top_k{1};
    double top_p{1.0};
    int64_t seed{-1};
};

int64_t generation_budget(std::optional<int64_t> requested, int64_t capacity,
                          int64_t prompt_tokens);

class Sampler {
  public:
    explicit Sampler(const SamplingConfig& config);
    int32_t sample(const std::vector<float>& logits);

  private:
    SamplingConfig config_;
    std::mt19937_64 rng_;
};

} // namespace trtmc::aria
