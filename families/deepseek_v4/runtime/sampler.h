/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace trtmc::deepseek_v4 {

struct SamplingParams {
    float temperature{1.0F};
    std::int32_t top_k{1};
    float top_p{1.0F};
    float min_p{0.0F};
    std::int32_t seed{-1};
    std::vector<std::int32_t> eos_token_ids;
};

struct SampleResult {
    std::int32_t token_id{0};
    bool is_eos{false};
};

class Sampler {
  public:
    virtual ~Sampler() = default;
    virtual SampleResult sample(const float* logits, std::int32_t vocab_size,
                                const SamplingParams& params) = 0;
};

bool is_eos_token(const SamplingParams& params, std::int32_t token_id);
std::unique_ptr<Sampler> create_sampler(const SamplingParams& params);

} // namespace trtmc::deepseek_v4
