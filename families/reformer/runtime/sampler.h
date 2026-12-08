/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <vector>

namespace trtmc::reformer {

struct SamplingParams {
    double temperature{1.0};
    std::int32_t top_k{1};
    double top_p{1.0};
    double min_p{0.0};
    std::int64_t seed{-1};
};

class Sampler {
  public:
    explicit Sampler(const SamplingParams& params);

    std::int32_t sample(const std::vector<float>& logits);

  private:
    double uniform();

    SamplingParams params_;
    bool greedy_;
    std::uint64_t state_;
};

} // namespace trtmc::reformer
