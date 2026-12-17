/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>

namespace trtmc::inkling2_loop {

struct SamplingParams {
    double temperature{0.0};
    std::int32_t top_k{0};
    double top_p{1.0};
    std::int64_t seed{-1};
};

class Sampler {
  public:
    explicit Sampler(const SamplingParams& params);

    bool greedy() const noexcept;
    std::int32_t next(const float* logits, std::int32_t vocab_size);

  private:
    SamplingParams params_;
    std::uint64_t state_;
};

} // namespace trtmc::inkling2_loop
