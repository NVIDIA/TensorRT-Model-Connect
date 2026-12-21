/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>

namespace trtmc::video_llava {

struct SamplingParams {
    double temperature{1.0};
    int64_t top_k{1};
    double top_p{1.0};
    int64_t seed{-1};
};

class Sampler {
  public:
    explicit Sampler(const SamplingParams& params);

    bool greedy() const;
    int32_t next(const float* logits, int32_t vocab_size);

  private:
    SamplingParams params_;
    uint64_t state_;
};

} // namespace trtmc::video_llava
