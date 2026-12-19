/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <random>

namespace trtmc::kandinsky6 {

// PyTorch 2.12-compatible CPU MT19937 + 16-element Box-Muller Gaussian stream matching
// non-vectorized `torch.randn(..., dtype=torch.float32)` and `torch.randn(...,
// dtype=torch.bfloat16)` draw counts and block ordering.
class TorchCpuGenerator {
  public:
    explicit TorchCpuGenerator(std::uint32_t seed) : engine_(seed) {}

    void normal_f32(float* out, std::size_t count);
    void normal_bf16(std::uint16_t* out, std::size_t count);
    void normal_bf16_as_f32(float* out, std::size_t count);

  private:
    float uniform_f32();
    double uniform_f64();
    float scalar_normal();

    std::mt19937 engine_;
    bool has_cached_normal_{false};
    float cached_normal_{0.0F};
};

} // namespace trtmc::kandinsky6
