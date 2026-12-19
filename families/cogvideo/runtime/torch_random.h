/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <random>

namespace trtmc::cogvideo {

// PyTorch CPU standard-normal generator: MT19937 seeded identically to
// torch.Generator("cpu").manual_seed(seed), 24-bit uniform [0, 1) draws,
// and 16-element Box-Muller blocks.
class TorchCpuGenerator {
  public:
    explicit TorchCpuGenerator(std::uint32_t seed) : engine_(seed) {}

    void normal(float* values, std::size_t count);

  private:
    float uniform();

    std::mt19937 engine_;
};

} // namespace trtmc::cogvideo
