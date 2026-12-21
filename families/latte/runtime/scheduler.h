/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "trtmc/runtime/span.h"

#include <array>
#include <vector>

namespace trtmc::latte {

inline constexpr int kTrainingSteps = 1000;

std::array<float, 256> timestep_embedding(int timestep);

class DdimScheduler {
  public:
    DdimScheduler();
    static std::vector<int> timesteps(int steps);
    void step(int timestep, int steps, Span<float> latents, Span<const float> epsilon) const;

  private:
    std::array<float, kTrainingSteps> alpha_products_{};
};

} // namespace trtmc::latte
