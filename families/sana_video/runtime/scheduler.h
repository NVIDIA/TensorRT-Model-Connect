/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <vector>

namespace trtmc::sana_video {

// Largest strictly decreasing integer grid under the checkpoint flow shift.
inline constexpr int kMaxInferenceSteps = 132;

// Flow-matching DPM-Solver++ with the checkpoint's second-order midpoint update.
class FlowScheduler {
  public:
    explicit FlowScheduler(int steps);

    int timestep() const;
    void advance(std::vector<float>& sample, const std::vector<float>& velocity);

  private:
    std::vector<double> sigmas_;
    std::vector<int> timesteps_;
    std::vector<double> previous_clean_;
    std::size_t step_{0};
};

float guided_velocity(float unconditioned, float conditioned, double scale);

} // namespace trtmc::sana_video
