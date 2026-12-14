/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>

namespace trtmc::kandinsky {

std::vector<int> prior_timesteps(int count);
std::vector<int> decoder_timesteps(int count);
float guided_prediction(float negative, float positive, float guidance);
float prior_step(float sample, float prediction, float noise, double alpha, double previous);
float decoder_step(float sample, float epsilon, double alpha, double previous);

class Noise {
  public:
    explicit Noise(std::uint64_t seed) : state_(seed) {}
    float next();
    std::vector<float> generate(std::size_t count);

  private:
    double uniform_open();
    std::uint64_t state_;
    bool have_spare_{false};
    double spare_{0.0};
};

} // namespace trtmc::kandinsky
