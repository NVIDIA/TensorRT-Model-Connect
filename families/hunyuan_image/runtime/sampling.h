/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <vector>

namespace trtmc::hunyuan_image {

// The terminal zero is appended after the last model evaluation.
std::vector<float> flow_match_sigmas(int steps, float shift);

struct GuidanceConfig {
    float scale;
    float projected_scale;
    float momentum;
    float norm_threshold;
    float eta;
    int projected_start_step;
};

// Each request owns its guidance history. Both spans represent all latent channels and pixels
// for one image; projection and norms reduce across that entire image.
class Guidance {
  public:
    explicit Guidance(GuidanceConfig config) : config_(config) {}
    void apply(int step, std::vector<float>& conditioned, const std::vector<float>& unconditioned);

  private:
    GuidanceConfig config_;
    std::vector<double> momentum_;
};

} // namespace trtmc::hunyuan_image
