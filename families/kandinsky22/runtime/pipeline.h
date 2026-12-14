/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>

namespace trtmc::kandinsky22 {
struct ScheduleStep {
    float time{}, alpha_sqrt{}, beta_sqrt{}, original_coeff{}, sample_coeff{}, noise_std{};
};
struct RuntimeConfig {
    int height{}, width{}, embedding_size{}, latent_side{}, latent_channels{};
    std::vector<std::vector<ScheduleStep>> schedules;
};
class Pipeline final : public internal::IModel, public internal::IEmbeddingToImage {
  public:
    Pipeline(std::unique_ptr<ITrtModule>, std::unique_ptr<ITrtModule>, RuntimeConfig);
    const char* task() const noexcept override { return "embedding_to_image"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::ImageResult run(const internal::EmbeddingToImageRequest&,
                              internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> denoiser_, decoder_;
    RuntimeConfig config_;
};
} // namespace trtmc::kandinsky22
