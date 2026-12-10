/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/hiera/runtime/image_preprocess.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>

namespace trtmc::hiera {

struct RuntimeConfig {
    HieraPreprocessConfig preprocess;
    std::int32_t hidden_size{0};
};

class Pipeline final : public internal::IModel, public internal::IImageToPooledFeatures {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, RuntimeConfig config);
    const char* task() const noexcept override { return "image_to_pooled_features"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::PooledFeaturesResult run(const internal::ImageToPooledFeaturesRequest& request,
                                       internal::ConfigView config) override;

  private:
    std::unique_ptr<ITrtModule> engine_;
    RuntimeConfig config_;
};

} // namespace trtmc::hiera
