/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/imagegpt/runtime/image_preprocess.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>

namespace trtmc::imagegpt {

struct RuntimeConfig {
    ImagegptPreprocessConfig preprocess;
    std::int32_t hidden_size{0};
};

class Pipeline final : public internal::IModel, public internal::IImageToTokenFeatures {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, RuntimeConfig config);
    const char* task() const noexcept override { return "image_to_token_features"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::ImageTokenFeaturesResult run(const internal::ImageToTokenFeaturesRequest& request,
                                           internal::ConfigView config) override;

  private:
    std::unique_ptr<ITrtModule> engine_;
    RuntimeConfig config_;
};

} // namespace trtmc::imagegpt
