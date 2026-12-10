/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/vit_mae/runtime/image_preprocess.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

namespace trtmc::vit_mae {

struct Config {
    VitMaePreprocessConfig preprocess;
    std::int32_t patch_size{16};
    std::int32_t patches{196};
    std::int32_t kept{49};
    std::int32_t hidden_size{768};
};

class Pipeline final : public internal::IModel, public internal::IImageToTokenFeatures {
  public:
    Pipeline(std::unique_ptr<ITrtModule> module, Config config);
    const char* task() const noexcept override { return "image_to_token_features"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::ImageTokenFeaturesResult run(const internal::ImageToTokenFeaturesRequest& request,
                                           internal::ConfigView config) override;

  private:
    std::unique_ptr<ITrtModule> module_;
    Config config_;
};

} // namespace trtmc::vit_mae
