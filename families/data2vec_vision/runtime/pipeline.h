/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/data2vec_vision/runtime/image_preprocess.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
#include <string>
#include <vector>

namespace trtmc {

struct Data2VecVisionRuntimeConfig {
    Data2VecVisionPreprocessConfig preprocess;
    std::int32_t patch_size{16};
    std::int32_t grid{14};
    std::int32_t hidden_size{768};
    std::int32_t resample{3};
};

// Native unmasked backbone tokens, including the class row.
class Data2VecVisionPipeline final : public internal::IModel,
                                     public internal::IImageToTokenFeatures {
  public:
    Data2VecVisionPipeline(std::unique_ptr<ITrtModule> engine, Data2VecVisionRuntimeConfig config,
                           std::string primary_task);

    const char* task() const noexcept override { return primary_task_.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override;

    internal::ImageTokenFeaturesResult run(const internal::ImageToTokenFeaturesRequest& request,
                                           internal::ConfigView config) override;

  private:
    std::unique_ptr<ITrtModule> engine_;
    Data2VecVisionRuntimeConfig config_;
    std::string primary_task_;
};

} // namespace trtmc
