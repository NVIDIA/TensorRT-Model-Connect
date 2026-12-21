/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/lw_detr/runtime/image_preprocess.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/perception.h"
#include "trtmc/runtime/trt_module.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace trtmc::lw_detr {

class Pipeline final : public internal::IModel, public internal::IImageToBoxes {
  public:
    Pipeline(std::unique_ptr<ITrtModule> model, PreprocessConfig preprocess_config,
             std::int32_t queries, std::int32_t classes, float score_threshold = 0.5F,
             std::int32_t top_k = 100);

    const char* task() const noexcept override { return internal::IImageToBoxes::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImageToBoxes>(*this)};
    }
    internal::DetectedBoxesResult run(const internal::ImageToBoxesRequest& request,
                                      internal::ConfigView config) override;

  private:
    internal::DetectedBoxesResult detect(const float* pixels, std::int32_t height,
                                         std::int32_t width);

    std::unique_ptr<ITrtModule> model_;
    PreprocessConfig preprocess_config_;
    std::int32_t queries_;
    std::int32_t classes_;
    float score_threshold_;
    std::int32_t top_k_;
};

} // namespace trtmc::lw_detr
