/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/yolos/runtime/image_preprocess_seam.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/perception.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
#include <mutex>
#include <vector>

namespace trtmc {

class YolosObjectDetectionPipeline final : public internal::IModel, public internal::IImageToBoxes {
  public:
    YolosObjectDetectionPipeline(std::unique_ptr<ITrtModule> model,
                                 YolosPreprocessConfig preprocess_config);

    const char* task() const noexcept override { return internal::IImageToBoxes::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImageToBoxes>(*this)};
    }
    internal::DetectedBoxesResult run(const internal::ImageToBoxesRequest& request,
                                      internal::ConfigView config) override;

  private:
    std::unique_ptr<ITrtModule> model_;
    YolosPreprocessConfig preprocess_config_;
    std::mutex inference_mutex_;
};

} // namespace trtmc
