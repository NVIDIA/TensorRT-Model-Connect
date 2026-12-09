/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/depth_anything/runtime/image_preprocess_seam.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/perception.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>

namespace trtmc {

class DepthAnythingPipeline final : public internal::IModel,
                                    public internal::IImageToRelativeDepth {
  public:
    DepthAnythingPipeline(std::unique_ptr<ITrtModule> model,
                          DepthAnythingPreprocessConfig preprocess_config);

    const char* task() const noexcept override { return kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImageToRelativeDepth>(*this)};
    }
    internal::RelativeDepthResult run(const internal::ImageToRelativeDepthRequest& request,
                                      internal::ConfigView config) override;

  private:
    std::unique_ptr<ITrtModule> model_;
    DepthAnythingPreprocessConfig preprocess_config_;
};

} // namespace trtmc
