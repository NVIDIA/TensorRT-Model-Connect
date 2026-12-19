/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/birefnet/runtime/image_preprocess_seam.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/perception.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>

namespace trtmc {

struct BiRefNetRuntimeConfig {
    BiRefNetPreprocessConfig preprocess;
    float mask_threshold{0.5F};
};

class BiRefNetSegmentationPipeline final : public internal::IModel,
                                           public internal::IImageToSemanticSegmentation {
  public:
    BiRefNetSegmentationPipeline(std::unique_ptr<ITrtModule> model, BiRefNetRuntimeConfig config);

    const char* task() const noexcept override {
        return internal::IImageToSemanticSegmentation::kTask.data();
    }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImageToSemanticSegmentation>(*this)};
    }
    internal::SemanticSegmentationResult run(const internal::ImageToSemanticSegmentationRequest&,
                                             internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> model_;
    BiRefNetRuntimeConfig config_;
};

} // namespace trtmc
