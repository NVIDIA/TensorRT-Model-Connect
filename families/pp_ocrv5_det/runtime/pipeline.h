/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "trtmc/internal/model.h"
#include "trtmc/internal/perception.h"
#include "trtmc/runtime/trt_module.h"
namespace trtmc::pp_ocrv5_det {
class Pipeline final : public internal::IModel, public internal::IImageToSemanticSegmentation {
  public:
    explicit Pipeline(std::unique_ptr<ITrtModule> engine);
    const char* task() const noexcept override { return "image_to_semantic_segmentation"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::SemanticSegmentationResult run(const internal::ImageToSemanticSegmentationRequest&,
                                             internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> engine_;
};
} // namespace trtmc::pp_ocrv5_det
