/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/deformable_detr/runtime/box_decode.h"
#include "families/deformable_detr/runtime/image_preprocess_seam.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/perception.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>

namespace trtmc {

struct DeformableDetrRuntimeConfig {
    DeformableDetrPreprocessConfig preprocess;
    std::int32_t resize_shortest_edge{800};
    std::int32_t resize_longest_edge{1333};
    std::int32_t num_queries{300};
    std::int32_t num_labels{91};
    float score_threshold{0.3F};
    // The reference post-processor's own default, which is not the query count.
    std::int32_t top_k{100};
};

class DeformableDetrObjectDetectionPipeline final : public internal::IModel,
                                                    public internal::IImageToBoxes {
  public:
    DeformableDetrObjectDetectionPipeline(std::unique_ptr<ITrtModule> model,
                                          DeformableDetrRuntimeConfig config);

    const char* task() const noexcept override { return internal::IImageToBoxes::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImageToBoxes>(*this)};
    }
    internal::DetectedBoxesResult run(const internal::ImageToBoxesRequest& request,
                                      internal::ConfigView config) override;

  private:
    std::unique_ptr<ITrtModule> model_;
    DeformableDetrRuntimeConfig config_;
};

} // namespace trtmc
