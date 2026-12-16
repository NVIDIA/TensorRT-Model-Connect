/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/prompt_depth_anything/runtime/image_preprocess.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <memory>

namespace trtmc {

class PromptDepthAnythingPipeline final : public IMonocularDepth {
  public:
    PromptDepthAnythingPipeline(
        std::unique_ptr<ITrtModule> model,
        prompt_depth_anything::PromptDepthAnythingPreprocessConfig preprocess_config);

    MonocularDepthResult estimate_depth(const float* pixels, int32_t height,
                                        int32_t width) override;

  private:
    std::unique_ptr<ITrtModule> model_;
    prompt_depth_anything::PromptDepthAnythingPreprocessConfig preprocess_config_;
};

} // namespace trtmc
