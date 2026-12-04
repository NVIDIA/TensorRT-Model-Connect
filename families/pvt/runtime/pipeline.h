/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/pvt/runtime/image_preprocess.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

namespace trtmc::pvt {

class Pipeline final : public IImageClassification {
  public:
    Pipeline(std::unique_ptr<ITrtModule> classifier, PvtPreprocessConfig preprocess,
             std::int32_t classes);
    ClassificationResult classify(const float* pixels, std::int32_t height,
                                  std::int32_t width) override;

  private:
    std::unique_ptr<ITrtModule> classifier_;
    PvtPreprocessConfig preprocess_;
    std::int32_t classes_;
};

} // namespace trtmc::pvt
