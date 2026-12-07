/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"
namespace trtmc::dfine {
class Pipeline final : public IObjectDetection {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, int queries, int labels);
    ObjectDetectionResult detect(const float*, std::int32_t, std::int32_t) override;

  private:
    std::unique_ptr<ITrtModule> engine_;
    int queries_, labels_;
};
} // namespace trtmc::dfine
