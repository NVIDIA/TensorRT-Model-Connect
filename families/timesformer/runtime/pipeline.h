/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <memory>
#include <mutex>

namespace trtmc::timesformer {

class Pipeline final : public IVideoClassification {
  public:
    explicit Pipeline(std::unique_ptr<ITrtModule> classifier);
    ClassificationResult classify(const VideoClassificationRequest& request) override;

  private:
    std::unique_ptr<ITrtModule> classifier_;
    std::mutex execution_;
};

} // namespace trtmc::timesformer
