/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <memory>
#include <mutex>
namespace trtmc::vivit {
class Pipeline final : public IVideoClassification {
  public:
    Pipeline(std::unique_ptr<ITrtModule> classifier, std::int32_t classes);
    ClassificationResult classify(const VideoClassificationRequest& request) override;

  private:
    std::mutex execution_;
    std::unique_ptr<ITrtModule> classifier_;
    std::int32_t classes_;
};
} // namespace trtmc::vivit
