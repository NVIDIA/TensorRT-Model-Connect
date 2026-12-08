/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/sapiens2/runtime/image_preprocess.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <memory>
#include <mutex>
namespace trtmc::sapiens2 {
class Pipeline final : public IKeypointDetection {
  public:
    Pipeline(std::unique_ptr<ITrtModule> pose, std::unique_ptr<ITrtModule> postprocess,
             std::array<float, 3> mean, std::array<float, 3> std);
    KeypointDetectionResult detect_keypoints(const KeypointDetectionRequest& request) override;

  private:
    std::mutex pose_mutex_;
    std::unique_ptr<ITrtModule> pose_, post_;
    std::array<float, 3> mean_, std_;
};
} // namespace trtmc::sapiens2
