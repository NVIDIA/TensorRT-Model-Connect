/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "trtmc/internal/model.h"
#include "trtmc/internal/perception.h"
#include "trtmc/runtime/trt_module.h"
namespace trtmc::deimv2 {
class Pipeline final : public internal::IModel, public internal::IImageToBoxes {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, int32_t queries, int32_t labels);
    const char* task() const noexcept override { return "image_to_boxes"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::DetectedBoxesResult run(const internal::ImageToBoxesRequest&,
                                      internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> engine_;
    int32_t queries_, labels_;
};
} // namespace trtmc::deimv2
