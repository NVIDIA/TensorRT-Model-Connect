/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/internal/model.h"
#include "trtmc/internal/perception.h"
#include "trtmc/runtime/trt_module.h"
namespace trtmc::dfine {
class Pipeline final : public internal::IModel, public internal::IImageToBoxes {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, int queries, int labels);
    const char* task() const noexcept override { return internal::IImageToBoxes::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImageToBoxes>(*this)};
    }
    internal::DetectedBoxesResult run(const internal::ImageToBoxesRequest& request,
                                      internal::ConfigView config) override;

  private:
    std::unique_ptr<ITrtModule> engine_;
    int queries_, labels_;
};
} // namespace trtmc::dfine
