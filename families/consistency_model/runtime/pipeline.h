/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
namespace trtmc::consistency_model {
class Pipeline final : public internal::IModel, public internal::IClassIdToImage {
  public:
    explicit Pipeline(std::unique_ptr<ITrtModule>);
    const char* task() const noexcept override { return "class_id_to_image"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::ImageResult run(const internal::ClassIdToImageRequest&,
                              internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> engine_;
};
} // namespace trtmc::consistency_model
