/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/model.h"
#include "trtmc/internal/perception.h"
#include "trtmc/runtime/trt_module.h"

#include <cstdint>
#include <memory>
#include <string>

namespace trtmc {

class MogePipeline final : public internal::IModel, public internal::IImageToMetricGeometry {
  public:
    explicit MogePipeline(std::unique_ptr<ITrtModule> model);

    const char* task() const noexcept override {
        return internal::IImageToMetricGeometry::kTask.data();
    }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImageToMetricGeometry>(*this)};
    }
    internal::MetricGeometryResult run(const internal::ImageToMetricGeometryRequest&,
                                       internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> model_;
    int32_t min_image_height_{0};
    int32_t min_image_width_{0};
    int32_t max_image_height_{0};
    int32_t max_image_width_{0};
};

} // namespace trtmc
