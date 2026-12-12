/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace trtmc::radio {

class Pipeline final : public internal::IModel,
                       public internal::IImageToTokenAndPooledFeatures,
                       public internal::IImageToTokenFeatures,
                       public internal::IImageToPooledFeatures {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, std::string primary_task);

    const char* task() const noexcept override { return primary_task_.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override;

    internal::ImageTokenAndPooledFeaturesResult
    run(const internal::ImageToTokenAndPooledFeaturesRequest& request,
        internal::ConfigView config) override;

    internal::ImageTokenFeaturesResult run(const internal::ImageToTokenFeaturesRequest& request,
                                           internal::ConfigView config) override;

    internal::PooledFeaturesResult run(const internal::ImageToPooledFeaturesRequest& request,
                                       internal::ConfigView config) override;

  private:
    internal::ImageTokenAndPooledFeaturesResult extract(const internal::ImageView& image,
                                                        internal::ConfigView config);

    std::unique_ptr<ITrtModule> engine_;
    std::string primary_task_;
};

} // namespace trtmc::radio
