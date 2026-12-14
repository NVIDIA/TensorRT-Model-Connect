/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/ijepa/runtime/image_preprocess.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace trtmc::ijepa {

struct RuntimeConfig {
    PreprocessConfig preprocess;
    std::int32_t patch_h{14};
    std::int32_t patch_w{14};
    std::int32_t grid_rows{16};
    std::int32_t grid_cols{16};
    std::int32_t hidden_size{1280};
    std::int32_t resample{2};
};

RuntimeConfig parse_runtime_config(const char* data, std::size_t size);

class Pipeline final : public internal::IModel,
                       public internal::IImageToTokenAndPooledFeatures,
                       public internal::IImageToTokenFeatures,
                       public internal::IImageToPooledFeatures {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, RuntimeConfig config, std::string primary_task);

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
    RuntimeConfig config_;
    std::string primary_task_;
};

} // namespace trtmc::ijepa
