/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/hyperclovax_vision/runtime/image_preprocess.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>

namespace trtmc::hyperclovax_vision {

struct RuntimeConfig {
    HyperClovaXVisionPreprocessConfig preprocess;
    struct Output {
        std::string name;
        std::int32_t channels{0}, stride{0};
    };
    std::vector<Output> outputs;
};

class Pipeline final : public internal::IModel, public internal::IImageToSpatialFeatures {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, RuntimeConfig config);
    const char* task() const noexcept override { return "image_to_spatial_features"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::SpatialFeaturesResult run(const internal::ImageToSpatialFeaturesRequest& request,
                                        internal::ConfigView config) override;

  private:
    std::unique_ptr<ITrtModule> engine_;
    RuntimeConfig config_;
};

} // namespace trtmc::hyperclovax_vision
