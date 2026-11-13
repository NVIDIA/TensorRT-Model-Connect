/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/pixio/runtime/image_preprocess.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
#include <string>
#include <vector>

namespace trtmc {

struct PixioRuntimeConfig {
    PixioPreprocessConfig preprocess;
    std::int32_t patch_size{14};
    std::int32_t grid{16};
    std::int32_t hidden_size{768};
    std::int32_t resample{3};
    std::int32_t class_tokens{8};
};

// One engine returns all class and patch rows. Pooling averages only the
// class rows from that same evaluation, preserving the checkpoint's contract.
class PixioPipeline final : public internal::IModel,
                            public internal::IImageToTokenAndPooledFeatures {
  public:
    PixioPipeline(std::unique_ptr<ITrtModule> engine, PixioRuntimeConfig config,
                  std::string primary_task);

    const char* task() const noexcept override { return primary_task_.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override;

    internal::ImageTokenAndPooledFeaturesResult
    run(const internal::ImageToTokenAndPooledFeaturesRequest& request,
        internal::ConfigView config) override;

  private:
    std::unique_ptr<ITrtModule> engine_;
    PixioRuntimeConfig config_;
    std::string primary_task_;
};

} // namespace trtmc
