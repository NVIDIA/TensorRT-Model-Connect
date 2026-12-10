/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/dinov3/runtime/image_preprocess.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace trtmc {

struct Dinov3FeatureLayout {
    std::uint32_t grid_rows{}, grid_columns{}, register_count{};
    internal::ImageFeatureTokenRole global_role{internal::ImageFeatureTokenRole::Class};
};

class Dinov3ImageFeaturePipeline final : public IImageFeatureExtractor,
                                         public internal::IModel,
                                         public internal::IImageToTokenAndPooledFeatures {
  public:
    explicit Dinov3ImageFeaturePipeline(std::unique_ptr<ITrtModule> model,
                                        Dinov3PreprocessConfig preprocess_config = {},
                                        std::string model_id = "",
                                        std::optional<Dinov3FeatureLayout> layout = {});

    const char* task() const noexcept override {
        return layout_ ? internal::IImageToTokenAndPooledFeatures::kTask.data()
                       : IImageFeatureExtractor::kTask;
    }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::ImageTokenAndPooledFeaturesResult
    run(const internal::ImageToTokenAndPooledFeaturesRequest&, internal::ConfigView) override;
    ImageFeaturesResult extract_image_features(const float* pixels, int32_t height,
                                               int32_t width) override;

  private:
    std::unique_ptr<ITrtModule> model_;
    Dinov3PreprocessConfig preprocess_config_;
    std::string model_id_;
    std::optional<Dinov3FeatureLayout> layout_;
    ImageFeaturesResult extract(std::vector<float> pixel_values);
    void validate_feature_shapes(const std::vector<int64_t>& hidden,
                                 const std::vector<int64_t>& pooled) const;

    std::size_t hidden_count_{0};
    std::size_t pooler_count_{0};
    std::vector<int64_t> hidden_shape_;
    std::vector<int64_t> pooler_shape_;
};

} // namespace trtmc
