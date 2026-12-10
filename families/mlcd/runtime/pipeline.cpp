/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mlcd/runtime/pipeline.h"

#include <limits>
#include <stdexcept>
#include <utility>

namespace trtmc::mlcd {

Pipeline::Pipeline(std::unique_ptr<ITrtModule> engine, RuntimeConfig config)
    : engine_(std::move(engine)), config_(std::move(config)) {
    if (!engine_ || !engine_->ok() || config_.hidden_size <= 0)
        throw std::invalid_argument("mlcd requires a valid engine and positive hidden size");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImageToPooledFeatures>(*this)};
}

internal::PooledFeaturesResult Pipeline::run(const internal::ImageToPooledFeaturesRequest& request,
                                             internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("mlcd has no runtime configuration");
    const auto& image = request.image;
    if (image.format != internal::ImageFormat::Float32 || image.channels != 3 ||
        image.data == nullptr || image.height == 0 || image.width == 0 ||
        image.height > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        image.width > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        static_cast<std::uint64_t>(image.height) >
            std::numeric_limits<std::size_t>::max() / image.width / 3 / sizeof(float) ||
        image.byte_size != static_cast<std::size_t>(image.height) * image.width * 3 * sizeof(float))
        throw std::invalid_argument("mlcd requires contiguous float32 RGB input");
    auto pixels = preprocess_mlcd_image(static_cast<const float*>(image.data),
                                        static_cast<std::int32_t>(image.height),
                                        static_cast<std::int32_t>(image.width), config_.preprocess);
    Tensor input{pixels.data(),
                 {1, 3, config_.preprocess.input_image_h, config_.preprocess.input_image_w},
                 DType::kFloat32};
    const auto output = engine_->forward({{"pixel_values", input}});
    const auto found = output.find("pooled_features");
    const std::vector<std::int64_t> expected{1, config_.hidden_size};
    if (found == output.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != expected)
        throw std::runtime_error("mlcd engine returned unusable pooled features");
    const auto* values = static_cast<const float*>(found->second.data);
    internal::PooledFeaturesResult result;
    result.values.assign(values, values + config_.hidden_size);
    result.pooling = "cls";
    result.normalization = "layer_norm";
    return result;
}

} // namespace trtmc::mlcd
