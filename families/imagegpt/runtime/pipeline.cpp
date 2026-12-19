/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/imagegpt/runtime/pipeline.h"

#include <limits>
#include <stdexcept>
#include <utility>

namespace trtmc::imagegpt {

Pipeline::Pipeline(std::unique_ptr<ITrtModule> engine, RuntimeConfig config)
    : engine_(std::move(engine)), config_(std::move(config)) {
    if (!engine_ || !engine_->ok() || config_.hidden_size <= 0 ||
        config_.preprocess.image_size <= 0 || config_.preprocess.clusters.empty())
        throw std::invalid_argument("imagegpt requires a valid engine and pixel-grid metadata");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImageToTokenFeatures>(*this)};
}

internal::ImageTokenFeaturesResult
Pipeline::run(const internal::ImageToTokenFeaturesRequest& request, internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("imagegpt has no runtime configuration");
    const auto& image = request.image;
    if (image.format != internal::ImageFormat::Float32 || image.channels != 3 ||
        image.data == nullptr || image.height == 0 || image.width == 0 ||
        image.height > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        image.width > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        static_cast<std::uint64_t>(image.height) >
            std::numeric_limits<std::size_t>::max() / image.width / 3 / sizeof(float) ||
        image.byte_size != static_cast<std::size_t>(image.height) * image.width * 3 * sizeof(float))
        throw std::invalid_argument("imagegpt requires contiguous float32 RGB input");
    auto ids = preprocess_imagegpt_image(
        static_cast<const float*>(image.data), static_cast<std::int32_t>(image.height),
        static_cast<std::int32_t>(image.width), config_.preprocess);
    Tensor input{ids.data(), {1, static_cast<std::int64_t>(ids.size())}, DType::kInt32};
    const auto outputs = engine_->forward({{"input_ids", input}});
    const auto found = outputs.find("last_hidden_state");
    const std::vector<std::int64_t> expected{1, static_cast<std::int64_t>(ids.size()),
                                             config_.hidden_size};
    if (found == outputs.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != expected)
        throw std::runtime_error("imagegpt engine returned unusable token features");
    const auto* values = static_cast<const float*>(found->second.data);
    internal::ImageTokenFeaturesResult result;
    result.features.rows = ids.size();
    result.features.columns = config_.hidden_size;
    result.features.values.assign(values, values + found->second.numel());
    const auto grid = static_cast<std::uint64_t>(config_.preprocess.image_size);
    result.grid_rows = result.grid_columns = grid;
    for (std::uint64_t row = 0; row < grid; ++row) {
        for (std::uint64_t column = 0; column < grid; ++column) {
            internal::ImageFeatureToken token;
            token.role = internal::ImageFeatureTokenRole::Patch;
            token.grid_row = row;
            token.grid_column = column;
            token.x_min = static_cast<float>(column) / grid;
            token.x_max = static_cast<float>(column + 1) / grid;
            token.y_min = static_cast<float>(row) / grid;
            token.y_max = static_cast<float>(row + 1) / grid;
            result.tokens.push_back(token);
        }
    }
    return result;
}

} // namespace trtmc::imagegpt
