/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pixio/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace trtmc {

namespace {

const Tensor& require_output(const TensorMap& outputs, const char* name,
                             std::size_t expected_numel) {
    const auto found = outputs.find(name);
    if (found == outputs.end())
        throw std::runtime_error(std::string("pixio engine did not return ") + name);
    const auto& tensor = found->second;
    if (tensor.data == nullptr || tensor.dtype != DType::kFloat32 ||
        tensor.numel() != expected_numel) {
        throw std::runtime_error(std::string("pixio engine returned an unusable ") + name);
    }
    return tensor;
}

} // namespace

PixioPipeline::PixioPipeline(std::unique_ptr<ITrtModule> engine, PixioRuntimeConfig config,
                             std::string primary_task)
    : engine_(std::move(engine)), config_(std::move(config)),
      primary_task_(std::move(primary_task)) {
    if (!engine_ || !engine_->ok())
        throw std::runtime_error("PixioPipeline: invalid model");
    if (config_.patch_size <= 0 || config_.grid <= 0 || config_.hidden_size <= 0 ||
        config_.class_tokens <= 0)
        throw std::runtime_error("pixio runtime config has invalid dimensions");
    if (config_.grid * config_.patch_size != config_.preprocess.input_image_h) {
        throw std::runtime_error("pixio grid and patch size do not cover the input image");
    }
    if (config_.resample != 3)
        throw std::runtime_error("pixio is qualified for bicubic resize only");
}

std::vector<internal::TaskInstance> PixioPipeline::task_bindings() {
    return {internal::bind<internal::IImageToTokenAndPooledFeatures>(*this)};
}

internal::ImageTokenAndPooledFeaturesResult
PixioPipeline::run(const internal::ImageToTokenAndPooledFeaturesRequest& request,
                   internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("pixio has no runtime configuration");
    const auto& image = request.image;
    if (image.format != internal::ImageFormat::Float32 || image.channels != 3 ||
        image.data == nullptr || image.height == 0 || image.width == 0 ||
        image.height > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        image.width > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        static_cast<std::uint64_t>(image.height) >
            std::numeric_limits<std::size_t>::max() / image.width / 3 / sizeof(float) ||
        image.byte_size !=
            static_cast<std::size_t>(image.height) * image.width * 3 * sizeof(float)) {
        throw std::invalid_argument("pixio requires contiguous float32 RGB input");
    }

    const auto source_h = static_cast<std::int32_t>(image.height);
    const auto source_w = static_cast<std::int32_t>(image.width);
    auto pixel_values = preprocess_pixio_image(static_cast<const float*>(image.data), source_h,
                                               source_w, config_.preprocess);
    Tensor pixels;
    pixels.data = pixel_values.data();
    pixels.shape = {1, 3, config_.preprocess.input_image_h, config_.preprocess.input_image_w};
    pixels.dtype = DType::kFloat32;

    const auto grid = static_cast<std::uint64_t>(config_.grid);
    const auto width = static_cast<std::uint64_t>(config_.hidden_size);
    const auto classes = static_cast<std::uint64_t>(config_.class_tokens);
    const auto rows = grid * grid + classes;
    auto outputs = engine_->forward({{"pixel_values", pixels}});
    const auto& hidden =
        require_output(outputs, "last_hidden_state", static_cast<std::size_t>(rows * width));
    const auto* values = static_cast<const float*>(hidden.data);

    internal::ImageTokenAndPooledFeaturesResult result;
    result.tokens.features.values.assign(values, values + rows * width);
    result.tokens.features.rows = rows;
    result.tokens.features.columns = width;
    result.tokens.grid_rows = grid;
    result.tokens.grid_columns = grid;

    // Every class row precedes the row-major patch grid.
    result.tokens.tokens.reserve(static_cast<std::size_t>(rows));
    internal::ImageFeatureToken class_token;
    class_token.role = internal::ImageFeatureTokenRole::Class;
    for (std::uint64_t index = 0; index < classes; ++index)
        result.tokens.tokens.push_back(class_token);

    // The complete source image is resized to the square without cropping.
    // Normalized original-image patch coordinates therefore match grid fractions.
    for (std::uint64_t row = 0; row < grid; ++row) {
        for (std::uint64_t column = 0; column < grid; ++column) {
            internal::ImageFeatureToken token;
            token.role = internal::ImageFeatureTokenRole::Patch;
            token.grid_row = row;
            token.grid_column = column;
            token.x_min = static_cast<float>(column) / static_cast<float>(grid);
            token.x_max = static_cast<float>(column + 1) / static_cast<float>(grid);
            token.y_min = static_cast<float>(row) / static_cast<float>(grid);
            token.y_max = static_cast<float>(row + 1) / static_cast<float>(grid);
            result.tokens.tokens.push_back(token);
        }
    }

    result.pooled.values.assign(static_cast<std::size_t>(width), 0.0F);
    for (std::uint64_t index = 0; index < classes; ++index)
        for (std::uint64_t channel = 0; channel < width; ++channel)
            result.pooled.values[channel] += values[index * width + channel];
    for (auto& value : result.pooled.values)
        value /= static_cast<float>(classes);
    result.pooled.pooling = "mean_class_tokens";
    result.pooled.normalization = "none";
    return result;
}

} // namespace trtmc
