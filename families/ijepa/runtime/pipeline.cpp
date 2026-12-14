/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ijepa/runtime/pipeline.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace trtmc::ijepa {

namespace {

constexpr std::int32_t kBilinearResample = 2;

bool is_supported_task(const std::string& task) {
    return task == internal::IImageToTokenAndPooledFeatures::kTask ||
           task == internal::IImageToTokenFeatures::kTask ||
           task == internal::IImageToPooledFeatures::kTask;
}

const Tensor& require_output(const TensorMap& outputs, const char* name, std::int64_t expected_rows,
                             std::int64_t expected_cols) {
    const auto found = outputs.find(name);
    if (found == outputs.end())
        throw std::runtime_error(std::string("ijepa engine did not return ") + name);
    const auto& tensor = found->second;
    const auto expected_numel =
        static_cast<std::size_t>(expected_rows) * static_cast<std::size_t>(expected_cols);
    if (tensor.data == nullptr || tensor.dtype != DType::kFloat32 || tensor.shape.size() != 2 ||
        tensor.shape[0] != expected_rows || tensor.shape[1] != expected_cols ||
        tensor.numel() != expected_numel) {
        throw std::runtime_error(std::string("ijepa engine returned an unusable ") + name);
    }
    return tensor;
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> engine, RuntimeConfig config,
                   std::string primary_task)
    : engine_(std::move(engine)), config_(std::move(config)),
      primary_task_(std::move(primary_task)) {
    if (!engine_ || !engine_->ok())
        throw std::runtime_error("ijepa Pipeline: invalid model");
    if (!is_supported_task(primary_task_))
        throw std::runtime_error("ijepa Pipeline: unsupported primary task: " + primary_task_);
    if (config_.patch_h <= 0 || config_.patch_w <= 0 || config_.grid_rows <= 0 ||
        config_.grid_cols <= 0 || config_.hidden_size <= 0) {
        throw std::runtime_error("ijepa runtime config has invalid dimensions");
    }
    if (static_cast<std::int64_t>(config_.grid_rows) * config_.patch_h !=
            config_.preprocess.input_image_h ||
        static_cast<std::int64_t>(config_.grid_cols) * config_.patch_w !=
            config_.preprocess.input_image_w) {
        throw std::runtime_error("ijepa grid and patch sizes do not cover the input image");
    }
    if (config_.resample != kBilinearResample)
        throw std::runtime_error("ijepa is qualified for bilinear resize only");

    const std::vector<std::int64_t> expected_input_shape{1, 3, config_.preprocess.input_image_h,
                                                         config_.preprocess.input_image_w};
    const auto expected_rows = static_cast<std::int64_t>(config_.grid_rows) * config_.grid_cols;
    const std::vector<std::int64_t> expected_output_shape{expected_rows, config_.hidden_size};
    if (engine_->input_info().size() != 1 || !engine_->has_input("pixel_values") ||
        engine_->tensor_dtype("pixel_values") != DType::kFloat32 ||
        engine_->tensor_shape("pixel_values") != expected_input_shape) {
        throw std::runtime_error("ijepa engine input contract disagrees with runtime.json");
    }
    if (engine_->output_info().size() != 1 || !engine_->has_output("last_hidden_state") ||
        engine_->tensor_dtype("last_hidden_state") != DType::kFloat32 ||
        engine_->tensor_shape("last_hidden_state") != expected_output_shape) {
        throw std::runtime_error("ijepa engine output contract disagrees with runtime.json");
    }
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {
        internal::bind<internal::IImageToTokenAndPooledFeatures>(*this),
        internal::bind<internal::IImageToTokenFeatures>(*this),
        internal::bind<internal::IImageToPooledFeatures>(*this),
    };
}

internal::ImageTokenAndPooledFeaturesResult Pipeline::extract(const internal::ImageView& image,
                                                              internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("ijepa has no runtime configuration");
    if (image.format != internal::ImageFormat::Float32 || image.channels != 3 ||
        image.data == nullptr || image.height == 0 || image.width == 0 ||
        image.height > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        image.width > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        static_cast<std::uint64_t>(image.height) >
            std::numeric_limits<std::size_t>::max() / image.width / 3 / sizeof(float) ||
        image.byte_size !=
            static_cast<std::size_t>(image.height) * image.width * 3 * sizeof(float)) {
        throw std::invalid_argument("ijepa requires contiguous float32 RGB input");
    }

    const auto source_h = static_cast<std::int32_t>(image.height);
    const auto source_w = static_cast<std::int32_t>(image.width);
    auto pixel_values = preprocess_image(static_cast<const float*>(image.data), source_h, source_w,
                                         config_.preprocess);

    Tensor pixels;
    pixels.data = pixel_values.data();
    pixels.shape = {1, 3, config_.preprocess.input_image_h, config_.preprocess.input_image_w};
    pixels.dtype = DType::kFloat32;

    const auto grid_rows = static_cast<std::uint64_t>(config_.grid_rows);
    const auto grid_cols = static_cast<std::uint64_t>(config_.grid_cols);
    const auto rows = grid_rows * grid_cols;
    const auto width = static_cast<std::uint64_t>(config_.hidden_size);
    if (rows == 0 || rows > std::numeric_limits<std::size_t>::max() / width)
        throw std::runtime_error("ijepa output dimensions overflow");

    auto outputs = engine_->forward({{"pixel_values", pixels}});
    const auto& hidden =
        require_output(outputs, "last_hidden_state", static_cast<std::int64_t>(rows),
                       static_cast<std::int64_t>(width));
    const auto* values = static_cast<const float*>(hidden.data);
    const auto total_elements = static_cast<std::size_t>(rows * width);

    internal::ImageTokenAndPooledFeaturesResult result;
    result.pooled.values = detail::mean_pool_rows(values, static_cast<std::size_t>(rows),
                                                  static_cast<std::size_t>(width));
    result.pooled.pooling = "mean";
    result.pooled.normalization = "none";

    result.tokens.features.values.assign(values, values + total_elements);
    result.tokens.features.rows = rows;
    result.tokens.features.columns = width;
    result.tokens.grid_rows = grid_rows;
    result.tokens.grid_columns = grid_cols;
    result.tokens.tokens.reserve(static_cast<std::size_t>(rows));

    // Direct resize maps [0, 1] x [0, 1] of the source image uniformly onto the
    // patch grid without cropping.
    for (std::uint64_t row = 0; row < grid_rows; ++row) {
        const float y_min = static_cast<float>(static_cast<double>(row) / grid_rows);
        const float y_max = static_cast<float>(static_cast<double>(row + 1U) / grid_rows);
        for (std::uint64_t col = 0; col < grid_cols; ++col) {
            internal::ImageFeatureToken token;
            token.role = internal::ImageFeatureTokenRole::Patch;
            token.grid_row = row;
            token.grid_column = col;
            token.x_min = static_cast<float>(static_cast<double>(col) / grid_cols);
            token.x_max = static_cast<float>(static_cast<double>(col + 1U) / grid_cols);
            token.y_min = y_min;
            token.y_max = y_max;
            result.tokens.tokens.push_back(token);
        }
    }

    return result;
}

internal::ImageTokenAndPooledFeaturesResult
Pipeline::run(const internal::ImageToTokenAndPooledFeaturesRequest& request,
              internal::ConfigView config) {
    return extract(request.image, config);
}

internal::ImageTokenFeaturesResult
Pipeline::run(const internal::ImageToTokenFeaturesRequest& request, internal::ConfigView config) {
    return extract(request.image, config).tokens;
}

internal::PooledFeaturesResult Pipeline::run(const internal::ImageToPooledFeaturesRequest& request,
                                             internal::ConfigView config) {
    return extract(request.image, config).pooled;
}

} // namespace trtmc::ijepa
