/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/dinov3/runtime/pipeline.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trtmc {
namespace {

std::size_t validated_numel(const Tensor& tensor, const char* name) {
    if (tensor.data == nullptr)
        throw std::runtime_error(std::string("DINOv3 output '") + name + "' has no data");
    if (tensor.shape.empty())
        throw std::runtime_error(std::string("DINOv3 output '") + name + "' has no shape");
    std::size_t count = 1;
    for (int64_t dim : tensor.shape) {
        if (dim <= 0 ||
            static_cast<uint64_t>(dim) > std::numeric_limits<std::size_t>::max() / count) {
            throw std::runtime_error(std::string("DINOv3 output '") + name +
                                     "' has an invalid shape");
        }
        count *= static_cast<std::size_t>(dim);
    }
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(float))
        throw std::runtime_error(std::string("DINOv3 output '") + name + "' is too large");
    return count;
}

std::vector<float> tensor_to_floats(const Tensor& tensor, const char* name) {
    const auto count = validated_numel(tensor, name);
    if (tensor.dtype != DType::kFloat32 ||
        reinterpret_cast<std::uintptr_t>(tensor.data) % alignof(float) != 0)
        throw std::runtime_error(std::string("DINOv3 output '") + name +
                                 "' must be aligned float32");

    std::vector<float> result(count);
    std::copy_n(static_cast<const float*>(tensor.data), count, result.data());
    return result;
}

std::vector<float> copy_device_tensor_to_floats(const void* data, std::size_t count,
                                                cudaStream_t stream, const char* name) {
    std::vector<float> result(count);
    const auto status =
        cudaMemcpyAsync(result.data(), data, count * sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("DINOv3 output '") + name +
                                 "' D2H copy failed: " + cudaGetErrorString(status));
    }
    return result;
}

bool supports_direct_output(const ITrtModule& model) {
    return model.has_input("pixel_values") && !model.input_is_dynamic("pixel_values") &&
           model.has_output("last_hidden_state") && model.has_output("pooler_output");
}

bool has_float32_outputs(const ITrtModule& model) {
    return model.tensor_dtype("last_hidden_state") == DType::kFloat32 &&
           model.tensor_dtype("pooler_output") == DType::kFloat32;
}

bool has_supported_shapes(const std::vector<int64_t>& hidden, const std::vector<int64_t>& pooler) {
    return hidden.size() == 3 && pooler.size() == 2 && hidden[0] == 1 && pooler[0] == 1 &&
           hidden[2] == pooler[1];
}

const Tensor& require_output(const TensorMap& outputs, const char* name) {
    const auto output = outputs.find(name);
    if (output == outputs.end())
        throw std::runtime_error(std::string("DINOv3 engine did not return required output '") +
                                 name + "'");
    return output->second;
}

} // namespace

Dinov3ImageFeaturePipeline::Dinov3ImageFeaturePipeline(std::unique_ptr<ITrtModule> model,
                                                       Dinov3PreprocessConfig preprocess_config,
                                                       std::string model_id,
                                                       std::optional<Dinov3FeatureLayout> layout)
    : model_(std::move(model)), preprocess_config_(std::move(preprocess_config)),
      model_id_(std::move(model_id)), layout_(layout) {
    if (!model_ || !model_->ok())
        throw std::runtime_error("Dinov3ImageFeaturePipeline: invalid model");

    if (layout_ &&
        (preprocess_config_.input_image_h <= 0 || preprocess_config_.input_image_w <= 0 ||
         !layout_->grid_rows || !layout_->grid_columns ||
         layout_->grid_rows > static_cast<std::uint32_t>(preprocess_config_.input_image_h) ||
         layout_->grid_columns > static_cast<std::uint32_t>(preprocess_config_.input_image_w) ||
         (layout_->global_role != internal::ImageFeatureTokenRole::Class &&
          (layout_->global_role != internal::ImageFeatureTokenRole::GlobalPooled ||
           layout_->register_count))))
        throw std::invalid_argument(
            "DINOv3 feature-token layout does not match the input geometry");
    if (layout_ && model_->has_input("pixel_values") && !model_->input_is_dynamic("pixel_values")) {
        const std::vector<int64_t> expected{1, 3, preprocess_config_.input_image_h,
                                            preprocess_config_.input_image_w};
        if (model_->tensor_shape("pixel_values") != expected ||
            model_->tensor_dtype("pixel_values") != DType::kFloat32)
            throw std::invalid_argument(
                "DINOv3 preprocessing dimensions or type disagree with the engine");
    }

    if (!supports_direct_output(*model_))
        return;

    auto hidden_shape = model_->tensor_shape("last_hidden_state");
    auto pooler_shape = model_->tensor_shape("pooler_output");
    const auto hidden = model_->device_ptr("last_hidden_state");
    const auto pooler = model_->device_ptr("pooler_output");
    if (hidden == nullptr || pooler == nullptr)
        return;
    if (!has_float32_outputs(*model_) || !has_supported_shapes(hidden_shape, pooler_shape))
        return;

    validate_feature_shapes(hidden_shape, pooler_shape);
    const auto hidden_count =
        validated_numel({hidden, hidden_shape, DType::kFloat32}, "last_hidden_state");
    const auto pooler_count =
        validated_numel({pooler, pooler_shape, DType::kFloat32}, "pooler_output");
    if (pooler_count > hidden_count)
        return;
    hidden_count_ = hidden_count;
    pooler_count_ = pooler_count;
    hidden_shape_ = std::move(hidden_shape);
    pooler_shape_ = std::move(pooler_shape);
}

ImageFeaturesResult Dinov3ImageFeaturePipeline::extract_image_features(const float* pixels,
                                                                       int32_t height,
                                                                       int32_t width) {
    return extract(preprocess_dinov3_image(pixels, height, width, preprocess_config_));
}

void Dinov3ImageFeaturePipeline::validate_feature_shapes(const std::vector<int64_t>& hidden,
                                                         const std::vector<int64_t>& pooled) const {
    if (!layout_)
        return;
    const auto rows =
        std::uint64_t{layout_->grid_rows} * layout_->grid_columns + 1 + layout_->register_count;
    if (!has_supported_shapes(hidden, pooled) || hidden[1] < 1 || hidden[2] < 1 ||
        static_cast<std::uint64_t>(hidden[1]) != rows)
        throw std::runtime_error("DINOv3 output shape disagrees with its feature grid");
}

ImageFeaturesResult Dinov3ImageFeaturePipeline::extract(std::vector<float> pixel_values) {
    const std::vector<int64_t> input_shape{1, 3, preprocess_config_.input_image_h,
                                           preprocess_config_.input_image_w};
    Tensor input{pixel_values.data(), input_shape, DType::kFloat32};
    if (hidden_count_ != 0) {
        model_->forward_async({{"pixel_values", input}});
        ImageFeaturesResult result;
        try {
            result.last_hidden_state =
                copy_device_tensor_to_floats(model_->device_ptr("last_hidden_state"), hidden_count_,
                                             model_->stream(), "last_hidden_state");
        } catch (...) {
            model_->sync();
            throw;
        }
        model_->sync();
        result.last_hidden_state_shape = hidden_shape_;
        result.pooler_output.assign(result.last_hidden_state.begin(),
                                    result.last_hidden_state.begin() + pooler_count_);
        result.pooler_output_shape = pooler_shape_;
        return result;
    }

    const auto outputs = model_->forward({{"pixel_values", input}});

    const auto& hidden = require_output(outputs, "last_hidden_state");
    const auto& pooled = require_output(outputs, "pooler_output");
    validate_feature_shapes(hidden.shape, pooled.shape);
    ImageFeaturesResult result;
    result.last_hidden_state = tensor_to_floats(hidden, "last_hidden_state");
    result.last_hidden_state_shape = hidden.shape;
    result.pooler_output = tensor_to_floats(pooled, "pooler_output");
    result.pooler_output_shape = pooled.shape;
    return result;
}

std::vector<internal::TaskInstance> Dinov3ImageFeaturePipeline::task_bindings() {
    if (!layout_)
        return {};
    return {internal::bind<internal::IImageToTokenAndPooledFeatures>(*this)};
}

internal::ImageTokenAndPooledFeaturesResult
Dinov3ImageFeaturePipeline::run(const internal::ImageToTokenAndPooledFeaturesRequest& request,
                                internal::ConfigView options) {
    internal::validate_config({}, options);
    if (!layout_)
        throw std::runtime_error("rebuild DINOv3 bundle to get the feature grid and token roles");
    const auto& image = request.image;
    if (!image.data || image.channels != 3 || !image.height || !image.width ||
        image.height > INT32_MAX || image.width > INT32_MAX ||
        image.height > std::numeric_limits<std::size_t>::max() / image.width / 3 / sizeof(float))
        throw std::invalid_argument("DINOv3 requires packed RGB image data");
    const auto count = static_cast<std::size_t>(image.height) * image.width * 3;
    const auto h = static_cast<int32_t>(image.height), w = static_cast<int32_t>(image.width);
    ImageFeaturesResult native;
    if (image.format == internal::ImageFormat::UInt8 && image.byte_size == count) {
        native = extract(preprocess_dinov3_rgb8(static_cast<const std::uint8_t*>(image.data), h, w,
                                                preprocess_config_));
    } else if (image.format == internal::ImageFormat::Float32 &&
               image.byte_size == count * sizeof(float) &&
               reinterpret_cast<std::uintptr_t>(image.data) % alignof(float) == 0) {
        const auto* data = static_cast<const float*>(image.data);
        if (!std::all_of(data, data + count, [](float x) { return x >= 0 && x <= 1; }))
            throw std::invalid_argument("DINOv3 float32 image channels must be finite in [0,1]");
        native = extract_image_features(data, h, w);
    } else
        throw std::invalid_argument("DINOv3 image format or byte count is invalid");
    const auto& l = *layout_;
    const auto& dims = native.last_hidden_state_shape;
    const auto rows = static_cast<std::uint64_t>(dims[1]);
    internal::ImageTokenAndPooledFeaturesResult result;
    auto& tokens = result.tokens;
    tokens.features = {std::move(native.last_hidden_state), rows,
                       static_cast<std::uint64_t>(dims[2])};
    tokens.grid_rows = l.grid_rows;
    tokens.grid_columns = l.grid_columns;
    tokens.tokens.reserve(rows);
    tokens.tokens.push_back({l.global_role});
    for (std::uint32_t i = 0; i < l.register_count; ++i)
        tokens.tokens.push_back({internal::ImageFeatureTokenRole::Register});
    for (std::uint32_t y = 0; y < l.grid_rows; ++y) {
        for (std::uint32_t x = 0; x < l.grid_columns; ++x)
            tokens.tokens.push_back({internal::ImageFeatureTokenRole::Patch, y, x,
                                     static_cast<float>(x) / l.grid_columns,
                                     static_cast<float>(y) / l.grid_rows,
                                     static_cast<float>(x + 1) / l.grid_columns,
                                     static_cast<float>(y + 1) / l.grid_rows});
    }
    result.pooled.values = std::move(native.pooler_output);
    result.pooled.pooling =
        l.global_role == internal::ImageFeatureTokenRole::Class ? "class_token" : "global_average";
    result.pooled.normalization = "none";
    return result;
}

} // namespace trtmc
