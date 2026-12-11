/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/radio/runtime/pipeline.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace trtmc::radio {
namespace {

constexpr std::size_t kImageSize = 432;
constexpr std::size_t kGrid = kImageSize / 16;
constexpr std::size_t kTokens = kGrid * kGrid;
constexpr std::size_t kWidth = 1280;
constexpr std::size_t kSummaries = 3;
constexpr std::size_t kPixels = kImageSize * kImageSize;
constexpr std::array<std::int64_t, 4> kPixelShape{1, 3, kImageSize, kImageSize};

const float* require_features(const TensorMap& outputs, const char* name, std::size_t rows) {
    const auto found = outputs.find(name);
    const std::vector<std::int64_t> shape{static_cast<std::int64_t>(rows), kWidth};
    if (found == outputs.end() || found->second.data == nullptr ||
        found->second.dtype != DType::kFloat32 || found->second.shape != shape) {
        throw std::runtime_error(std::string("C-RADIO engine returned invalid ") + name);
    }
    return static_cast<const float*>(found->second.data);
}

std::vector<float> to_planar_rgb(const internal::ImageView& image) {
    if (image.format != internal::ImageFormat::Float32 || image.channels != 3 ||
        image.data == nullptr || image.width != kImageSize || image.height != kImageSize ||
        image.byte_size != 3 * kPixels * sizeof(float)) {
        throw std::invalid_argument("C-RADIO requires a 432x432 contiguous float32 RGB image");
    }
    std::vector<float> planar(3 * kPixels);
    const auto* bytes = static_cast<const char*>(image.data);
    for (std::size_t pixel = 0; pixel < kPixels; ++pixel) {
        for (std::size_t channel = 0; channel < 3; ++channel) {
            float value;
            std::memcpy(&value, bytes + (3 * pixel + channel) * sizeof(value), sizeof(value));
            if (!std::isfinite(value) || value < 0.0F || value > 1.0F)
                throw std::invalid_argument("C-RADIO requires finite RGB values in [0, 1]");
            planar[channel * kPixels + pixel] = value;
        }
    }
    return planar;
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> engine, std::string primary_task)
    : engine_(std::move(engine)), primary_task_(std::move(primary_task)) {
    if (!engine_ || !engine_->ok())
        throw std::runtime_error("C-RADIO engine failed to load");
    if (primary_task_ != internal::IImageToTokenAndPooledFeatures::kTask &&
        primary_task_ != internal::IImageToTokenFeatures::kTask &&
        primary_task_ != internal::IImageToPooledFeatures::kTask) {
        throw std::runtime_error("C-RADIO bundle declares an unsupported task");
    }
    if (engine_->input_info().size() != 1 || !engine_->has_input("pixel_values") ||
        engine_->tensor_dtype("pixel_values") != DType::kFloat32 ||
        engine_->tensor_shape("pixel_values") !=
            std::vector<std::int64_t>(kPixelShape.begin(), kPixelShape.end()) ||
        engine_->output_info().size() != 2 || !engine_->has_output("patch_features") ||
        engine_->tensor_dtype("patch_features") != DType::kFloat32 ||
        engine_->tensor_shape("patch_features") != std::vector<std::int64_t>{kTokens, kWidth} ||
        !engine_->has_output("summary_features") ||
        engine_->tensor_dtype("summary_features") != DType::kFloat32 ||
        engine_->tensor_shape("summary_features") !=
            std::vector<std::int64_t>{kSummaries, kWidth}) {
        throw std::runtime_error("C-RADIO engine tensor contract disagrees with the family");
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
        throw internal::ConfigError("C-RADIO has no runtime configuration");

    auto planar = to_planar_rgb(image);
    Tensor input;
    input.data = planar.data();
    input.shape.assign(kPixelShape.begin(), kPixelShape.end());
    input.dtype = DType::kFloat32;

    const auto outputs = engine_->forward({{"pixel_values", input}});
    const auto* patches = require_features(outputs, "patch_features", kTokens);
    const auto* summary = require_features(outputs, "summary_features", kSummaries);

    internal::ImageTokenAndPooledFeaturesResult result;
    result.pooled.values.assign(summary, summary + kSummaries * kWidth);
    result.pooled.pooling = "cls";
    result.pooled.normalization = "none";
    result.tokens.features.values.assign(patches, patches + kTokens * kWidth);
    result.tokens.features.rows = kTokens;
    result.tokens.features.columns = kWidth;
    result.tokens.grid_rows = kGrid;
    result.tokens.grid_columns = kGrid;
    result.tokens.tokens.reserve(kTokens);
    for (std::size_t row = 0; row < kGrid; ++row) {
        for (std::size_t col = 0; col < kGrid; ++col) {
            internal::ImageFeatureToken token;
            token.role = internal::ImageFeatureTokenRole::Patch;
            token.grid_row = row;
            token.grid_column = col;
            token.x_min = static_cast<float>(col) / kGrid;
            token.x_max = static_cast<float>(col + 1) / kGrid;
            token.y_min = static_cast<float>(row) / kGrid;
            token.y_max = static_cast<float>(row + 1) / kGrid;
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

} // namespace trtmc::radio
