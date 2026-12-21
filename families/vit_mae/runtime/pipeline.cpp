/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/vit_mae/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace trtmc::vit_mae {
namespace {
const internal::ConfigField kFields[] = {
    {"mask_seed", internal::ConfigKind::I64, internal::ConfigValue{std::int64_t{0}},
     "Unsigned 32-bit MT19937 seed controlling the visible patch subset and order."},
};
Span<const internal::ConfigField> fields() {
    return {kFields, 1};
}
} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> module, Config config)
    : module_(std::move(module)), config_(std::move(config)) {
    validate_vit_mae_preprocess(config_.preprocess);
    const auto size = config_.preprocess.input_image_h;
    if (!module_ || !module_->ok() || size <= 0 || config_.preprocess.input_image_w != size ||
        config_.patch_size <= 0 || size % config_.patch_size || config_.patches <= 0 ||
        static_cast<std::int64_t>(size / config_.patch_size) * (size / config_.patch_size) !=
            config_.patches ||
        config_.hidden_size <= 0 || config_.kept <= 0 || config_.kept > config_.patches)
        throw std::invalid_argument("vit_mae invalid masked encoder geometry");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImageToTokenFeatures>(*this, fields())};
}

internal::ImageTokenFeaturesResult
Pipeline::run(const internal::ImageToTokenFeaturesRequest& request, internal::ConfigView config) {
    internal::validate_config(fields(), config);
    const auto seed = internal::config_get<std::int64_t>(config, fields(), "mask_seed").value();
    if (seed < 0 || seed > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("vit_mae mask_seed must be an unsigned 32-bit integer");
    const auto& image = request.image;
    if (image.format != internal::ImageFormat::Float32 || !image.data || image.channels != 3 ||
        image.height == 0 || image.width == 0 ||
        image.height > std::numeric_limits<std::int32_t>::max() ||
        image.width > std::numeric_limits<std::int32_t>::max() ||
        static_cast<std::uint64_t>(image.height) >
            std::numeric_limits<std::size_t>::max() / image.width / 3 / sizeof(float) ||
        image.byte_size != static_cast<std::size_t>(image.height) * image.width * 3 * sizeof(float))
        throw std::invalid_argument("vit_mae requires contiguous float32 RGB input");
    validate_vit_mae_image_size(image.height, image.width, config_.preprocess);
    const auto* source = static_cast<const float*>(image.data);
    if (!std::all_of(source, source + image.byte_size / sizeof(float), [](float value) {
            return std::isfinite(value) && value >= 0.0F && value <= 1.0F;
        }))
        throw std::invalid_argument("vit_mae requires finite RGB pixels in [0,1]");
    auto pixels = preprocess_vit_mae_image(source, image.height, image.width, config_.preprocess);
    std::mt19937 generator(static_cast<std::uint32_t>(seed));
    std::vector<std::uint32_t> scores(config_.patches);
    for (auto& score : scores)
        score = generator();
    std::vector<std::int32_t> visible(config_.patches);
    std::iota(visible.begin(), visible.end(), 0);
    std::stable_sort(visible.begin(), visible.end(),
                     [&](auto left, auto right) { return scores[left] < scores[right]; });
    visible.resize(config_.kept);
    Tensor pixel_tensor;
    pixel_tensor.data = pixels.data();
    pixel_tensor.dtype = DType::kFloat32;
    pixel_tensor.shape = {1, 3, config_.preprocess.input_image_h, config_.preprocess.input_image_w};
    Tensor index_tensor;
    index_tensor.data = visible.data();
    index_tensor.dtype = DType::kInt32;
    index_tensor.shape = {config_.kept};
    const auto outputs =
        module_->forward({{"pixel_values", pixel_tensor}, {"visible_indices", index_tensor}});
    const auto found = outputs.find("last_hidden_state");
    if (found == outputs.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != std::vector<std::int64_t>{config_.kept + 1, config_.hidden_size})
        throw std::runtime_error("vit_mae invalid masked encoder output");
    const auto* values = static_cast<const float*>(found->second.data);
    internal::ImageTokenFeaturesResult result;
    result.features.rows = config_.kept + 1;
    result.features.columns = config_.hidden_size;
    result.features.values.assign(values, values + found->second.numel());
    if (!std::all_of(result.features.values.begin(), result.features.values.end(),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("vit_mae nonfinite encoder output");
    const auto grid = config_.preprocess.input_image_h / config_.patch_size;
    result.grid_rows = result.grid_columns = grid;
    internal::ImageFeatureToken cls;
    cls.role = internal::ImageFeatureTokenRole::Class;
    result.tokens.push_back(cls);
    for (const auto index : visible) {
        internal::ImageFeatureToken token;
        token.role = internal::ImageFeatureTokenRole::Patch;
        token.grid_row = index / grid;
        token.grid_column = index % grid;
        // The processor resizes the full source independently in each axis.
        token.x_min = static_cast<float>(token.grid_column) / grid;
        token.x_max = static_cast<float>(token.grid_column + 1) / grid;
        token.y_min = static_cast<float>(token.grid_row) / grid;
        token.y_max = static_cast<float>(token.grid_row + 1) / grid;
        result.tokens.push_back(token);
    }
    return result;
}

} // namespace trtmc::vit_mae
