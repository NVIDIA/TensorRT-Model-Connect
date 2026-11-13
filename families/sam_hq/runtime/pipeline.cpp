/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/sam_hq/runtime/pipeline.h"

#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

namespace trtmc::sam_hq {

Pipeline::Pipeline(std::unique_ptr<ITrtModule> engine, RuntimeConfig config)
    : engine_(std::move(engine)), config_(std::move(config)) {
    if (!engine_ || !engine_->ok() || config_.outputs.empty())
        throw std::invalid_argument("sam_hq requires a valid engine and output metadata");
    if (config_.preprocess.input_image_h <= 0 ||
        config_.preprocess.input_image_h != config_.preprocess.input_image_w)
        throw std::invalid_argument("sam_hq requires a square processor grid");
    std::set<std::string> names;
    for (const auto& output : config_.outputs) {
        if (output.name.empty() || !names.insert(output.name).second || output.channels <= 0 ||
            output.stride <= 0 || config_.preprocess.input_image_h % output.stride != 0)
            throw std::invalid_argument("sam_hq has invalid output map metadata");
    }
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImageToSpatialFeatures>(*this)};
}

internal::SpatialFeaturesResult
Pipeline::run(const internal::ImageToSpatialFeaturesRequest& request, internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("sam_hq has no runtime configuration");
    const auto& image = request.image;
    if (image.format != internal::ImageFormat::Float32 || image.channels != 3 ||
        image.data == nullptr || image.height == 0 || image.width == 0 ||
        image.height > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        image.width > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        static_cast<std::uint64_t>(image.height) >
            std::numeric_limits<std::size_t>::max() / image.width / 3 / sizeof(float) ||
        image.byte_size != static_cast<std::size_t>(image.height) * image.width * 3 * sizeof(float))
        throw std::invalid_argument("sam_hq requires contiguous float32 RGB input");
    const auto height = static_cast<std::int32_t>(image.height);
    const auto width = static_cast<std::int32_t>(image.width);
    auto pixels = preprocess_sam_hq_image(static_cast<const float*>(image.data), height, width,
                                          config_.preprocess);
    Tensor input{pixels.data(),
                 {1, 3, config_.preprocess.input_image_h, config_.preprocess.input_image_w},
                 DType::kFloat32};
    const auto outputs = engine_->forward({{"pixel_values", input}});
    internal::SpatialFeaturesResult result;
    result.processed_image_height = config_.preprocess.input_image_h;
    result.processed_image_width = config_.preprocess.input_image_w;
    result.source_to_processed.scale_y =
        static_cast<double>(config_.preprocess.input_image_h) / height;
    result.source_to_processed.scale_x =
        static_cast<double>(config_.preprocess.input_image_w) / width;
    for (const auto& metadata : config_.outputs) {
        const auto found = outputs.find(metadata.name);
        const std::vector<std::int64_t> expected{
            1, metadata.channels, config_.preprocess.input_image_h / metadata.stride,
            config_.preprocess.input_image_w / metadata.stride};
        if (found == outputs.end() || !found->second.data ||
            found->second.dtype != DType::kFloat32 || found->second.shape != expected)
            throw std::runtime_error("sam_hq engine returned unusable spatial features");
        internal::SpatialFeatureMap map;
        map.name = metadata.name;
        map.channels = metadata.channels;
        map.height = expected[2];
        map.width = expected[3];
        map.stride_y = metadata.stride;
        map.stride_x = metadata.stride;
        const auto* values = static_cast<const float*>(found->second.data);
        map.values.assign(values, values + found->second.numel());
        result.maps.push_back(std::move(map));
    }
    return result;
}

} // namespace trtmc::sam_hq
