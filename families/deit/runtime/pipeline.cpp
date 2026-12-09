/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deit/runtime/pipeline.h"

#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace trtmc {

namespace {

void require_binding(const std::vector<TensorInfo>& bindings, std::string_view name,
                     std::initializer_list<std::int64_t> shape) {
    if (bindings.size() != 1 || bindings.front().name != name ||
        bindings.front().dtype != DType::kFloat32 ||
        bindings.front().shape != std::vector<std::int64_t>(shape)) {
        throw std::runtime_error("deit engine binding disagrees with runtime.json: " +
                                 std::string(name));
    }
}

const Tensor& require_logits(const TensorMap& outputs, std::int32_t expected) {
    const auto found = outputs.find("logits");
    if (found == outputs.end())
        throw std::runtime_error("deit engine did not return logits");
    const auto& tensor = found->second;
    if (tensor.data == nullptr || tensor.dtype != DType::kFloat32 ||
        tensor.shape != std::vector<std::int64_t>{1, expected}) {
        throw std::runtime_error("deit engine returned unusable logits");
    }
    return tensor;
}

} // namespace

DeitPipeline::DeitPipeline(std::unique_ptr<ITrtModule> engine, DeitRuntimeConfig config,
                           std::string primary_task)
    : engine_(std::move(engine)), config_(std::move(config)),
      primary_task_(std::move(primary_task)) {
    if (!engine_ || !engine_->ok())
        throw std::runtime_error("DeitPipeline: invalid model");
    if (config_.num_classes <= 0)
        throw std::runtime_error("deit runtime config has no classes");
    if (config_.labels.size() != static_cast<std::size_t>(config_.num_classes)) {
        throw std::runtime_error("deit class metadata does not match its output size");
    }
    const auto image_size = config_.preprocess.image_size;
    require_binding(engine_->input_info(), "pixel_values", {1, 3, image_size, image_size});
    require_binding(engine_->output_info(), "logits", {1, config_.num_classes});
}

std::vector<internal::TaskInstance> DeitPipeline::task_bindings() {
    return {internal::bind<internal::IImageToClassScores>(*this)};
}

internal::LabelScoresResult DeitPipeline::run(const internal::ImageToClassScoresRequest& request,
                                              internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("deit has no runtime configuration");
    const auto& image = request.image;
    if (image.format != internal::ImageFormat::Float32 || image.channels != 3 ||
        image.data == nullptr || image.height == 0 || image.width == 0 ||
        image.height > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        image.width > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        static_cast<std::uint64_t>(image.height) >
            std::numeric_limits<std::size_t>::max() / image.width / 3 / sizeof(float) ||
        image.byte_size !=
            static_cast<std::size_t>(image.height) * image.width * 3 * sizeof(float)) {
        throw std::invalid_argument("deit requires contiguous float32 RGB input");
    }

    auto pixel_values = preprocess_deit_image(
        static_cast<const float*>(image.data), static_cast<std::int32_t>(image.height),
        static_cast<std::int32_t>(image.width), config_.preprocess);
    Tensor pixels;
    pixels.data = pixel_values.data();
    pixels.shape = {1, 3, config_.preprocess.image_size, config_.preprocess.image_size};
    pixels.dtype = DType::kFloat32;

    auto outputs = engine_->forward({{"pixel_values", pixels}});
    const auto& logits = require_logits(outputs, config_.num_classes);

    internal::LabelScoresResult result;
    result.scores.resize(static_cast<std::size_t>(config_.num_classes));
    std::memcpy(result.scores.data(), logits.data,
                static_cast<std::size_t>(config_.num_classes) * sizeof(float));
    result.kind = internal::ScoreKind::Logit;
    result.labels = config_.labels;
    result.vocabulary_id = config_.vocabulary_id;
    return result;
}

} // namespace trtmc
