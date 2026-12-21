/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/focalnet/runtime/pipeline.h"

#include "families/focalnet/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace trtmc::focalnet {

namespace {

const Tensor& require_logits(const TensorMap& outputs, std::int32_t expected) {
    const auto found = outputs.find("logits");
    if (found == outputs.end())
        throw std::runtime_error("focalnet engine did not return logits");
    if (outputs.size() != 1)
        throw std::runtime_error("focalnet engine returned unexpected outputs");
    const auto& tensor = found->second;
    if (tensor.data == nullptr || tensor.dtype != DType::kFloat32 ||
        tensor.shape != std::vector<std::int64_t>{1, expected}) {
        throw std::runtime_error("focalnet engine returned unusable logits");
    }
    return tensor;
}

void require_rgb_float(const internal::ImageView& image) {
    if (image.format != internal::ImageFormat::Float32 || image.channels != 3 ||
        image.data == nullptr ||
        reinterpret_cast<std::uintptr_t>(image.data) % alignof(float) != 0 || image.height == 0 ||
        image.width == 0 ||
        image.height > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        image.width > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        static_cast<std::uint64_t>(image.height) >
            std::numeric_limits<std::size_t>::max() / image.width / 3 / sizeof(float) ||
        image.byte_size !=
            static_cast<std::size_t>(image.height) * image.width * 3 * sizeof(float)) {
        throw std::invalid_argument("focalnet requires contiguous float32 RGB input");
    }
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> engine, RuntimeConfig config,
                   std::string primary_task)
    : engine_(std::move(engine)), config_(std::move(config)),
      primary_task_(std::move(primary_task)) {
    if (!engine_ || !engine_->ok())
        throw std::runtime_error("focalnet pipeline: invalid model");
    const auto inputs = engine_->input_info();
    const auto outputs = engine_->output_info();
    if (inputs.size() != 1 || inputs.front().name != "pixel_values" ||
        inputs.front().dtype != DType::kFloat32 ||
        inputs.front().shape != std::vector<std::int64_t>{1, 3, kImageSize, kImageSize} ||
        outputs.size() != 1 || outputs.front().name != "logits" ||
        outputs.front().dtype != DType::kFloat32 ||
        outputs.front().shape != std::vector<std::int64_t>{1, config_.num_classes})
        throw std::runtime_error("focalnet engine I/O does not match its runtime contract");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImageToClassScores>(*this)};
}

internal::LabelScoresResult Pipeline::run(const internal::ImageToClassScoresRequest& request,
                                          internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("focalnet has no runtime configuration");
    const auto& image = request.image;
    require_rgb_float(image);

    auto pixel_values = preprocess_image(static_cast<const float*>(image.data),
                                         static_cast<std::int32_t>(image.height),
                                         static_cast<std::int32_t>(image.width));
    Tensor pixels;
    pixels.data = pixel_values.data();
    pixels.shape = {1, 3, kImageSize, kImageSize};
    pixels.dtype = DType::kFloat32;

    auto outputs = engine_->forward({{"pixel_values", pixels}});
    const auto& logits = require_logits(outputs, config_.num_classes);

    internal::LabelScoresResult result;
    result.scores.resize(static_cast<std::size_t>(config_.num_classes));
    std::memcpy(result.scores.data(), logits.data,
                static_cast<std::size_t>(config_.num_classes) * sizeof(float));
    if (!std::all_of(result.scores.begin(), result.scores.end(),
                     [](float score) { return std::isfinite(score); }))
        throw std::runtime_error("focalnet engine returned nonfinite logits");
    // The head emits logits and nothing here softmaxes them.
    result.kind = internal::ScoreKind::Logit;
    result.labels = config_.labels;
    result.vocabulary_id = config_.vocabulary_id;
    return result;
}

} // namespace trtmc::focalnet
