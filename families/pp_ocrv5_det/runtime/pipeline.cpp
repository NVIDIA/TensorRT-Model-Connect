/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pp_ocrv5_det/runtime/pipeline.h"

#include "families/pp_ocrv5_det/runtime/preprocess.h"

#include <array>
#include <stdexcept>
namespace trtmc::pp_ocrv5_det {
namespace {
const std::array<internal::ConfigField, 1> fields{
    {{"mask_threshold", internal::ConfigKind::F64, 0.3, "Text probability threshold"}}};
}
Pipeline::Pipeline(std::unique_ptr<ITrtModule> engine) : engine_(std::move(engine)) {
    if (!engine_ || !engine_->ok() || !engine_->has_input("pixel_values") ||
        engine_->tensor_shape("pixel_values") != std::vector<int64_t>{1, 3, 960, 960} ||
        engine_->tensor_dtype("pixel_values") != DType::kFloat32)
        throw std::invalid_argument("pp_ocrv5_det engine has an invalid image profile");
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImageToSemanticSegmentation>(*this,
                                                                   {fields.data(), fields.size()})};
}
internal::SemanticSegmentationResult
Pipeline::run(const internal::ImageToSemanticSegmentationRequest& request,
              internal::ConfigView supplied) {
    internal::validate_config({fields.data(), fields.size()}, supplied);
    double threshold = 0.3;
    for (const auto& entry : supplied)
        threshold = internal::config_value_as<double>(entry.value);
    if (!std::isfinite(threshold) || threshold <= 0 || threshold >= 1)
        throw internal::ConfigError("pp_ocrv5_det mask_threshold must be finite in (0,1)");
    auto pixels = preprocess(request.image);
    const auto outputs =
        engine_->forward({{"pixel_values", {pixels.data(), {1, 3, 960, 960}, DType::kFloat32}}});
    const auto found = outputs.find("probabilities");
    if (found == outputs.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != std::vector<int64_t>{1, 1, 960, 960})
        throw std::runtime_error("pp_ocrv5_det invalid probability map");
    constexpr size_t area = 960 * 960;
    const auto* values = static_cast<const float*>(found->second.data);
    internal::SemanticSegmentationResult result;
    result.height = result.width = result.score_height = result.score_width = 960;
    result.class_ids = {0, 1};
    result.class_names = {"background", "text"};
    result.vocabulary_id = "PaddlePaddle/PP-OCRv5_mobile_det_safetensors:background-text";
    result.background_label = 0;
    result.score_kind = internal::ScoreKind::Probability;
    result.labels.resize(area);
    result.class_scores.resize(2 * area);
    for (size_t index = 0; index < area; ++index) {
        const float probability = values[index];
        if (!std::isfinite(probability) || probability < 0 || probability > 1)
            throw std::runtime_error("pp_ocrv5_det output probabilities must be finite in [0,1]");
        result.labels[index] = probability > threshold ? 1 : 0;
        result.class_scores[index] = 1 - probability;
        result.class_scores[area + index] = probability;
    }
    return result;
}
} // namespace trtmc::pp_ocrv5_det
