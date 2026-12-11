/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/sew/runtime/pipeline.h"

#include "families/sew/runtime/audio_preprocess.h"

#include <stdexcept>
namespace trtmc::sew {
Pipeline::Pipeline(std::unique_ptr<ITrtModule> engine, RuntimeConfig config)
    : engine_(std::move(engine)), config_(config) {
    if (!engine_ || !engine_->ok() || config_.input_samples != 16000 ||
        config_.sample_rate != 16000 || config_.frames <= 0 || config_.width <= 0 ||
        config_.frame_stride_samples == 0 || !std::isfinite(config_.first_frame_center_samples) ||
        config_.first_frame_center_samples < 0 || !engine_->has_input("input_values") ||
        engine_->tensor_shape("input_values") != std::vector<int64_t>{1, 16000} ||
        engine_->tensor_dtype("input_values") != DType::kFloat32)
        throw std::invalid_argument("sew engine and frame metadata are invalid");
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IAudioToFrameFeatures>(*this)};
}
internal::AudioFrameFeaturesResult
Pipeline::run(const internal::AudioToFrameFeaturesRequest& request, internal::ConfigView config) {
    internal::validate_config({}, config);
    if (request.audio.channels != 1 || request.audio.sample_rate.value_or(16000) != 16000 ||
        request.audio.samples.size() != 16000)
        throw std::invalid_argument("sew requires exactly 16000 mono samples at 16000 Hz");
    auto samples = normalize(request.audio.samples);
    const auto outputs =
        engine_->forward({{"input_values", {samples.data(), {1, 16000}, DType::kFloat32}}});
    const auto found = outputs.find("features");
    if (found == outputs.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != std::vector<int64_t>{1, config_.frames, config_.width})
        throw std::runtime_error("sew feature output is invalid");
    const auto* values = static_cast<const float*>(found->second.data);
    internal::AudioFrameFeaturesResult result;
    result.features = {{values, values + found->second.numel()},
                       static_cast<uint64_t>(config_.frames),
                       static_cast<uint64_t>(config_.width)};
    for (const auto number : result.features.values)
        if (!std::isfinite(number))
            throw std::runtime_error("sew feature output is nonfinite");
    result.sample_rate = config_.sample_rate;
    result.frame_stride_samples = config_.frame_stride_samples;
    result.first_frame_center_samples = config_.first_frame_center_samples;
    return result;
}
} // namespace trtmc::sew
