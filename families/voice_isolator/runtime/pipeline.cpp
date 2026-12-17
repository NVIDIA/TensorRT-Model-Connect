/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/voice_isolator/runtime/pipeline.h"

#include "families/voice_isolator/runtime/dsp.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::voice_isolator {
Pipeline::Pipeline(std::unique_ptr<ITrtModule> module) : module_(std::move(module)) {
    if (!module_ || !module_->ok() || module_->input_info().size() != 1 ||
        module_->output_info().size() != 1 || !module_->has_input("spectrum") ||
        !module_->has_output("raw") || module_->tensor_dtype("spectrum") != DType::kFloat32 ||
        module_->tensor_dtype("raw") != DType::kFloat32 ||
        module_->tensor_shape("spectrum") != std::vector<std::int64_t>{1, 1025, 801, 2} ||
        module_->tensor_shape("raw") != std::vector<std::int64_t>{1, 1025, 801, 4})
        throw std::invalid_argument("voice_isolator invalid offline engine geometry or dtype");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IAudioToAudio>(*this)};
}

internal::AudioResult Pipeline::run(const internal::AudioToAudioRequest& request,
                                    internal::ConfigView) {
    const auto& audio = request.audio.samples;
    if (audio.size() != 384000 || request.audio.sample_rate != 48000 || request.audio.channels != 1)
        throw std::invalid_argument("voice_isolator requires exactly 384000 mono samples at "
                                    "48000 Hz");
    if (!std::all_of(audio.begin(), audio.end(),
                     [](float x) { return std::isfinite(x) && std::abs(x) <= 1.0F; }))
        throw std::invalid_argument("voice_isolator requires finite normalized PCM in [-1,1]");
    const std::lock_guard lock(mutex_);
    auto spectrum = stft(audio.data(), static_cast<std::int32_t>(audio.size()), 2048, 480);
    Tensor input;
    input.data = spectrum.data();
    input.shape = {1, 1025, 801, 2};
    input.dtype = DType::kFloat32;
    const auto outputs = module_->forward({{"spectrum", input}});
    const auto found = outputs.find("raw");
    if (found == outputs.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != std::vector<std::int64_t>{1, 1025, 801, 4})
        throw std::runtime_error("voice_isolator invalid engine output");
    const auto* values = static_cast<const float*>(found->second.data);
    const std::size_t count = 1025U * 801U * 4U;
    if (!std::all_of(values, values + count, [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("voice_isolator nonfinite decoder output");
    const std::vector<float> raw(values, values + count);
    internal::AudioResult result;
    result.samples =
        render(audio.data(), static_cast<std::int32_t>(audio.size()), spectrum, raw, 2048, 480);
    if (!std::all_of(result.samples.begin(), result.samples.end(),
                     [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("voice_isolator nonfinite PCM output");
    result.sample_rate = 48000;
    result.channels = 1;
    return result;
}
} // namespace trtmc::voice_isolator
