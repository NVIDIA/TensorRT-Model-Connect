/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/pe_audio/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace trtmc::pe_audio {
Pipeline::Pipeline(std::unique_ptr<ITrtModule> engine) : engine_(std::move(engine)) {
    if (!engine_ || !engine_->ok())
        throw std::invalid_argument("pe_audio requires a loaded feature engine");
}
AudioFeatureResult Pipeline::extract(const AudioFeatureRequest& request) {
    if (!request.samples.data() || request.samples.size() != kInputSamples ||
        request.sample_rate != 48000 || request.channels != 1)
        throw std::invalid_argument("pe_audio requires exactly 96000 mono PCM samples at 48000 Hz");
    if (!std::all_of(request.samples.begin(), request.samples.end(),
                     [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument("pe_audio requires finite PCM samples");
    auto audio = std::vector<float>(request.samples.begin(), request.samples.end());
    Tensor tensor;
    tensor.data = audio.data();
    tensor.shape = {1, 1, 96000, 1};
    tensor.dtype = DType::kFloat32;
    const std::lock_guard<std::mutex> lock(mutex_);
    const auto outputs = engine_->forward({{"input_values", tensor}});
    const auto found = outputs.find("features");
    if (found == outputs.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != std::vector<std::int64_t>{1, 50, 1024})
        throw std::runtime_error("pe_audio engine returned invalid frame features");
    const auto* values = static_cast<const float*>(found->second.data);
    AudioFeatureResult result;
    result.features.assign(values, values + 50 * 1024);
    if (!std::all_of(result.features.begin(), result.features.end(),
                     [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("pe_audio returned nonfinite features");
    result.frames = 50;
    result.dim = 1024;
    result.sample_rate = 48000;
    result.hop_length = 1920;
    return result;
}
} // namespace trtmc::pe_audio
