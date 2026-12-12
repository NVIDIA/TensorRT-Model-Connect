/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/pe_audio_video/runtime/pipeline.h"

#include "families/pe_audio_video/runtime/preprocess.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace trtmc::pe_audio_video {
namespace {
Tensor tensor(void* p, std::vector<std::int64_t> shape, DType type = DType::kFloat32) {
    Tensor t;
    t.data = p;
    t.shape = std::move(shape);
    t.dtype = type;
    return t;
}
std::vector<float> output(const TensorMap& values, const std::string& name,
                          const std::vector<std::int64_t>& shape) {
    const auto it = values.find(name);
    if (it == values.end() || !it->second.data || it->second.dtype != DType::kFloat32 ||
        it->second.shape != shape)
        throw std::runtime_error("pe_audio_video invalid output " + name);
    const auto* p = static_cast<const float*>(it->second.data);
    std::vector<float> result(p, p + it->second.numel());
    if (!std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("pe_audio_video nonfinite output");
    return result;
}
} // namespace
Pipeline::Pipeline(Modules modules, Tokenizer tokenizer)
    : modules_(std::move(modules)), tokenizer_(std::move(tokenizer)) {
    for (const auto& module : modules_)
        if (!module || !module->ok())
            throw std::invalid_argument("pe_audio_video requires five valid TensorRT engines");
}
EmbeddingResult Pipeline::embed_text(const std::string& text) {
    const std::lock_guard<std::mutex> lock(execution_mutex_);
    const auto ids = tokenizer_.encode(text);
    if (ids.size() > 64)
        throw std::invalid_argument("pe_audio_video text exceeds the 64-token profile");
    std::vector<std::int32_t> padded(64, 50283);
    std::copy(ids.begin(), ids.end(), padded.begin());
    std::vector<float> mask(64);
    std::fill(mask.begin(), mask.begin() + ids.size(), 1.F);
    return {
        output(modules_[4]->forward({{"input_ids", tensor(padded.data(), {1, 64}, DType::kInt32)},
                                     {"attention_mask", tensor(mask.data(), {1, 64})}}),
               "embedding", {1, 1024}),
        1024};
}
EmbeddingResult Pipeline::embed_audio_video(Span<const float> samples, std::int32_t rate,
                                            Span<const VideoFrameView> frames) {
    const std::lock_guard<std::mutex> lock(execution_mutex_);
    if (rate != kAudioProfile.sample_rate || samples.size() != kAudioProfile.sample_count ||
        !samples.data())
        throw std::invalid_argument("pe_audio_video requires 96000 mono samples at 48000 Hz");
    if (!std::all_of(samples.data(), samples.data() + samples.size(),
                     [](float x) { return std::isfinite(x) && x >= -1 && x <= 1; }))
        throw std::invalid_argument("pe_audio_video requires finite PCM in [-1,1]");
    auto pixels = preprocess(frames);
    std::vector<float> audio(samples.data(), samples.data() + samples.size());
    auto ah =
        output(modules_[0]->forward({{"input_values", tensor(audio.data(), {1, 1, 96000, 1})}}),
               "audio_hidden", {1, 50, 1792});
    auto vision =
        output(modules_[1]->forward({{"pixel_values", tensor(pixels.data(), {2, 3, 336, 336})}}),
               "vision_logits", {2, 1024});
    auto vh = output(modules_[2]->forward({{"vision_logits", tensor(vision.data(), {1, 2, 1024})}}),
                     "video_hidden", {1, 2, 1792});
    return {output(modules_[3]->forward({{"audio_hidden", tensor(ah.data(), {1, 50, 1792})},
                                         {"video_hidden", tensor(vh.data(), {1, 2, 1792})}}),
                   "embedding", {1, 1024}),
            1024};
}
} // namespace trtmc::pe_audio_video
