/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llava_next_video/runtime/pipeline.h"

#include "families/llava_next_video/runtime/preprocess.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace trtmc::llava_next_video {
namespace {
Tensor tensor(void* p, std::vector<std::int64_t> shape, DType dtype = DType::kFloat32) {
    Tensor t;
    t.data = p;
    t.shape = std::move(shape);
    t.dtype = dtype;
    return t;
}
std::vector<float> output(const TensorMap& values, const std::string& name,
                          const std::vector<std::int64_t>& shape) {
    const auto i = values.find(name);
    if (i == values.end() || !i->second.data || i->second.dtype != DType::kFloat32 ||
        i->second.shape != shape)
        throw std::runtime_error("llava_next_video invalid output " + name);
    const auto* p = static_cast<const float*>(i->second.data);
    std::vector<float> result(p, p + i->second.numel());
    if (!std::all_of(result.begin(), result.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("llava_next_video nonfinite output");
    return result;
}
} // namespace
Pipeline::Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> text,
                   Tokenizer tokenizer, Config config)
    : vision_(std::move(vision)), text_(std::move(text)), tokenizer_(std::move(tokenizer)),
      c_(std::move(config)) {
    if (!vision_ || !vision_->ok() || !text_ || !text_->ok() || c_.hidden_size != 4096 ||
        c_.vocab_size != 32064 || c_.mean.size() != 3 || c_.standard_deviation.size() != 3)
        throw std::invalid_argument("llava_next_video invalid runtime geometry");
}
TextResult Pipeline::generate_video(const std::string& prompt, Span<const VideoFrameView> frames,
                                    const TextGenerationConfig& request) {
    const std::lock_guard<std::mutex> lock(generation_mutex_);
    if (request.max_new_tokens < 1 || request.max_new_tokens > 128 || request.temperature != 1 ||
        request.top_k != 1 || request.top_p != 1 || request.min_p != 0 ||
        request.repetition_penalty != 1 || !request.system_prompt.empty() ||
        !request.lora_adapter_id.empty() || request.source_language_token_id >= 0 ||
        request.forced_bos_token_id >= 0 ||
        (request.text_generation_mode != "auto" && request.text_generation_mode != "chat") ||
        (request.eos_token_id != -1 && request.eos_token_id != 2) || request.block_length != 0 ||
        request.confidence_threshold != -1 || request.stop_on_boxed_answer ||
        request.guidance_scale != -1 || request.cfg_scale != -1 || request.num_steps != -1 ||
        request.sde_gamma != -1 || !request.initial_latents.empty() ||
        !request.condition_latents.empty() || !request.condition_mask.empty() ||
        !request.sampling_steps.empty() || !request.sde_noises.empty())
        throw std::invalid_argument(
            "llava_next_video supports one-turn greedy video chat up to 128 new tokens");
    auto ids = tokenizer_.encode_prompt(prompt);
    if (ids.size() + static_cast<std::size_t>(request.max_new_tokens) > 512)
        throw std::invalid_argument("llava_next_video prompt exceeds the 512-token profile");
    auto pixels = preprocess(frames, c_.mean, c_.standard_deviation);
    auto features =
        output(vision_->forward({{"pixel_values", tensor(pixels.data(), {2, 3, 336, 336})}}),
               "video_features", {2, 144, c_.hidden_size});
    std::vector<std::int32_t> padded(512), indices(512, c_.indexed_video_positions ? -1 : 0);
    int visual = 0;
    for (std::size_t i = 0; i < ids.size(); ++i)
        if (ids[i] == 32000)
            indices[i] = visual++;
    if (visual != 288)
        throw std::invalid_argument("llava_next_video requires 288 video placeholders");
    TextResult result;
    for (int step = 0; step < request.max_new_tokens; ++step) {
        std::copy(ids.begin(), ids.end(), padded.begin());
        std::int32_t last = static_cast<std::int32_t>(ids.size()) - 1;
        auto logits = output(
            text_->forward({{"input_ids", tensor(padded.data(), {1, 512}, DType::kInt32)},
                            {"video_indices", tensor(indices.data(), {1, 512}, DType::kInt32)},
                            {"video_features", tensor(features.data(), {288, c_.hidden_size})},
                            {"last_index", tensor(&last, {1}, DType::kInt32)}}),
            "logits", {1, 1, c_.vocab_size});
        const auto id = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                                  logits.begin());
        result.token_ids.push_back(id);
        if (id == 2)
            break;
        ids.push_back(id);
    }
    result.text = tokenizer_.decode(result.token_ids);
    return result;
}
} // namespace trtmc::llava_next_video
