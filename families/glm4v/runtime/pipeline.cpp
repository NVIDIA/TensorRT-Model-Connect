/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/glm4v/runtime/pipeline.h"

#include "families/glm4v/runtime/positions.h"
#include "families/glm4v/runtime/preprocess.h"
#include "trtmc/internal/config.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace trtmc::glm4v {
namespace {
Tensor tensor(void* data, std::vector<std::int64_t> shape, DType dtype = DType::kFloat32) {
    Tensor value;
    value.data = data;
    value.shape = std::move(shape);
    value.dtype = dtype;
    return value;
}
std::vector<float> output(const TensorMap& outputs, const char* name,
                          const std::vector<std::int64_t>& shape) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != shape)
        throw std::runtime_error(std::string("glm4v invalid engine output: ") + name);
    const auto* first = static_cast<const float*>(found->second.data);
    std::vector<float> values(first, first + found->second.numel());
    if (!std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error(std::string("glm4v nonfinite engine output: ") + name);
    return values;
}
} // namespace
Pipeline::Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> text,
                   Tokenizer tokenizer, Config config)
    : vision_(std::move(vision)), text_(std::move(text)), tokenizer_(std::move(tokenizer)),
      config_(config) {
    if (!vision_ || !vision_->ok() || !text_ || !text_->ok() || config_.capacity != 256 ||
        config_.latent_queries != 64 || config_.hidden_size <= 0 || config_.vocab_size != 151552)
        throw std::invalid_argument("glm4v invalid engine or multimodal geometry");
}
std::pair<std::int32_t, std::int32_t> Pipeline::vision_input_shape() const noexcept {
    return {224, 224};
}

TextResult Pipeline::generate(const std::string& prompt, const float* pixels, int height, int width,
                              const TextGenerationConfig& request) {
    if (request.top_k != 1 || request.top_p != 1 || request.min_p != 0 ||
        request.temperature != 1 || request.repetition_penalty != 1 ||
        (!request.use_chat_template && !request.system_prompt.empty()) ||
        !request.lora_adapter_id.empty() || request.source_language_token_id >= 0 ||
        request.forced_bos_token_id >= 0 ||
        (request.text_generation_mode != "auto" && request.text_generation_mode != "raw") ||
        (request.eos_token_id != -1 && request.eos_token_id != 151329 &&
         request.eos_token_id != 151336 && request.eos_token_id != 151338 &&
         request.eos_token_id != 151348) ||
        request.block_length != 0 || request.confidence_threshold != -1 ||
        request.stop_on_boxed_answer || request.guidance_scale != -1 || request.cfg_scale != -1 ||
        request.num_steps != -1 || request.sde_gamma != -1 || !request.initial_latents.empty() ||
        !request.condition_latents.empty() || !request.condition_mask.empty() ||
        !request.sampling_steps.empty() || !request.sde_noises.empty())
        throw internal::ConfigError("glm4v supports raw image-conditioned greedy generation");
    auto ids = tokenizer_.encode_prompt(prompt, request.use_chat_template, request.system_prompt);
    if (request.max_new_tokens <= 0 || request.max_new_tokens > config_.capacity ||
        ids.size() + static_cast<std::size_t>(request.max_new_tokens) >
            static_cast<std::size_t>(config_.capacity))
        throw internal::ConfigError(
            "glm4v prompt and generation exceed the bundle sequence capacity");
    const auto [required_height, required_width] = vision_input_shape();
    if (!pixels || height != required_height || width != required_width)
        throw internal::ConfigError("glm4v requires a 224x224 RGB image");
    auto prepared = preprocess(pixels, height, width);
    auto images = output(vision_->forward({{"pixel_values", tensor(prepared.data(), {256, 1176})}}),
                         "image_features", {1, config_.latent_queries, config_.hidden_size});
    TextResult result;
    for (int step = 0; step < request.max_new_tokens; ++step) {
        std::vector<std::int32_t> input(config_.capacity, 151329);
        std::copy(ids.begin(), ids.end(), input.begin());
        auto positions = image_positions(ids, config_.capacity);
        std::int32_t last = static_cast<std::int32_t>(ids.size()) - 1;
        auto logits = output(
            text_->forward(
                {{"input_ids", tensor(input.data(), {1, config_.capacity}, DType::kInt32)},
                 {"image_indices",
                  tensor(positions.image_indices.data(), {1, config_.capacity}, DType::kInt32)},
                 {"position_ids",
                  tensor(positions.coordinates.data(), {3, config_.capacity}, DType::kInt32)},
                 {"image_features",
                  tensor(images.data(), {1, config_.latent_queries, config_.hidden_size})},
                 {"last_index", tensor(&last, {1}, DType::kInt32)}}),
            "logits", {1, 1, config_.vocab_size});
        // The generated sequence must retain exactly one image block.
        logits[151343] = -std::numeric_limits<float>::infinity();
        const auto id = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                                  logits.begin());
        result.token_ids.push_back(id);
        const bool eos = request.eos_token_id >= 0
                             ? id == request.eos_token_id
                             : (id == 151329 || id == 151336 || id == 151338 || id == 151348);
        if (eos)
            break;
        ids.push_back(id);
    }
    result.text = tokenizer_.decode(result.token_ids);
    return result;
}
} // namespace trtmc::glm4v
