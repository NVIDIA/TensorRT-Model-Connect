/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/idefics2/runtime/pipeline.h"

#include "families/idefics2/runtime/preprocess.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace trtmc::idefics2 {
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
        found->second.shape != shape ||
        reinterpret_cast<std::uintptr_t>(found->second.data) % alignof(float) != 0)
        throw std::runtime_error(std::string("idefics2 invalid engine output: ") + name);
    const auto* first = static_cast<const float*>(found->second.data);
    std::vector<float> values(first, first + found->second.numel());
    if (!std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error(std::string("idefics2 nonfinite engine output: ") + name);
    return values;
}
} // namespace
Pipeline::Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> text,
                   Tokenizer tokenizer, Config config, std::string primary)
    : vision_(std::move(vision)), text_(std::move(text)), tokenizer_(std::move(tokenizer)),
      config_(config), primary_(std::move(primary)) {
    if (!vision_ || !vision_->ok() || !text_ || !text_->ok() || config_.capacity != 512 ||
        config_.latent_queries != 64 || config_.hidden_size <= 0 || config_.vocab_size != 32003)
        throw std::invalid_argument("idefics2 invalid engine or multimodal geometry");
}
TextResult Pipeline::generate(const std::string& prompt, const float* pixels, int height, int width,
                              const TextGenerationConfig& request) {
    const std::lock_guard<std::mutex> lock(generation_mutex_);
    if (request.top_k != 1 || request.top_p != 1 || request.min_p != 0 ||
        request.temperature != 1 || request.repetition_penalty != 1 || request.use_chat_template ||
        !request.system_prompt.empty() || !request.lora_adapter_id.empty() ||
        request.source_language_token_id >= 0 || request.forced_bos_token_id >= 0 ||
        (request.text_generation_mode != "auto" && request.text_generation_mode != "raw") ||
        (request.eos_token_id != -1 && request.eos_token_id != 2 &&
         request.eos_token_id != 32002) ||
        request.block_length != 0 || request.confidence_threshold != -1 ||
        request.stop_on_boxed_answer || request.guidance_scale != -1 || request.cfg_scale != -1 ||
        request.num_steps != -1 || request.sde_gamma != -1 || !request.initial_latents.empty() ||
        !request.condition_latents.empty() || !request.condition_mask.empty() ||
        !request.sampling_steps.empty() || !request.sde_noises.empty())
        throw std::invalid_argument("idefics2 supports raw image-conditioned greedy generation");
    tokenizer_.validate_prompt_size(prompt.size(), config_.capacity);
    auto ids = tokenizer_.encode_prompt(prompt);
    if (request.max_new_tokens <= 0 || request.max_new_tokens > config_.capacity ||
        ids.size() + static_cast<std::size_t>(request.max_new_tokens) >
            static_cast<std::size_t>(config_.capacity))
        throw std::invalid_argument(
            "idefics2 prompt and generation exceed the bundle sequence capacity");
    auto prepared = preprocess(pixels, height, width);
    std::vector<float> images;
    for (int crop = 0; crop < 5; ++crop) {
        auto values =
            output(vision_->forward({{"pixel_values", tensor(prepared.data() + crop * 3 * 378 * 378,
                                                             {1, 3, 378, 378})}}),
                   "image_features", {1, config_.latent_queries, config_.hidden_size});
        images.insert(images.end(), values.begin(), values.end());
    }
    TextResult result;
    for (int step = 0; step < request.max_new_tokens; ++step) {
        std::vector<std::int32_t> input(config_.capacity, 0), positions(config_.capacity, 0);
        std::copy(ids.begin(), ids.end(), input.begin());
        int visual = 0;
        for (std::size_t i = 0; i < ids.size(); ++i)
            if (input[i] == 32001)
                positions[i] = visual++;
        if (visual != 320)
            throw std::invalid_argument("idefics2 requires exactly 320 image placeholders");
        std::int32_t last = static_cast<std::int32_t>(ids.size()) - 1;
        auto logits = output(
            text_->forward(
                {{"input_ids", tensor(input.data(), {1, config_.capacity}, DType::kInt32)},
                 {"image_indices", tensor(positions.data(), {1, config_.capacity}, DType::kInt32)},
                 {"image_features",
                  tensor(images.data(), {5 * config_.latent_queries, config_.hidden_size})},
                 {"last_index", tensor(&last, {1}, DType::kInt32)}}),
            "logits", {1, 1, config_.vocab_size});
        // Preserve the checkpoint generation config's single-token bad words.
        logits[32000] = logits[32001] = -std::numeric_limits<float>::infinity();
        const auto id = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                                  logits.begin());
        result.token_ids.push_back(id);
        if (request.eos_token_id >= 0 ? id == request.eos_token_id : (id == 2 || id == 32002))
            break;
        ids.push_back(id);
    }
    result.text = tokenizer_.decode(result.token_ids);
    return result;
}
} // namespace trtmc::idefics2
