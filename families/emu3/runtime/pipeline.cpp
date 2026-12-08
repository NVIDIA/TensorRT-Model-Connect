/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/emu3/runtime/pipeline.h"

#include "families/emu3/runtime/preprocess.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace trtmc::emu3 {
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
        throw std::runtime_error(std::string("emu3 invalid engine output: ") + name);
    const auto* first = static_cast<const float*>(found->second.data);
    std::vector<float> values(first, first + found->second.numel());
    if (!std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error(std::string("emu3 nonfinite engine output: ") + name);
    return values;
}
} // namespace
Pipeline::Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> text,
                   Tokenizer tokenizer, Config config)
    : vision_(std::move(vision)), text_(std::move(text)), tokenizer_(std::move(tokenizer)),
      config_(std::move(config)) {
    if (!vision_ || !vision_->ok() || !text_ || !text_->ok() || config_.capacity != 4480 ||
        config_.vocab_size != 184622 || config_.code_to_token.size() != 32768)
        throw std::invalid_argument("emu3 invalid engine or multimodal geometry");
}
TextResult Pipeline::generate(const std::string& prompt, const float* pixels, int height, int width,
                              const TextGenerationConfig& request) {
    if (request.top_k != 1 || request.top_p != 1 || request.min_p != 0 ||
        request.temperature != 1 || request.repetition_penalty != 1 ||
        !request.system_prompt.empty() || !request.lora_adapter_id.empty() ||
        request.source_language_token_id >= 0 || request.forced_bos_token_id >= 0 ||
        (request.text_generation_mode != "auto" && request.text_generation_mode != "chat") ||
        (request.eos_token_id != -1 && request.eos_token_id != config_.eos_token_id) ||
        request.block_length != 0 || request.confidence_threshold != -1 ||
        request.stop_on_boxed_answer || request.guidance_scale != -1 || request.cfg_scale != -1 ||
        request.num_steps != -1 || request.sde_gamma != -1 || !request.initial_latents.empty() ||
        !request.condition_latents.empty() || !request.condition_mask.empty() ||
        !request.sampling_steps.empty() || !request.sde_noises.empty())
        throw std::invalid_argument("emu3 supports one-turn image-conditioned greedy chat");
    auto ids = tokenizer_.encode_prompt(prompt);
    if (request.max_new_tokens <= 0 || request.max_new_tokens > 128 ||
        ids.size() + static_cast<std::size_t>(request.max_new_tokens) >
            static_cast<std::size_t>(config_.capacity))
        throw std::invalid_argument(
            "emu3 prompt and generation exceed the bundle sequence capacity");
    int visual = 0;
    for (auto id : ids)
        if (id == config_.image_token_id)
            ++visual;
    if (visual != 4160)
        throw std::invalid_argument("emu3 requires exactly one image placeholder");
    auto prepared = preprocess(pixels, height, width, {.5F, .5F, .5F}, {.5F, .5F, .5F});
    const auto encoded =
        vision_->forward({{"pixel_values", tensor(prepared.data(), {1, 3, 512, 512})}});
    const auto found = encoded.find("image_codes");
    if (found == encoded.end() || !found->second.data || found->second.dtype != DType::kInt32 ||
        found->second.shape != std::vector<std::int64_t>{64, 64})
        throw std::runtime_error("emu3 invalid image codes");
    const auto* codes = static_cast<const std::int32_t*>(found->second.data);
    std::vector<std::int32_t> image;
    for (int row = 0; row < 64; ++row) {
        for (int col = 0; col < 64; ++col) {
            const auto code = codes[row * 64 + col];
            if (code < 0 || code >= 32768)
                throw std::runtime_error("emu3 invalid VQ index");
            image.push_back(config_.code_to_token[code]);
        }
        image.push_back(config_.eol_token_id);
    }
    std::size_t index = 0;
    for (auto& id : ids)
        if (id == config_.image_token_id)
            id = image.at(index++);
    TextResult result;
    for (int step = 0; step < request.max_new_tokens; ++step) {
        std::vector<std::int32_t> input(config_.capacity, 0);
        std::copy(ids.begin(), ids.end(), input.begin());
        std::int32_t last = static_cast<std::int32_t>(ids.size()) - 1;
        TensorMap inputs{{"input_ids", tensor(input.data(), {1, config_.capacity}, DType::kInt32)},
                         {"last_index", tensor(&last, {1}, DType::kInt32)}};
        auto logits = output(text_->forward(inputs), "logits", {1, 1, config_.vocab_size});
        const auto id = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                                  logits.begin());
        result.token_ids.push_back(id);
        if (id == config_.eos_token_id)
            break;
        ids.push_back(id);
    }
    result.text = tokenizer_.decode(result.token_ids);
    return result;
}
} // namespace trtmc::emu3
