/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/git/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace trtmc::git {
namespace {
Tensor tensor(void* data, std::vector<std::int64_t> shape, DType dtype = DType::kFloat32) {
    Tensor value;
    value.data = data;
    value.shape = std::move(shape);
    value.dtype = dtype;
    return value;
}

std::vector<float> copy_output(const TensorMap& outputs, const std::string& name,
                               const std::vector<std::int64_t>& shape) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != shape)
        throw std::runtime_error("git invalid engine output: " + name);
    const auto* values = static_cast<const float*>(found->second.data);
    std::vector<float> result(values, values + found->second.numel());
    if (!std::all_of(result.begin(), result.end(),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("git nonfinite engine output: " + name);
    return result;
}
} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> prefill,
                   std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
                   Config config)
    : vision_(std::move(vision)), prefill_(std::move(prefill)), decoder_(std::move(decoder)),
      tokenizer_(std::move(tokenizer)), config_(std::move(config)) {
    if (!vision_ || !vision_->ok() || !prefill_ || !prefill_->ok() || !decoder_ ||
        !decoder_->ok() || !tokenizer_ || config_.hidden_size <= 0 || config_.num_layers <= 0 ||
        config_.visual_tokens <= 0 || config_.max_sequence_length <= 1 || config_.vocab_size <= 0 ||
        config_.bos_token_id < 0 || config_.bos_token_id >= config_.vocab_size ||
        config_.eos_token_id < 0 || config_.eos_token_id >= config_.vocab_size)
        throw std::invalid_argument("git invalid vision or decoder geometry");
}

std::int32_t Pipeline::default_vision_max_new_tokens() const noexcept {
    return std::min<std::int32_t>(16, config_.max_sequence_length - 1);
}

TextResult Pipeline::generate(const std::string& prompt, const float* source, std::int32_t height,
                              std::int32_t width, const TextGenerationConfig& request) {
    if (!source || height <= 0 || width <= 0 ||
        static_cast<std::size_t>(height) > std::numeric_limits<std::size_t>::max() / width / 3)
        throw std::invalid_argument("git requires a nonempty RGB image");
    if (!std::all_of(source, source + static_cast<std::size_t>(height) * width * 3,
                     [](float value) { return std::isfinite(value) && value >= 0 && value <= 1; }))
        throw std::invalid_argument("git requires finite RGB pixels in [0,1]");
    if (request.top_k != 1 || request.repetition_penalty != 1.0F || request.use_chat_template ||
        !request.system_prompt.empty() || !request.lora_adapter_id.empty() ||
        request.source_language_token_id >= 0 || request.forced_bos_token_id >= 0 ||
        (request.text_generation_mode != "auto" && request.text_generation_mode != "raw"))
        throw std::invalid_argument(
            "git supports raw greedy image captioning with an optional caption prefix");
    constexpr std::size_t kMaximumPrefixBytes = 16384;
    if (prompt.size() > kMaximumPrefixBytes)
        throw std::invalid_argument("git caption prefix exceeds the tokenizer byte budget");
    auto ids = tokenizer_->encode(prompt);
    if (ids.size() < 2 || ids.front() != config_.bos_token_id || ids.back() != config_.eos_token_id)
        throw std::runtime_error("git tokenizer must frame its caption prefix with CLS and SEP");
    ids.pop_back();
    const auto limit =
        request.max_new_tokens > 0 ? request.max_new_tokens : default_vision_max_new_tokens();
    const auto capacity = config_.max_sequence_length;
    if (limit > capacity || ids.size() > static_cast<std::size_t>(capacity - limit))
        throw std::invalid_argument("git request exceeds the bundle text capacity");
    if (std::any_of(ids.begin(), ids.end(),
                    [this](auto id) { return id < 0 || id >= config_.vocab_size; }) ||
        request.eos_token_id >= config_.vocab_size)
        throw std::invalid_argument("git invalid caption token ID");
    const auto eos = request.eos_token_id >= 0 ? request.eos_token_id : config_.eos_token_id;
    auto pixels = preprocess_git_image(source, height, width, config_.preprocess);
    auto features = copy_output(
        vision_->forward(
            {{"pixel_values", tensor(pixels.data(), {1, 3, config_.preprocess.input_image_h,
                                                     config_.preprocess.input_image_w})}}),
        "visual_features", {config_.visual_tokens, config_.hidden_size});
    const auto visual = prefill_->forward(
        {{"visual_features",
          tensor(features.data(), {config_.visual_tokens, config_.hidden_size})}});
    const auto total = config_.visual_tokens + capacity;
    const auto count = static_cast<std::size_t>(total) * config_.hidden_size;
    std::vector<std::vector<float>> keys(config_.num_layers, std::vector<float>(count));
    std::vector<std::vector<float>> values(config_.num_layers, std::vector<float>(count));
    for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
        const auto key = copy_output(visual, "visual_k_" + std::to_string(layer),
                                     {config_.visual_tokens, config_.hidden_size});
        const auto value = copy_output(visual, "visual_v_" + std::to_string(layer),
                                       {config_.visual_tokens, config_.hidden_size});
        std::copy(key.begin(), key.end(), keys[layer].begin());
        std::copy(value.begin(), value.end(), values[layer].begin());
    }
    std::int32_t position = 0;
    auto step = [&](std::int32_t token) {
        TensorMap inputs{{"input_ids", tensor(&token, {1}, DType::kInt32)},
                         {"position", tensor(&position, {1}, DType::kInt32)}};
        for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
            inputs["past_k_" + std::to_string(layer)] =
                tensor(keys[layer].data(), {total, config_.hidden_size});
            inputs["past_v_" + std::to_string(layer)] =
                tensor(values[layer].data(), {total, config_.hidden_size});
        }
        const auto outputs = decoder_->forward(inputs);
        for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
            keys[layer] = copy_output(outputs, "present_k_" + std::to_string(layer),
                                      {total, config_.hidden_size});
            values[layer] = copy_output(outputs, "present_v_" + std::to_string(layer),
                                        {total, config_.hidden_size});
        }
        ++position;
        return copy_output(outputs, "logits", {1, config_.vocab_size});
    };
    std::vector<float> logits;
    for (const auto id : ids)
        logits = step(id);
    TextResult result;
    for (std::int32_t index = 0; index < limit; ++index) {
        const auto next = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                                    logits.begin());
        result.token_ids.push_back(next);
        if (next == eos)
            break;
        if (index + 1 < limit)
            logits = step(next);
    }
    result.text = tokenizer_->decode(result.token_ids);
    return result;
}

} // namespace trtmc::git
