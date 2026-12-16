/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/bitnet/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::bitnet {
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
    if (found == outputs.end() || found->second.dtype != DType::kFloat32 ||
        found->second.shape != shape || !found->second.data)
        throw std::runtime_error("bitnet invalid engine output: " + name);
    const auto* start = static_cast<const float*>(found->second.data);
    std::vector<float> result(start, start + found->second.numel());
    if (!std::all_of(result.begin(), result.end(),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("bitnet nonfinite engine output: " + name);
    return result;
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
                   Config config)
    : decoder_(std::move(decoder)), tokenizer_(std::move(tokenizer)), config_(config) {
    if (!decoder_ || !decoder_->ok() || !tokenizer_ || config_.vocab_size <= 0 ||
        config_.num_layers <= 0 || config_.key_width <= 0 || config_.value_width <= 0 ||
        config_.max_sequence_length <= 0 || config_.bos_token_id < 0 ||
        config_.bos_token_id >= config_.vocab_size || config_.eos_token_ids.empty() ||
        std::any_of(
            config_.eos_token_ids.begin(), config_.eos_token_ids.end(),
            [this](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("bitnet invalid decoder or cache geometry");
}

TextResult Pipeline::generate(const std::string& prompt, const TextGenerationConfig& request) {
    if (request.top_k != 1 || request.repetition_penalty != 1.0F || request.use_chat_template ||
        request.stop_on_boxed_answer || !request.system_prompt.empty() ||
        !request.lora_adapter_id.empty() || request.source_language_token_id >= 0 ||
        request.forced_bos_token_id >= 0 ||
        (request.text_generation_mode != "auto" && request.text_generation_mode != "raw"))
        throw std::invalid_argument("bitnet supports raw greedy generation");
    const auto limit =
        request.max_new_tokens > 0 ? request.max_new_tokens : default_max_new_tokens();
    auto ids = tokenizer_->encode(prompt);
    if (ids.empty())
        ids.push_back(config_.bos_token_id);
    const auto capacity = config_.max_sequence_length;
    if (limit > capacity || ids.size() > static_cast<std::size_t>(capacity - limit))
        throw std::invalid_argument("bitnet request exceeds the bundle cache capacity");
    if (std::any_of(ids.begin(), ids.end(),
                    [this](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("bitnet tokenizer emitted invalid token IDs");
    const auto eos = request.eos_token_id >= 0 ? std::vector<std::int32_t>{request.eos_token_id}
                                               : config_.eos_token_ids;
    if (request.eos_token_id >= config_.vocab_size)
        throw std::invalid_argument("bitnet invalid EOS override");
    const auto width = config_.key_width;
    const auto value_width = config_.value_width;
    const auto count = static_cast<std::size_t>(capacity) * width;
    const auto value_count = static_cast<std::size_t>(capacity) * value_width;
    std::vector<std::vector<float>> keys(config_.num_layers, std::vector<float>(count));
    std::vector<std::vector<float>> values(config_.num_layers, std::vector<float>(value_count));
    std::int32_t position = 0;
    auto step = [&](std::int32_t token) {
        TensorMap inputs{
            {"input_ids", tensor(&token, {1}, DType::kInt32)},
            {"position", tensor(&position, {1}, DType::kInt32)},
        };
        for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
            inputs["past_k_" + std::to_string(layer)] =
                tensor(keys[layer].data(), {capacity, width});
            inputs["past_v_" + std::to_string(layer)] =
                tensor(values[layer].data(), {capacity, value_width});
        }
        const auto outputs = decoder_->forward(inputs);
        for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
            keys[layer] =
                copy_output(outputs, "present_k_" + std::to_string(layer), {capacity, width});
            values[layer] =
                copy_output(outputs, "present_v_" + std::to_string(layer), {capacity, value_width});
        }
        ++position;
        return copy_output(outputs, "logits", {1, config_.vocab_size});
    };
    std::vector<float> logits;
    for (auto id : ids)
        logits = step(id);
    TextResult result;
    for (std::int32_t index = 0; index < limit; ++index) {
        const auto next = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                                    logits.begin());
        result.token_ids.push_back(next);
        if (std::find(eos.begin(), eos.end(), next) != eos.end())
            break;
        if (index + 1 < limit)
            logits = step(next);
    }
    result.text = tokenizer_->decode(result.token_ids);
    return result;
}

} // namespace trtmc::bitnet
