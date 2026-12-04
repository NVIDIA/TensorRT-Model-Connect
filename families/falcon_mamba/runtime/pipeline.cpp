/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/falcon_mamba/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::falcon_mamba {
namespace {

Tensor tensor(void* data, std::vector<std::int64_t> shape, DType dtype = DType::kFloat32) {
    Tensor result;
    result.data = data;
    result.shape = std::move(shape);
    result.dtype = dtype;
    return result;
}

void require_binding(const ITrtModule& module, const std::string& name, bool input,
                     std::vector<std::int64_t> shape, DType type = DType::kFloat32) {
    if (!(input ? module.has_input(name) : module.has_output(name)) ||
        module.tensor_shape(name) != shape || module.tensor_dtype(name) != type)
        throw std::invalid_argument("falcon_mamba unexpected engine binding: " + name);
}

std::vector<float> copy_output(const TensorMap& outputs, const std::string& name,
                               const std::vector<std::int64_t>& shape) {
    const auto it = outputs.find(name);
    if (it == outputs.end() || it->second.dtype != DType::kFloat32 || it->second.shape != shape ||
        !it->second.data)
        throw std::runtime_error("falcon_mamba invalid engine output: " + name);
    const auto* start = static_cast<const float*>(it->second.data);
    std::vector<float> result(start, start + it->second.numel());
    if (!std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("falcon_mamba nonfinite engine output: " + name);
    return result;
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
                   Config config)
    : decoder_(std::move(decoder)), tokenizer_(std::move(tokenizer)), config_(config) {
    if (!decoder_ || !decoder_->ok() || !tokenizer_ || config_.vocab_size <= 0 ||
        config_.num_layers <= 0 || config_.intermediate_size <= 0 || config_.state_size <= 0 ||
        config_.conv_kernel < 2 || config_.max_sequence_length < 2 || config_.bos_token_id < 0 ||
        config_.bos_token_id >= config_.vocab_size || config_.eos_token_id < 0 ||
        config_.eos_token_id >= config_.vocab_size)
        throw std::invalid_argument("falcon_mamba invalid modules or recurrent geometry");
    const auto count = 1 + 2 * static_cast<std::size_t>(config_.num_layers);
    if (decoder_->input_info().size() != count || decoder_->output_info().size() != count)
        throw std::invalid_argument("falcon_mamba recurrent binding count disagrees with the plan");
    require_binding(*decoder_, "token_id", true, {1}, DType::kInt32);
    require_binding(*decoder_, "logits", false, {1, config_.vocab_size});
    for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
        const auto suffix = std::to_string(layer);
        const std::vector<std::int64_t> conv{config_.intermediate_size, config_.conv_kernel};
        const std::vector<std::int64_t> state{config_.intermediate_size, config_.state_size};
        require_binding(*decoder_, "conv_state_" + suffix, true, conv);
        require_binding(*decoder_, "present_conv_" + suffix, false, conv);
        require_binding(*decoder_, "ssm_state_" + suffix, true, state);
        require_binding(*decoder_, "present_ssm_" + suffix, false, state);
    }
}

TextResult Pipeline::generate(const std::string& prompt, const TextGenerationConfig& request) {
    const std::lock_guard<std::mutex> lock(generation_mutex_);
    if (!decoder_->ok())
        throw std::runtime_error(
            "falcon_mamba decoder is unusable; reload the task before retrying");
    if (request.top_k != 1 || request.repetition_penalty != 1.0F || request.use_chat_template ||
        !request.system_prompt.empty() || !request.lora_adapter_id.empty() ||
        request.source_language_token_id >= 0 || request.forced_bos_token_id >= 0 ||
        (request.text_generation_mode != "auto" && request.text_generation_mode != "raw"))
        throw std::invalid_argument("falcon_mamba supports raw greedy generation");
    const auto limit =
        request.max_new_tokens > 0 ? request.max_new_tokens : default_max_new_tokens();
    constexpr std::size_t kMaximumPromptBytes = 64 * 1024;
    if (prompt.size() > kMaximumPromptBytes || limit >= config_.max_sequence_length)
        throw std::invalid_argument(
            "falcon_mamba request exceeds the prompt or generation capacity");
    auto ids = tokenizer_->encode(prompt);
    if (ids.empty())
        ids.push_back(config_.bos_token_id);
    if (ids.size() > static_cast<std::size_t>(config_.max_sequence_length - limit))
        throw std::invalid_argument("falcon_mamba request exceeds bundle sequence capacity");
    if (std::any_of(ids.begin(), ids.end(),
                    [this](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("falcon_mamba tokenizer emitted invalid token IDs");
    const auto eos = request.eos_token_id >= 0 ? request.eos_token_id : config_.eos_token_id;
    if (eos >= config_.vocab_size)
        throw std::invalid_argument("falcon_mamba invalid EOS override");
    const auto inner = config_.intermediate_size;
    std::vector<std::vector<float>> conv(
        config_.num_layers,
        std::vector<float>(static_cast<std::size_t>(inner) * config_.conv_kernel));
    std::vector<std::vector<float>> state(
        config_.num_layers,
        std::vector<float>(static_cast<std::size_t>(inner) * config_.state_size));
    auto step = [&](std::int32_t token) {
        TensorMap inputs{{"token_id", tensor(&token, {1}, DType::kInt32)}};
        for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
            inputs["conv_state_" + std::to_string(layer)] =
                tensor(conv[layer].data(), {inner, config_.conv_kernel});
            inputs["ssm_state_" + std::to_string(layer)] =
                tensor(state[layer].data(), {inner, config_.state_size});
        }
        const auto outputs = decoder_->forward(inputs);
        for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
            conv[layer] = copy_output(outputs, "present_conv_" + std::to_string(layer),
                                      {inner, config_.conv_kernel});
            state[layer] = copy_output(outputs, "present_ssm_" + std::to_string(layer),
                                       {inner, config_.state_size});
        }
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
        if (next == eos)
            break;
        if (index + 1 < limit)
            logits = step(next);
    }
    result.text = tokenizer_->decode(result.token_ids);
    return result;
}

} // namespace trtmc::falcon_mamba
