/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/exaone4/runtime/pipeline.h"

#include "trtmc/internal/config.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::exaone4 {
namespace {

Tensor tensor(void* data, std::vector<std::int64_t> shape, DType dtype = DType::kFloat32) {
    Tensor value;
    value.data = data;
    value.shape = std::move(shape);
    value.dtype = dtype;
    return value;
}

std::vector<float> copy(const TensorMap& output, const std::string& name,
                        const std::vector<std::int64_t>& shape) {
    const auto found = output.find(name);
    if (found == output.end() || found->second.shape != shape ||
        found->second.dtype != DType::kFloat32 || !found->second.data)
        throw std::runtime_error("exaone4 invalid engine output: " + name);
    const auto* first = static_cast<const float*>(found->second.data);
    std::vector<float> result(first, first + found->second.numel());
    if (!std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("exaone4 nonfinite engine output: " + name);
    return result;
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> embedding, std::vector<Block> blocks,
                   std::unique_ptr<ITrtModule> head, std::unique_ptr<ITokenizer> tokenizer,
                   Config config)
    : embedding_(std::move(embedding)), blocks_(std::move(blocks)), head_(std::move(head)),
      tokenizer_(std::move(tokenizer)), config_(config) {
    if (!embedding_ || !embedding_->ok() || !head_ || !head_->ok() || !tokenizer_ ||
        config_.vocab_size <= 0 || config_.hidden_size <= 0 || config_.num_layers <= 0 ||
        config_.kv_width <= 0 || config_.max_sequence_length <= 0 || config_.bos_token_id < 0 ||
        config_.bos_token_id >= config_.vocab_size || config_.eos_token_id < 0 ||
        config_.eos_token_id >= config_.vocab_size)
        throw std::invalid_argument("exaone4 invalid runtime geometry");
    std::int32_t next = 0;
    for (const auto& block : blocks_) {
        if (block.first != next || block.last <= next || block.last > config_.num_layers ||
            !block.module || !block.module->ok())
            throw std::invalid_argument(
                "exaone4 engine blocks must cover the decoder layers consecutively");
        next = block.last;
    }
    if (next != config_.num_layers)
        throw std::invalid_argument("exaone4 engine blocks omit decoder layers");
}

TextResult Pipeline::generate(const std::string& prompt, const TextGenerationConfig& request) {
    if (request.top_k != 1 || request.repetition_penalty != 1.0F || request.use_chat_template ||
        request.stop_on_boxed_answer || !request.system_prompt.empty() ||
        !request.lora_adapter_id.empty() || request.source_language_token_id >= 0 ||
        request.forced_bos_token_id >= 0 ||
        (request.text_generation_mode != "auto" && request.text_generation_mode != "raw"))
        throw internal::ConfigError("exaone4 supports raw greedy generation");
    const auto limit =
        request.max_new_tokens > 0 ? request.max_new_tokens : default_max_new_tokens();
    const auto capacity = config_.max_sequence_length;
    if (limit >= capacity)
        throw internal::ConfigError("exaone4 request exceeds the bundle cache capacity");
    auto ids = tokenizer_->encode(prompt);
    if (ids.empty())
        ids.push_back(config_.bos_token_id);
    if (ids.size() > static_cast<std::size_t>(capacity - limit))
        throw internal::ConfigError("exaone4 request exceeds the bundle cache capacity");
    if (std::any_of(ids.begin(), ids.end(),
                    [this](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("exaone4 tokenizer emitted invalid token IDs");
    const auto eos = request.eos_token_id >= 0 ? request.eos_token_id : config_.eos_token_id;
    if (eos >= config_.vocab_size)
        throw internal::ConfigError("exaone4 invalid EOS override");
    const auto width = config_.kv_width;
    const auto count = static_cast<std::size_t>(capacity) * width;
    std::vector<std::vector<float>> keys(config_.num_layers, std::vector<float>(count));
    std::vector<std::vector<float>> values(config_.num_layers, std::vector<float>(count));
    std::int32_t position = 0;
    auto step = [&](std::int32_t token) {
        const auto embedded =
            embedding_->forward({{"input_ids", tensor(&token, {1}, DType::kInt32)}});
        auto hidden = copy(embedded, "hidden", {1, config_.hidden_size});
        for (const auto& block : blocks_) {
            TensorMap inputs{{"hidden", tensor(hidden.data(), {1, config_.hidden_size})},
                             {"position", tensor(&position, {1}, DType::kInt32)}};
            for (std::int32_t layer = block.first; layer < block.last; ++layer) {
                inputs["past_k_" + std::to_string(layer)] =
                    tensor(keys[layer].data(), {capacity, width});
                inputs["past_v_" + std::to_string(layer)] =
                    tensor(values[layer].data(), {capacity, width});
            }
            const auto output = block.module->forward(inputs);
            hidden = copy(output, "next_hidden", {1, config_.hidden_size});
            for (std::int32_t layer = block.first; layer < block.last; ++layer) {
                keys[layer] = copy(output, "present_k_" + std::to_string(layer), {capacity, width});
                values[layer] =
                    copy(output, "present_v_" + std::to_string(layer), {capacity, width});
            }
        }
        ++position;
        return copy(head_->forward({{"hidden", tensor(hidden.data(), {1, config_.hidden_size})}}),
                    "logits", {1, config_.vocab_size});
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

} // namespace trtmc::exaone4
