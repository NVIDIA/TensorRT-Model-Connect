/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/falcon_h1/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace trtmc::falcon_h1 {
namespace {
Tensor tensor(void* data, std::vector<std::int64_t> shape, DType dtype = DType::kFloat32) {
    Tensor value;
    value.data = data;
    value.shape = std::move(shape);
    value.dtype = dtype;
    return value;
}

std::size_t elements(const std::vector<std::int64_t>& shape) {
    std::size_t count = 1;
    if (shape.size() != 2)
        throw std::invalid_argument("falcon_h1 state must have two dimensions");
    for (const auto dimension : shape) {
        if (dimension <= 0 ||
            static_cast<std::uint64_t>(dimension) > std::numeric_limits<std::size_t>::max() / count)
            throw std::invalid_argument("falcon_h1 invalid state shape");
        count *= static_cast<std::size_t>(dimension);
    }
    return count;
}

std::vector<float> copy_output(const TensorMap& outputs, const std::string& name,
                               const std::vector<std::int64_t>& shape) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || found->second.dtype != DType::kFloat32 ||
        found->second.shape != shape || !found->second.data)
        throw std::runtime_error("falcon_h1 invalid engine output: " + name);
    const auto* data = static_cast<const float*>(found->second.data);
    std::vector<float> result(data, data + found->second.numel());
    if (!std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("falcon_h1 nonfinite engine output: " + name);
    return result;
}
} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
                   Config config)
    : decoder_(std::move(decoder)), tokenizer_(std::move(tokenizer)), config_(std::move(config)) {
    if (!decoder_ || !decoder_->ok() || !tokenizer_ || config_.vocab_size <= 0 ||
        config_.max_sequence_length <= 0 || config_.states.empty() || config_.bos_token_id < 0 ||
        config_.bos_token_id >= config_.vocab_size || config_.eos_token_ids.empty() ||
        std::any_of(
            config_.eos_token_ids.begin(), config_.eos_token_ids.end(),
            [this](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("falcon_h1 invalid decoder or state configuration");
    std::set<std::string> names;
    for (const auto& state : config_.states) {
        elements(state.shape);
        if (state.input.rfind("past_", 0) != 0 || state.output.rfind("present_", 0) != 0 ||
            !names.insert(state.input).second || !names.insert(state.output).second)
            throw std::invalid_argument("falcon_h1 invalid state binding names");
    }
}

TextResult Pipeline::generate(const std::string& prompt, const TextGenerationConfig& request) {
    if (request.top_k != 1 || request.repetition_penalty != 1.0F || request.use_chat_template ||
        !request.system_prompt.empty() || !request.lora_adapter_id.empty() ||
        request.source_language_token_id >= 0 || request.forced_bos_token_id >= 0 ||
        (request.text_generation_mode != "auto" && request.text_generation_mode != "raw"))
        throw std::invalid_argument("falcon_h1 supports raw greedy generation");
    const auto limit =
        request.max_new_tokens > 0 ? request.max_new_tokens : default_max_new_tokens();
    auto ids = tokenizer_->encode(prompt);
    if (ids.empty())
        ids.push_back(config_.bos_token_id);
    const auto capacity = config_.max_sequence_length;
    if (limit > capacity || ids.size() > static_cast<std::size_t>(capacity - limit))
        throw std::invalid_argument("falcon_h1 request exceeds the bundle sequence capacity");
    if (std::any_of(ids.begin(), ids.end(),
                    [this](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("falcon_h1 tokenizer emitted invalid IDs");
    if (request.eos_token_id >= config_.vocab_size)
        throw std::invalid_argument("falcon_h1 invalid EOS override");
    std::vector<std::vector<float>> states;
    for (const auto& spec : config_.states)
        states.emplace_back(elements(spec.shape), 0.0F);
    std::int32_t position = 0;
    auto step = [&](std::int32_t token) {
        TensorMap inputs{{"input_ids", tensor(&token, {1}, DType::kInt32)},
                         {"position", tensor(&position, {1}, DType::kInt32)}};
        for (std::size_t i = 0; i < states.size(); ++i)
            inputs[config_.states[i].input] = tensor(states[i].data(), config_.states[i].shape);
        const auto outputs = decoder_->forward(inputs);
        for (std::size_t i = 0; i < states.size(); ++i)
            states[i] = copy_output(outputs, config_.states[i].output, config_.states[i].shape);
        ++position;
        return copy_output(outputs, "logits", {1, config_.vocab_size});
    };
    std::vector<float> logits;
    for (const auto id : ids)
        logits = step(id);
    TextResult result;
    for (std::int32_t i = 0; i < limit; ++i) {
        const auto next = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                                    logits.begin());
        result.token_ids.push_back(next);
        if (request.eos_token_id >= 0
                ? next == request.eos_token_id
                : std::find(config_.eos_token_ids.begin(), config_.eos_token_ids.end(), next) !=
                      config_.eos_token_ids.end())
            break;
        if (i + 1 < limit)
            logits = step(next);
    }
    result.text = tokenizer_->decode(result.token_ids);
    return result;
}

} // namespace trtmc::falcon_h1
