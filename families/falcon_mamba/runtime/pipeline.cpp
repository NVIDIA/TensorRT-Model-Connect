/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/falcon_mamba/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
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
    using internal::ConfigKind;
    fields_ = {
        {"max_new_tokens", ConfigKind::I64,
         std::int64_t{std::min(16, config_.max_sequence_length - 1)}, "Maximum generated tokens"},
        {"eos_token_id", ConfigKind::I64, std::int64_t{-1},
         "EOS override, or -1 for the bundle EOS"},
        {"generation_mode", ConfigKind::String, std::string_view{"auto"},
         "Raw text continuation (auto or raw)"},
        {"seed", ConfigKind::I64, std::int64_t{-1}, "Greedy decoding is independent of the seed"},
        {"top_k", ConfigKind::I64, std::int64_t{1}, "Requires greedy top-k 1"},
        {"temperature", ConfigKind::F64, 1.0, "Greedy temperature: 0 or 1"},
        {"top_p", ConfigKind::F64, 1.0, "Requires top-p 1"},
        {"min_p", ConfigKind::F64, 0.0, "Requires min-p 0"},
        {"use_chat_template", ConfigKind::Bool, false, "Requires a raw prefix"},
        {"repetition_penalty", ConfigKind::F64, 1.0, "Requires the neutral repetition penalty"},
    };
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextContinuation>(*this, {fields_.data(), fields_.size()})};
}

TextResult Pipeline::run(const internal::TextContinuationRequest& request,
                         internal::ConfigView options) {
    const std::lock_guard<std::mutex> lock(generation_mutex_);
    if (!decoder_->ok())
        throw std::runtime_error(
            "falcon_mamba decoder is unusable; reload the task before retrying");
    const Span<const internal::ConfigField> fields{fields_.data(), fields_.size()};
    internal::validate_config(fields, options);
    const auto mode = *internal::config_get<std::string_view>(options, fields, "generation_mode");
    const auto temperature = *internal::config_get<double>(options, fields, "temperature");
    if ((mode != "raw" && mode != "auto") || (temperature != 0.0 && temperature != 1.0) ||
        *internal::config_get<double>(options, fields, "top_p") != 1.0 ||
        *internal::config_get<double>(options, fields, "min_p") != 0.0 ||
        *internal::config_get<bool>(options, fields, "use_chat_template") ||
        *internal::config_get<std::int64_t>(options, fields, "top_k") != 1 ||
        *internal::config_get<double>(options, fields, "repetition_penalty") != 1.0)
        throw internal::ConfigError("falcon_mamba supports raw greedy generation");
    const auto seed = *internal::config_get<std::int64_t>(options, fields, "seed");
    if (seed < std::numeric_limits<std::int32_t>::min() ||
        seed > std::numeric_limits<std::int32_t>::max())
        throw internal::ConfigError("falcon_mamba seed must fit a signed 32-bit integer");
    const auto requested = *internal::config_get<std::int64_t>(options, fields, "max_new_tokens");
    if (requested < std::numeric_limits<std::int32_t>::min() ||
        requested > std::numeric_limits<std::int32_t>::max())
        throw internal::ConfigError("falcon_mamba max_new_tokens must fit a signed 32-bit integer");
    const auto limit = requested > 0 ? static_cast<std::int32_t>(requested)
                                     : std::min(16, config_.max_sequence_length - 1);
    const auto override_id = *internal::config_get<std::int64_t>(options, fields, "eos_token_id");
    if (limit < 1 || limit >= config_.max_sequence_length)
        throw internal::ConfigError("falcon_mamba generation limit is outside the bundle capacity");
    if (override_id < -1 || override_id >= config_.vocab_size)
        throw internal::ConfigError("falcon_mamba invalid EOS override");
    const auto eos = override_id < 0 ? config_.eos_token_id : override_id;
    const auto capacity = static_cast<std::size_t>(config_.max_sequence_length - limit);
    std::vector<std::int32_t> ids;
    if (const auto* text = std::get_if<std::string_view>(&request.prefix)) {
        constexpr std::size_t kMaximumPromptBytes = 64 * 1024;
        if (!text->empty() && !text->data())
            throw std::invalid_argument("falcon_mamba text storage is missing");
        if (text->size() > kMaximumPromptBytes)
            throw std::invalid_argument("falcon_mamba request exceeds the prompt byte limit");
        ids = tokenizer_->encode(std::string(*text));
    } else {
        const auto span = std::get<Span<const std::int32_t>>(request.prefix);
        if (span.size() > capacity)
            throw std::invalid_argument("falcon_mamba request exceeds bundle sequence capacity");
        if (!span.empty()) {
            if (!span.data() ||
                reinterpret_cast<std::uintptr_t>(span.data()) % alignof(std::int32_t) != 0)
                throw std::invalid_argument("falcon_mamba token IDs require aligned storage");
            ids.assign(span.begin(), span.end());
        }
    }
    if (ids.empty())
        ids.push_back(config_.bos_token_id);
    if (ids.size() > capacity)
        throw std::invalid_argument("falcon_mamba request exceeds bundle sequence capacity");
    if (std::any_of(ids.begin(), ids.end(),
                    [this](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("falcon_mamba token ID is outside the vocabulary");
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
