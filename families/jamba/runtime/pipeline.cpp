/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/jamba/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace trtmc::jamba {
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
        throw std::invalid_argument("jamba state must have two dimensions");
    for (const auto dimension : shape) {
        if (dimension <= 0 ||
            static_cast<std::uint64_t>(dimension) >
                static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) /
                    sizeof(float) / count)
            throw std::invalid_argument("jamba invalid state shape");
        count *= static_cast<std::size_t>(dimension);
    }
    return count;
}

std::vector<float> copy_output(const TensorMap& outputs, const std::string& name,
                               const std::vector<std::int64_t>& shape) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || found->second.dtype != DType::kFloat32 ||
        found->second.shape != shape || !found->second.data)
        throw std::runtime_error("jamba invalid engine output: " + name);
    const auto* data = static_cast<const float*>(found->second.data);
    std::vector<float> result(data, data + found->second.numel());
    if (!std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("jamba nonfinite engine output: " + name);
    return result;
}

// Whitespace normalization can collapse arbitrarily many input bytes to one token.
constexpr std::size_t kMaxRawPrefixBytes = 256 * 1024;

using internal::ConfigKind;

std::int64_t default_budget(std::int32_t capacity) {
    if (capacity < 2)
        throw std::invalid_argument("jamba continuation requires at least two sequence slots");
    return std::min(16, capacity - 1);
}
} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
                   Config config)
    : decoder_(std::move(decoder)), tokenizer_(std::move(tokenizer)), config_(std::move(config)),
      fields_{
          {"max_new_tokens", ConfigKind::I64, default_budget(config_.max_sequence_length),
           "Token budget; nonpositive uses the bundle default"},
          {"eos_token_id", ConfigKind::I64, std::nullopt,
           "Stop token override; omitted or negative uses the checkpoint EOS"},
          {"top_k", ConfigKind::I64, std::int64_t{1}, "Greedy decoding requires 1"},
          {"top_p", ConfigKind::F64, 1.0, "Greedy decoding requires 1"},
          {"min_p", ConfigKind::F64, 0.0, "Greedy decoding requires 0"},
          {"temperature", ConfigKind::F64, 1.0, "Greedy decoding accepts 0 (argmax) or 1"},
          {"seed", ConfigKind::I64, std::int64_t{-1},
           "Signed 32-bit seed accepted for deterministic greedy generation"},
          {"repetition_penalty", ConfigKind::F64, 1.0, "Greedy decoding requires 1"},
          {"generation_mode", ConfigKind::String, std::string_view{"auto"},
           "Raw causal text in auto or raw mode"},
          {"use_chat_template", ConfigKind::Bool, false, "Raw text only; must be false"},
      } {
    if (!decoder_ || !decoder_->ok() || !tokenizer_ || config_.vocab_size <= 0 ||
        config_.states.empty() || config_.bos_token_id < 0 ||
        config_.bos_token_id >= config_.vocab_size || config_.eos_token_id < 0 ||
        config_.eos_token_id >= config_.vocab_size)
        throw std::invalid_argument("jamba invalid decoder or state configuration");
    std::set<std::string> names;
    for (const auto& state : config_.states) {
        elements(state.shape);
        if (state.input.rfind("past_", 0) != 0 || state.output.rfind("present_", 0) != 0 ||
            !names.insert(state.input).second || !names.insert(state.output).second)
            throw std::invalid_argument("jamba invalid state binding names");
    }
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextContinuation>(*this, fields_)};
}

TextResult Pipeline::run(const internal::TextContinuationRequest& request,
                         internal::ConfigView options) {
    using internal::config_get;
    internal::validate_config(fields_, options);
    const auto mode = *config_get<std::string_view>(options, fields_, "generation_mode");
    const auto temperature = *config_get<double>(options, fields_, "temperature");
    const auto seed = *config_get<std::int64_t>(options, fields_, "seed");
    if ((mode != "auto" && mode != "raw") ||
        (seed < std::numeric_limits<std::int32_t>::min() ||
         seed > std::numeric_limits<std::int32_t>::max()) ||
        *config_get<bool>(options, fields_, "use_chat_template") ||
        *config_get<std::int64_t>(options, fields_, "top_k") != 1 ||
        *config_get<double>(options, fields_, "top_p") != 1.0 ||
        *config_get<double>(options, fields_, "min_p") != 0.0 ||
        (temperature != 0.0 && temperature != 1.0) ||
        *config_get<double>(options, fields_, "repetition_penalty") != 1.0)
        throw internal::ConfigError("jamba supports raw greedy generation");

    const auto requested = *config_get<std::int64_t>(options, fields_, "max_new_tokens");
    const auto limit = requested > 0 ? requested : default_budget(config_.max_sequence_length);
    const auto capacity = config_.max_sequence_length;
    if (limit >= capacity)
        throw std::invalid_argument("jamba request exceeds the bundle sequence capacity");
    const auto remaining = static_cast<std::size_t>(capacity - limit);
    std::vector<std::int32_t> ids;
    if (const auto* prompt = std::get_if<std::string_view>(&request.prefix)) {
        if (prompt->size() > kMaxRawPrefixBytes)
            throw std::invalid_argument("jamba raw prefix exceeds 256 KiB");
        ids = tokenizer_->encode(std::string(*prompt));
    } else {
        const auto tokens = std::get<Span<const std::int32_t>>(request.prefix);
        if (tokens.size() > remaining || (!tokens.empty() && !tokens.data()))
            throw std::invalid_argument(
                "jamba token prefix exceeds the bundle capacity or is missing");
        if (!tokens.empty())
            ids.assign(tokens.begin(), tokens.end());
    }
    if (ids.empty())
        ids.push_back(config_.bos_token_id);
    if (ids.size() > remaining)
        throw std::invalid_argument("jamba request exceeds the bundle sequence capacity");
    if (std::any_of(ids.begin(), ids.end(),
                    [this](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("jamba prefix contains a token outside the vocabulary");

    const auto eos_override =
        config_get<std::int64_t>(options, fields_, "eos_token_id").value_or(-1);
    if (eos_override >= config_.vocab_size)
        throw internal::ConfigError("jamba invalid EOS override");
    const auto eos = eos_override >= 0 ? eos_override : config_.eos_token_id;
    const std::lock_guard<std::mutex> lock(mutex_);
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
        if (next == eos)
            break;
        if (i + 1 < limit)
            logits = step(next);
    }
    result.text = tokenizer_->decode(result.token_ids);
    return result;
}

} // namespace trtmc::jamba
