/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/falcon_h1/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>

namespace trtmc::falcon_h1 {
namespace {
constexpr std::size_t kMaxRawPrefixBytes = 256 * 1024;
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
Span<const internal::ConfigField> continuation_fields() {
    using internal::ConfigKind;
    static const std::vector<internal::ConfigField> fields = {
        {"max_new_tokens", ConfigKind::I64, std::int64_t{16}, "Maximum generated tokens"},
        {"eos_token_id", ConfigKind::I64, std::int64_t{-1}, "Negative selects the bundle EOS IDs"},
        {"generation_mode", ConfigKind::String, std::string_view{"auto"},
         "Raw text continuation (auto or raw)"},
        {"seed", ConfigKind::I64, std::int64_t{-1}, "Greedy decoding is independent of the seed"},
        {"top_k", ConfigKind::I64, std::int64_t{1}, "Requires greedy top-k 1"},
        {"temperature", ConfigKind::F64, 1.0, "Nonnegative temperature. Decoding remains greedy."},
        {"top_p", ConfigKind::F64, 1.0, "Nucleus cutoff in [0,1]. Decoding remains greedy."},
        {"min_p", ConfigKind::F64, 0.0, "Probability cutoff in [0,1]. Decoding remains greedy."},
        {"use_chat_template", ConfigKind::Bool, false, "Requires a raw prefix"},
        {"repetition_penalty", ConfigKind::F64, 1.0, "Requires the neutral repetition penalty"},
    };
    return {fields.data(), fields.size()};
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

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextContinuation>(*this, continuation_fields())};
}

TextResult Pipeline::run(const internal::TextContinuationRequest& request,
                         internal::ConfigView options) {
    if (!decoder_->ok())
        throw std::runtime_error("falcon_h1 decoder is unusable; reload the task before retrying");
    const auto fields = continuation_fields();
    internal::validate_config(fields, options);
    const auto mode = *internal::config_get<std::string_view>(options, fields, "generation_mode");
    const auto temperature = *internal::config_get<double>(options, fields, "temperature");
    const auto top_p = *internal::config_get<double>(options, fields, "top_p");
    const auto min_p = *internal::config_get<double>(options, fields, "min_p");
    if (!std::isfinite(temperature) || temperature < 0.0 || !(top_p >= 0.0 && top_p <= 1.0) ||
        !(min_p >= 0.0 && min_p <= 1.0))
        throw internal::ConfigError("falcon_h1 invalid temperature or probability cutoff");
    if ((mode != "raw" && mode != "auto") ||
        *internal::config_get<bool>(options, fields, "use_chat_template") ||
        *internal::config_get<std::int64_t>(options, fields, "top_k") != 1 ||
        *internal::config_get<double>(options, fields, "repetition_penalty") != 1.0)
        throw internal::ConfigError("falcon_h1 supports raw greedy generation");
    const auto seed = *internal::config_get<std::int64_t>(options, fields, "seed");
    if (seed < std::numeric_limits<std::int32_t>::min() ||
        seed > std::numeric_limits<std::int32_t>::max())
        throw internal::ConfigError("falcon_h1 seed must fit a signed 32-bit integer");
    const auto requested = *internal::config_get<std::int64_t>(options, fields, "max_new_tokens");
    if (requested < std::numeric_limits<std::int32_t>::min() ||
        requested > std::numeric_limits<std::int32_t>::max())
        throw internal::ConfigError("falcon_h1 max_new_tokens must fit a signed 32-bit integer");
    const auto limit = requested > 0 ? static_cast<std::int32_t>(requested) : 16;
    const auto override_id = *internal::config_get<std::int64_t>(options, fields, "eos_token_id");
    if (limit < 1 || limit >= config_.max_sequence_length)
        throw internal::ConfigError("falcon_h1 generation limit is outside the bundle capacity");
    if (override_id < INT32_MIN || override_id >= config_.vocab_size)
        throw internal::ConfigError("falcon_h1 invalid EOS override");
    const auto capacity = static_cast<std::size_t>(config_.max_sequence_length - limit);
    std::vector<std::int32_t> ids;
    if (const auto* text = std::get_if<std::string_view>(&request.prefix)) {
        if (text->size() > kMaxRawPrefixBytes)
            throw std::invalid_argument("falcon_h1 raw prefix exceeds 256 KiB");
        if (!text->empty() && !text->data())
            throw std::invalid_argument("falcon_h1 text storage is missing");
        ids = tokenizer_->encode(std::string(*text));
    } else {
        const auto span = std::get<Span<const std::int32_t>>(request.prefix);
        if (span.size() > capacity)
            throw std::invalid_argument("falcon_h1 request exceeds bundle sequence capacity");
        if (!span.empty()) {
            if (!span.data() ||
                reinterpret_cast<std::uintptr_t>(span.data()) % alignof(std::int32_t) != 0)
                throw std::invalid_argument("falcon_h1 token IDs require aligned storage");
            ids.assign(span.begin(), span.end());
        }
    }
    if (ids.empty())
        ids.push_back(config_.bos_token_id);
    if (ids.size() > capacity)
        throw std::invalid_argument("falcon_h1 request exceeds bundle sequence capacity");
    if (std::any_of(ids.begin(), ids.end(),
                    [this](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("falcon_h1 token ID is outside the vocabulary");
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
        if (override_id >= 0 ? next == override_id
                             : std::find(config_.eos_token_ids.begin(), config_.eos_token_ids.end(),
                                         next) != config_.eos_token_ids.end())
            break;
        if (i + 1 < limit)
            logits = step(next);
    }
    result.text = tokenizer_->decode(result.token_ids);
    return result;
}

} // namespace trtmc::falcon_h1
