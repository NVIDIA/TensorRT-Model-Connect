/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ernie4_5/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::ernie4_5 {
namespace {
constexpr std::size_t kMaxRawPrefixBytes = 256 * 1024;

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
        throw std::runtime_error("ernie4_5 invalid engine output: " + name);
    const auto* start = static_cast<const float*>(found->second.data);
    std::vector<float> result(start, start + found->second.numel());
    if (!std::all_of(result.begin(), result.end(),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("ernie4_5 nonfinite engine output: " + name);
    return result;
}

Span<const internal::ConfigField> config_fields() {
    using namespace internal;
    static const ConfigField fields[] = {
        {"max_new_tokens", ConfigKind::I64, ConfigValue{std::int64_t{16}},
         "Maximum generated tokens; nonpositive selects the default of 16"},
        {"eos_token_id", ConfigKind::I64, std::nullopt,
         "Stop after emitting this token; omitted or negative uses checkpoint EOS"},
        {"top_k", ConfigKind::I64, ConfigValue{std::int64_t{1}}, "Greedy decoding requires 1"},
        {"repetition_penalty", ConfigKind::F64, ConfigValue{1.0},
         "Only the neutral value 1 is supported"},
        {"generation_mode", ConfigKind::String, ConfigValue{std::string_view{"auto"}},
         "Both auto and raw select greedy causal continuation"},
        {"use_chat_template", ConfigKind::Bool, ConfigValue{false},
         "This base checkpoint only accepts raw prompts"},
        {"temperature", ConfigKind::F64, ConfigValue{1.0},
         "Nonnegative temperature; greedy argmax is deterministic"},
        {"top_p", ConfigKind::F64, ConfigValue{1.0},
         "Nucleus cutoff in [0,1]; top_k=1 fixes the token"},
        {"min_p", ConfigKind::F64, ConfigValue{0.0},
         "Probability cutoff in [0,1]; top_k=1 fixes the token"},
        {"seed", ConfigKind::I64, ConfigValue{std::int64_t{-1}},
         "Signed 32-bit seed; greedy decoding does not sample"},
    };
    return fields;
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
                   Config config)
    : decoder_(std::move(decoder)), tokenizer_(std::move(tokenizer)), config_(config) {
    if (!decoder_ || !decoder_->ok() || !tokenizer_ || config_.vocab_size <= 0 ||
        config_.num_layers <= 0 || config_.kv_width <= 0 || config_.max_sequence_length <= 0 ||
        config_.bos_token_id < 0 || config_.bos_token_id >= config_.vocab_size ||
        config_.eos_token_id < 0 || config_.eos_token_id >= config_.vocab_size)
        throw std::invalid_argument("ernie4_5 invalid decoder or cache geometry");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextContinuation>(*this, config_fields())};
}

TextResult Pipeline::run(const internal::TextContinuationRequest& request,
                         internal::ConfigView options) {
    using namespace internal;
    const auto fields = config_fields();
    validate_config(fields, options);
    const auto mode = config_get<std::string_view>(options, fields, "generation_mode").value();
    if ((mode != "auto" && mode != "raw") ||
        config_get<bool>(options, fields, "use_chat_template").value() ||
        config_get<std::int64_t>(options, fields, "top_k").value() != 1 ||
        config_get<double>(options, fields, "repetition_penalty").value() != 1.0)
        throw ConfigError("ernie4_5 supports only raw greedy decoding");
    const auto seed = config_get<std::int64_t>(options, fields, "seed").value();
    if (seed < INT32_MIN || seed > INT32_MAX)
        throw ConfigError("ernie4_5 seed must fit signed int32");
    const auto temperature = config_get<double>(options, fields, "temperature").value();
    const auto top_p = config_get<double>(options, fields, "top_p").value();
    const auto min_p = config_get<double>(options, fields, "min_p").value();
    if (!std::isfinite(temperature) || temperature < 0.0 || !(top_p >= 0.0 && top_p <= 1.0) ||
        !(min_p >= 0.0 && min_p <= 1.0))
        throw ConfigError("ernie4_5 requires finite nonnegative temperature and cutoffs in [0,1]");

    const auto requested = config_get<std::int64_t>(options, fields, "max_new_tokens").value();
    if (requested < INT32_MIN || requested > INT32_MAX)
        throw ConfigError("ernie4_5 max_new_tokens must fit signed int32");
    const auto limit = requested > 0 ? requested : 16;
    const auto capacity = config_.max_sequence_length;
    if (limit > capacity)
        throw std::invalid_argument("ernie4_5 request exceeds the bundle cache capacity");
    const auto available = static_cast<std::size_t>(capacity - limit);
    std::vector<std::int32_t> ids;
    if (const auto* text = std::get_if<std::string_view>(&request.prefix)) {
        if (text->size() > kMaxRawPrefixBytes)
            throw std::invalid_argument("ernie4_5 raw prefix exceeds 256 KiB");
        ids = tokenizer_->encode(std::string(*text));
    } else {
        const auto tokens = std::get<Span<const std::int32_t>>(request.prefix);
        if (tokens.size() > available ||
            (!tokens.empty() &&
             (!tokens.data() ||
              reinterpret_cast<std::uintptr_t>(tokens.data()) % alignof(std::int32_t) != 0)))
            throw std::invalid_argument("ernie4_5 invalid token prefix or cache capacity");
        if (!tokens.empty())
            ids.assign(tokens.begin(), tokens.end());
    }
    if (ids.empty())
        ids.push_back(config_.bos_token_id);
    if (ids.size() > available)
        throw std::invalid_argument("ernie4_5 request exceeds the bundle cache capacity");
    if (std::any_of(ids.begin(), ids.end(),
                    [this](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("ernie4_5 token ID is outside the vocabulary");
    const auto override_eos =
        config_get<std::int64_t>(options, fields, "eos_token_id").value_or(-1);
    if (override_eos < INT32_MIN || override_eos >= config_.vocab_size)
        throw ConfigError("ernie4_5 invalid EOS override");
    const auto eos = override_eos >= 0 ? override_eos : config_.eos_token_id;
    const auto width = config_.kv_width;
    const auto count = static_cast<std::size_t>(capacity) * width;
    std::vector<std::vector<float>> keys(config_.num_layers, std::vector<float>(count));
    std::vector<std::vector<float>> values(config_.num_layers, std::vector<float>(count));
    std::int32_t position = 0;
    const std::lock_guard<std::mutex> lock(generation_mutex_);
    auto step = [&](std::int32_t token) {
        TensorMap inputs{
            {"input_ids", tensor(&token, {1}, DType::kInt32)},
            {"position", tensor(&position, {1}, DType::kInt32)},
        };
        for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
            inputs["past_k_" + std::to_string(layer)] =
                tensor(keys[layer].data(), {capacity, width});
            inputs["past_v_" + std::to_string(layer)] =
                tensor(values[layer].data(), {capacity, width});
        }
        const auto outputs = decoder_->forward(inputs);
        for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
            keys[layer] =
                copy_output(outputs, "present_k_" + std::to_string(layer), {capacity, width});
            values[layer] =
                copy_output(outputs, "present_v_" + std::to_string(layer), {capacity, width});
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
        if (next == eos)
            break;
        if (index + 1 < limit)
            logits = step(next);
    }
    result.text = tokenizer_->decode(result.token_ids);
    return result;
}

} // namespace trtmc::ernie4_5
