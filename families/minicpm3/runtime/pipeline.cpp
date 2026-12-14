/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/minicpm3/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace trtmc::minicpm3 {
namespace {
constexpr std::size_t kMaxRawPrefixBytes = 256 * 1024;

using internal::ConfigKind;
constexpr std::int64_t kDefaultLimit = 16;
const internal::ConfigField fields[] = {
    {"max_new_tokens", ConfigKind::I64, kDefaultLimit,
     "Maximum generated tokens; nonpositive selects 16."},
    {"eos_token_id", ConfigKind::I64, std::nullopt,
     "Single stop token. Omitted or negative selects all bundle EOS tokens."},
    {"generation_mode", ConfigKind::String, std::string_view{"auto"}, "Raw decoding: auto or raw."},
    {"top_k", ConfigKind::I64, std::int64_t{1}, "Greedy decoding requires 1."},
    {"repetition_penalty", ConfigKind::F64, 1.0,
     "Raw decoding requires a neutral repetition penalty."},
    {"use_chat_template", ConfigKind::Bool, false, "Raw input requires false."},
    {"stop_on_boxed_answer", ConfigKind::Bool, false, "Raw greedy decoding requires false."},
    {"temperature", ConfigKind::F64, 1.0,
     "Nonnegative temperature. Greedy decoding selects argmax."},
    {"top_p", ConfigKind::F64, 1.0, "Nucleus cutoff in [0,1]. Greedy decoding selects argmax."},
    {"min_p", ConfigKind::F64, 0.0, "Probability cutoff in [0,1]. Greedy decoding selects argmax."},
    {"seed", ConfigKind::I64, std::int64_t{-1},
     "Signed 32-bit seed; greedy decoding does not sample."},
};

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
        throw std::runtime_error("minicpm3 invalid engine output: " + name);
    const auto* start = static_cast<const float*>(found->second.data);
    std::vector<float> result(start, start + found->second.numel());
    if (!std::all_of(result.begin(), result.end(),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("minicpm3 nonfinite engine output: " + name);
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
        throw std::invalid_argument("minicpm3 invalid decoder or cache geometry");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextContinuation>(*this, fields)};
}

TextResult Pipeline::run(const internal::TextContinuationRequest& request,
                         internal::ConfigView config) {
    internal::validate_config(fields, config);
    const auto mode =
        internal::config_get<std::string_view>(config, fields, "generation_mode").value();
    if ((mode != "auto" && mode != "raw") ||
        internal::config_get<std::int64_t>(config, fields, "top_k") != 1 ||
        internal::config_get<double>(config, fields, "repetition_penalty") != 1.0 ||
        internal::config_get<bool>(config, fields, "use_chat_template") != false ||
        internal::config_get<bool>(config, fields, "stop_on_boxed_answer") != false)
        throw internal::ConfigError("minicpm3 supports raw greedy generation");
    const auto seed = internal::config_get<std::int64_t>(config, fields, "seed").value();
    if (seed < INT32_MIN || seed > INT32_MAX)
        throw internal::ConfigError("minicpm3 seed must fit signed int32");
    const auto temperature = *internal::config_get<double>(config, fields, "temperature");
    const auto top_p = *internal::config_get<double>(config, fields, "top_p");
    const auto min_p = *internal::config_get<double>(config, fields, "min_p");
    if (!std::isfinite(temperature) || temperature < 0 || !(top_p >= 0 && top_p <= 1) ||
        !(min_p >= 0 && min_p <= 1))
        throw internal::ConfigError(
            "minicpm3 requires nonnegative temperature and probability cutoffs in [0,1]");
    const auto supplied =
        internal::config_get<std::int64_t>(config, fields, "max_new_tokens").value();
    const auto limit = supplied > 0 ? supplied : kDefaultLimit;
    const auto capacity = config_.max_sequence_length;
    if (supplied < std::numeric_limits<std::int32_t>::min() || limit > capacity)
        throw internal::ConfigError("minicpm3 request exceeds the bundle cache capacity");
    const auto max_prefix = static_cast<std::size_t>(capacity - limit);
    std::vector<std::int32_t> ids;
    if (const auto* text = std::get_if<std::string_view>(&request.prefix)) {
        if (text->size() > kMaxRawPrefixBytes)
            throw std::invalid_argument("minicpm3 raw prefix exceeds 256 KiB");
        ids = tokenizer_->encode(std::string(*text));
    } else {
        const auto tokens = std::get<Span<const std::int32_t>>(request.prefix);
        if (!tokens.empty() && (!tokens.data() || reinterpret_cast<std::uintptr_t>(tokens.data()) %
                                                      alignof(std::int32_t)))
            throw std::invalid_argument("minicpm3 token prefix requires aligned int32 storage");
        if (tokens.size() > max_prefix)
            throw internal::ConfigError("minicpm3 request exceeds the bundle cache capacity");
        if (!tokens.empty())
            ids.assign(tokens.begin(), tokens.end());
    }
    if (ids.empty())
        ids.push_back(config_.bos_token_id);
    if (ids.size() > max_prefix)
        throw internal::ConfigError("minicpm3 request exceeds the bundle cache capacity");
    if (std::any_of(ids.begin(), ids.end(),
                    [this](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("minicpm3 input token ID is outside the vocabulary");
    const auto stop =
        internal::config_get<std::int64_t>(config, fields, "eos_token_id").value_or(-1);
    if (stop < INT32_MIN || stop >= config_.vocab_size)
        throw internal::ConfigError("minicpm3 invalid EOS override");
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
        const auto& eos = config_.eos_token_ids;
        if (stop >= 0 ? next == stop : std::find(eos.begin(), eos.end(), next) != eos.end())
            break;
        if (index + 1 < limit)
            logits = step(next);
    }
    result.text = tokenizer_->decode(result.token_ids);
    return result;
}

} // namespace trtmc::minicpm3
