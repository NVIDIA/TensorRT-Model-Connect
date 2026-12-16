/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/hyperclovax/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace trtmc::hyperclovax {
namespace {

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
    {"temperature", ConfigKind::F64, 1.0,
     "Nonnegative temperature. Greedy decoding selects argmax."},
    {"top_p", ConfigKind::F64, 1.0, "Nucleus cutoff in [0,1]. Greedy decoding selects argmax."},
    {"min_p", ConfigKind::F64, 0.0, "Probability cutoff in [0,1]. Greedy decoding selects argmax."},
    {"seed", ConfigKind::I64, std::int64_t{-1},
     "Signed 32-bit seed; greedy decoding does not sample."},
};

constexpr std::size_t kMaxTaskTextBytes = 64 * 1024;

std::int64_t checked_stop(std::int64_t value, std::int32_t vocabulary_size) {
    if (value < INT32_MIN || value >= vocabulary_size)
        throw internal::ConfigError("hyperclovax invalid EOS override");
    return value;
}

void check_decoder(const ITrtModule& decoder, const Config& config) {
    const auto capacity = static_cast<std::size_t>(config.max_sequence_length);
    const auto width = static_cast<std::size_t>(config.kv_width);
    const auto layers = static_cast<std::size_t>(config.num_layers);
    const auto maximum = std::vector<float>().max_size();
    if (width > maximum / capacity || layers > maximum / (capacity * width) / 2)
        throw std::runtime_error("hyperclovax KV geometry exceeds host storage");
    if (layers > decoder.input_info().size() / 2 || layers > decoder.output_info().size() / 2)
        throw std::runtime_error("hyperclovax decoder layer count disagrees with runtime.json");

    auto require = [&](const std::string& name, bool input, DType dtype,
                       const std::vector<std::int64_t>& shape) {
        if (!(input ? decoder.has_input(name) : decoder.has_output(name)) ||
            decoder.tensor_dtype(name) != dtype || decoder.tensor_shape(name) != shape ||
            (input && decoder.input_is_dynamic(name)))
            throw std::runtime_error("hyperclovax incompatible decoder tensor: " + name);
    };
    require("input_ids", true, DType::kInt32, {1});
    require("position", true, DType::kInt32, {1});
    require("logits", false, DType::kFloat32, {1, config.vocab_size});
    const std::vector<std::int64_t> shape{config.max_sequence_length, config.kv_width};
    for (std::int32_t layer = 0; layer < config.num_layers; ++layer) {
        for (const char* side : {"k", "v"}) {
            const auto suffix = std::string(side) + "_" + std::to_string(layer);
            require("past_" + suffix, true, DType::kFloat32, shape);
            require("present_" + suffix, false, DType::kFloat32, shape);
        }
    }
    if (decoder.has_input("past_k_" + std::to_string(config.num_layers)) ||
        decoder.has_input("past_v_" + std::to_string(config.num_layers)))
        throw std::runtime_error("hyperclovax decoder layer count disagrees with runtime.json");
}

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
        throw std::runtime_error("hyperclovax invalid engine output: " + name);
    std::vector<float> result(found->second.numel());
    std::memcpy(result.data(), found->second.data, result.size() * sizeof(float));
    if (!std::all_of(result.begin(), result.end(),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("hyperclovax nonfinite engine output: " + name);
    return result;
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
                   Config config)
    : decoder_(std::move(decoder)), tokenizer_(std::move(tokenizer)), config_(config) {
    if (!decoder_ || !decoder_->ok() || !tokenizer_ || config_.vocab_size <= 0 ||
        config_.num_layers <= 0 || config_.kv_width <= 0 || config_.max_sequence_length <= 0 ||
        config_.bos_token_id < 0 || config_.bos_token_id >= config_.vocab_size ||
        config_.eos_token_id < 0 || config_.eos_token_id >= config_.vocab_size ||
        config_.stop_token_ids.empty() ||
        std::any_of(
            config_.stop_token_ids.begin(), config_.stop_token_ids.end(),
            [this](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("hyperclovax invalid decoder or cache geometry");
    check_decoder(*decoder_, config_);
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
        internal::config_get<bool>(config, fields, "use_chat_template") != false)
        throw internal::ConfigError("hyperclovax supports raw greedy generation");
    const auto seed = internal::config_get<std::int64_t>(config, fields, "seed").value();
    if (seed < INT32_MIN || seed > INT32_MAX)
        throw internal::ConfigError("hyperclovax seed must fit signed int32");
    const auto temperature = *internal::config_get<double>(config, fields, "temperature");
    const auto top_p = *internal::config_get<double>(config, fields, "top_p");
    const auto min_p = *internal::config_get<double>(config, fields, "min_p");
    if (!std::isfinite(temperature) || temperature < 0 || !(top_p >= 0 && top_p <= 1) ||
        !(min_p >= 0 && min_p <= 1))
        throw internal::ConfigError(
            "hyperclovax requires nonnegative temperature and probability cutoffs in [0,1]");
    const auto supplied =
        internal::config_get<std::int64_t>(config, fields, "max_new_tokens").value();
    const auto limit = supplied > 0 ? supplied : kDefaultLimit;
    const auto capacity = config_.max_sequence_length;
    if (supplied < std::numeric_limits<std::int32_t>::min() || limit > capacity)
        throw internal::ConfigError("hyperclovax request exceeds the bundle cache capacity");
    const auto stop = checked_stop(
        internal::config_get<std::int64_t>(config, fields, "eos_token_id").value_or(-1),
        config_.vocab_size);
    const auto max_prefix = static_cast<std::size_t>(capacity - limit);
    std::vector<std::int32_t> ids;
    if (const auto* text = std::get_if<std::string_view>(&request.prefix)) {
        if (text->size() > kMaxTaskTextBytes)
            throw internal::ConfigError("hyperclovax raw Task prefix exceeds 64 KiB");
        if (!text->empty() && !text->data())
            throw std::invalid_argument("hyperclovax raw Task prefix has no storage");
        ids = tokenizer_->encode(text->empty() ? std::string{} : std::string(*text));
    } else {
        const auto tokens = std::get<Span<const std::int32_t>>(request.prefix);
        if (!tokens.empty() &&
            (!tokens.data() ||
             reinterpret_cast<std::uintptr_t>(tokens.data()) % alignof(std::int32_t) != 0))
            throw std::invalid_argument("hyperclovax token prefix has no storage");
        if (tokens.size() > max_prefix)
            throw internal::ConfigError("hyperclovax request exceeds the bundle cache capacity");
        if (!tokens.empty())
            ids.assign(tokens.begin(), tokens.end());
    }
    return decode(std::move(ids), static_cast<std::int32_t>(limit), stop);
}

std::int32_t Pipeline::default_max_new_tokens() const {
    return kDefaultLimit;
}

TextResult Pipeline::generate(const std::string& prompt, const TextGenerationConfig& request) {
    if (request.top_k != 1 || request.repetition_penalty != 1.0F || request.use_chat_template ||
        !request.system_prompt.empty() || !request.lora_adapter_id.empty() ||
        request.source_language_token_id >= 0 || request.forced_bos_token_id >= 0 ||
        (request.text_generation_mode != "auto" && request.text_generation_mode != "raw"))
        throw std::invalid_argument("hyperclovax supports raw greedy generation");
    const auto limit =
        request.max_new_tokens > 0 ? request.max_new_tokens : default_max_new_tokens();
    const auto stop = checked_stop(request.eos_token_id, config_.vocab_size);
    return decode(tokenizer_->encode(prompt), limit, stop);
}

TextResult Pipeline::decode(std::vector<std::int32_t> ids, std::int32_t limit, std::int64_t stop) {
    const std::lock_guard<std::mutex> lock(execution_);
    if (ids.empty())
        ids.push_back(config_.bos_token_id);
    const auto capacity = config_.max_sequence_length;
    if (limit > capacity || ids.size() > static_cast<std::size_t>(capacity - limit))
        throw internal::ConfigError("hyperclovax request exceeds the bundle cache capacity");
    if (std::any_of(ids.begin(), ids.end(),
                    [this](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("hyperclovax input token ID is outside the vocabulary");
    const auto width = config_.kv_width;
    const auto count = static_cast<std::size_t>(capacity) * width;
    std::vector<std::vector<float>> keys(config_.num_layers, std::vector<float>(count));
    std::vector<std::vector<float>> values(config_.num_layers, std::vector<float>(count));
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
        if (stop >= 0 ? next == stop
                      : std::find(config_.stop_token_ids.begin(), config_.stop_token_ids.end(),
                                  next) != config_.stop_token_ids.end())
            break;
        if (index + 1 < limit)
            logits = step(next);
    }
    result.text = tokenizer_->decode(result.token_ids);
    return result;
}

} // namespace trtmc::hyperclovax
