/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/gptj/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace trtmc::gptj {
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
        found->second.shape != shape || !found->second.data ||
        reinterpret_cast<std::uintptr_t>(found->second.data) % alignof(float))
        throw std::runtime_error("gptj invalid engine output: " + name);
    const auto* start = static_cast<const float*>(found->second.data);
    std::vector<float> result(start, start + found->second.numel());
    if (!std::all_of(result.begin(), result.end(),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("gptj nonfinite engine output: " + name);
    return result;
}

constexpr std::size_t kMaximumPromptBytes = 64 * 1024;
using internal::ConfigKind;
const internal::ConfigField fields[] = {
    {"max_new_tokens", ConfigKind::I64, std::int64_t{16},
     "Token budget; nonpositive values select 16."},
    {"eos_token_id", ConfigKind::I64, std::int64_t{-1}, "A negative value selects the bundle EOS."},
    {"generation_mode", ConfigKind::String, std::string_view{"auto"},
     "Raw continuation (auto or raw)."},
    {"use_chat_template", ConfigKind::Bool, false, "Only raw text is accepted."},
    {"top_k", ConfigKind::I64, std::int64_t{1}, "The greedy decoder requires top-k 1."},
    {"top_p", ConfigKind::F64, 1.0, "Compatibility cutoff in [0,1]; top-k 1 always uses argmax."},
    {"min_p", ConfigKind::F64, 0.0, "Compatibility cutoff in [0,1]; top-k 1 always uses argmax."},
    {"temperature", ConfigKind::F64, 1.0,
     "Nonnegative compatibility value; greedy decoding uses the original scores."},
    {"repetition_penalty", ConfigKind::F64, 1.0,
     "The decoder requires a neutral repetition penalty."},
    {"seed", ConfigKind::I64, std::int64_t{-1},
     "Signed 32-bit compatibility seed for deterministic decoding."},
};
std::int32_t integer(internal::ConfigView options, std::string_view key) {
    const auto x = *internal::config_get<std::int64_t>(options, fields, key);
    if (x < INT32_MIN || x > INT32_MAX)
        throw internal::ConfigError("GPT-J integer option exceeds its int32 range");
    return static_cast<std::int32_t>(x);
}
} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
                   Config config)
    : decoder_(std::move(decoder)), tokenizer_(std::move(tokenizer)), config_(config) {
    config_.validate();
    if (!decoder_ || !decoder_->ok() || !tokenizer_)
        throw std::invalid_argument("gptj invalid decoder or tokenizer");
    const auto inputs = decoder_->input_info();
    const auto outputs = decoder_->output_info();
    const auto cache_tensors = static_cast<std::size_t>(config_.num_layers) * 2;
    if (inputs.size() != cache_tensors + 2 || outputs.size() != cache_tensors + 1)
        throw std::invalid_argument("gptj layer count disagrees with the decoder plan");
    const auto check = [](const auto& list, const std::string& name,
                          const std::vector<std::int64_t>& shape, DType type) {
        const auto item =
            std::find_if(list.begin(), list.end(), [&](const auto& t) { return t.name == name; });
        if (item == list.end() || item->dtype != type || item->shape != shape)
            throw std::invalid_argument("gptj runtime metadata disagrees with decoder tensor " +
                                        name);
    };
    check(inputs, "input_ids", {1}, DType::kInt32);
    check(inputs, "position", {1}, DType::kInt32);
    check(outputs, "logits", {1, config_.vocab_size}, DType::kFloat32);
    const std::vector<std::int64_t> shape{config_.max_sequence_length, config_.kv_width};
    for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
        for (const char* kind : {"k_", "v_"}) {
            const auto name = std::string(kind) + std::to_string(layer);
            check(inputs, "past_" + name, shape, DType::kFloat32);
            check(outputs, "present_" + name, shape, DType::kFloat32);
        }
    }
}
void Config::validate() const {
    if (vocab_size <= 0 || num_layers <= 0 || kv_width <= 0 || max_sequence_length <= 0 ||
        bos_token_id < 0 || bos_token_id >= vocab_size || eos_token_id < 0 ||
        eos_token_id >= vocab_size)
        throw std::invalid_argument("gptj invalid cache geometry or vocabulary");
    const auto cells = static_cast<std::uint64_t>(max_sequence_length) * kv_width;
    const auto bytes_per_cell = static_cast<std::uint64_t>(num_layers) * 2 * sizeof(float);
    if (cells >
        static_cast<std::uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()) / bytes_per_cell)
        throw std::invalid_argument("gptj layer caches exceed host addressable storage");
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextContinuation>(*this, fields)};
}
TextResult Pipeline::run(const internal::TextContinuationRequest& input,
                         internal::ConfigView options) {
    internal::validate_config(fields, options);
    const auto mode = *internal::config_get<std::string_view>(options, fields, "generation_mode");
    const auto temperature = *internal::config_get<double>(options, fields, "temperature");
    const auto top_p = *internal::config_get<double>(options, fields, "top_p");
    const auto min_p = *internal::config_get<double>(options, fields, "min_p");
    if ((mode != "auto" && mode != "raw") ||
        *internal::config_get<bool>(options, fields, "use_chat_template") ||
        !std::isfinite(temperature) || temperature < 0 ||
        temperature > std::numeric_limits<float>::max() || !(top_p >= 0 && top_p <= 1) ||
        !(min_p >= 0 && min_p <= 1) || integer(options, "top_k") != 1 ||
        *internal::config_get<double>(options, fields, "repetition_penalty") != 1)
        throw internal::ConfigError("GPT-J supports raw greedy continuation");
    (void)integer(options, "seed");
    const auto requested = integer(options, "max_new_tokens");
    const auto limit = requested > 0 ? requested : default_max_new_tokens();
    const auto stop = integer(options, "eos_token_id");
    const auto eos = stop >= 0 ? stop : config_.eos_token_id;
    if (eos >= config_.vocab_size || limit >= config_.max_sequence_length)
        throw internal::ConfigError("GPT-J EOS or token budget exceeds the bundle profile");
    if (const auto* text = std::get_if<std::string_view>(&input.prefix)) {
        if (text->size() > kMaximumPromptBytes || (!text->empty() && !text->data()))
            throw std::invalid_argument("GPT-J raw text exceeds the supported prefix bounds");
        const auto ids = tokenizer_->encode(std::string(*text));
        return continue_ids({ids.data(), ids.size()}, limit, eos);
    }
    return continue_ids(std::get<Span<const std::int32_t>>(input.prefix), limit, eos);
}

TextResult Pipeline::generate(const std::string& prompt, const TextGenerationConfig& request) {
    if (request.top_k != 1 || request.repetition_penalty != 1.0F || request.use_chat_template ||
        !request.system_prompt.empty() || !request.lora_adapter_id.empty() ||
        request.source_language_token_id >= 0 || request.forced_bos_token_id >= 0 ||
        (request.text_generation_mode != "auto" && request.text_generation_mode != "raw"))
        throw std::invalid_argument("gptj supports raw greedy generation");
    const auto limit =
        request.max_new_tokens > 0 ? request.max_new_tokens : default_max_new_tokens();
    if (prompt.size() > kMaximumPromptBytes || limit >= config_.max_sequence_length)
        throw std::invalid_argument("gptj request exceeds the prompt or generation capacity");
    const auto ids = tokenizer_->encode(prompt);
    const auto eos = request.eos_token_id >= 0 ? request.eos_token_id : config_.eos_token_id;
    if (eos >= config_.vocab_size)
        throw std::invalid_argument("gptj invalid EOS override");
    return continue_ids({ids.data(), ids.size()}, limit, eos);
}
TextResult Pipeline::continue_ids(Span<const std::int32_t> ids, std::int32_t limit,
                                  std::int32_t eos) {
    if (ids.empty())
        ids = {&config_.bos_token_id, 1};
    const auto capacity = config_.max_sequence_length;
    if (!ids.data() || reinterpret_cast<std::uintptr_t>(ids.data()) % alignof(std::int32_t) ||
        ids.size() > static_cast<std::size_t>(capacity - limit))
        throw std::invalid_argument("gptj invalid prefix storage or bundle cache capacity");
    if (std::any_of(ids.begin(), ids.end(),
                    [this](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("gptj prefix contains an out-of-vocabulary token");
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
        if (next == eos)
            break;
        if (index + 1 < limit)
            logits = step(next);
    }
    result.text = tokenizer_->decode(result.token_ids);
    return result;
}

} // namespace trtmc::gptj
