/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/led/runtime/pipeline.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace trtmc::led {
namespace {

using internal::ConfigField;
using internal::ConfigKind;
std::vector<ConfigField> generation_fields(const Config& config) {
    return {
        {"max_new_tokens", ConfigKind::I64, std::int64_t{std::min(16, config.max_decode_length)},
         "Target token budget; omitted or nonpositive uses min(16, decoder capacity)."},
        {"eos_token_id", ConfigKind::I64, std::nullopt,
         "Optional EOS override; negative selects the checkpoint EOS."},
        {"forced_bos_token_id", ConfigKind::I64, std::int64_t{-1},
         "Optional forced first target token; negative disables forcing."},
        {"generation_mode", ConfigKind::String, std::string_view{"auto"},
         "Raw generation, auto or raw."},
        {"top_k", ConfigKind::I64, std::int64_t{1}, "Greedy generation requires top-k 1."},
        {"top_p", ConfigKind::F64, 1.0, "Greedy generation requires top-p 1."},
        {"temperature", ConfigKind::F64, 1.0,
         "Nonnegative temperature. Greedy decoding selects argmax."},
        {"min_p", ConfigKind::F64, 0.0,
         "Probability cutoff in [0,1]. Greedy decoding selects argmax."},
        {"seed", ConfigKind::I64, std::int64_t{-1},
         "Signed 32-bit seed. Greedy decoding is deterministic."},
        {"repetition_penalty", ConfigKind::F64, 1.0,
         "The checkpoint profile uses a neutral repetition penalty."},
        {"use_chat_template", ConfigKind::Bool, false, "The encoder consumes raw source text."},
    };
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
    const auto it = outputs.find(name);
    if (it == outputs.end() || it->second.dtype != DType::kFloat32 || it->second.shape != shape ||
        it->second.data == nullptr)
        throw std::runtime_error("led invalid engine output: " + name);
    const auto* start = static_cast<const float*>(it->second.data);
    std::vector<float> values(start, start + it->second.numel());
    if (!std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("led nonfinite engine output: " + name);
    return values;
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
                   std::unique_ptr<ITokenizer> tokenizer, Config config)
    : encoder_(std::move(encoder)), decoder_(std::move(decoder)), tokenizer_(std::move(tokenizer)),
      config_(config), fields_(generation_fields(config)) {
    if (!encoder_ || !encoder_->ok() || !decoder_ || !decoder_->ok() || !tokenizer_)
        throw std::invalid_argument("led requires an encoder, decoder, and tokenizer");
    if (config_.hidden_size <= 0 || config_.vocab_size <= 0 || config_.decoder_layers <= 0 ||
        config_.max_source_length <= 0 || config_.max_decode_length <= 0)
        throw std::invalid_argument("led invalid runtime geometry");
    for (auto id : {config_.decoder_start_token_id, config_.eos_token_id, config_.pad_token_id}) {
        if (id < 0 || id >= config_.vocab_size)
            throw std::invalid_argument("led invalid special token ID");
    }
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IConditionalTextGeneration>(*this,
                                                                 {fields_.data(), fields_.size()})};
}

TextResult Pipeline::run(const internal::ConditionalTextGenerationRequest& request,
                         internal::ConfigView options) {
    using internal::config_get;
    const Span<const ConfigField> fields{fields_.data(), fields_.size()};
    internal::validate_config(fields, options);
    const auto mode = *config_get<std::string_view>(options, fields, "generation_mode");
    const auto temperature = *config_get<double>(options, fields, "temperature");
    const auto cutoff = *config_get<double>(options, fields, "min_p");
    const auto seed = *config_get<std::int64_t>(options, fields, "seed");
    if (seed < INT32_MIN || seed > INT32_MAX || !(temperature >= 0 && std::isfinite(temperature)) ||
        !(cutoff >= 0 && cutoff <= 1) || *config_get<std::int64_t>(options, fields, "top_k") != 1 ||
        *config_get<double>(options, fields, "top_p") != 1.0 ||
        *config_get<double>(options, fields, "repetition_penalty") != 1.0 ||
        *config_get<bool>(options, fields, "use_chat_template") ||
        (mode != "auto" && mode != "raw"))
        throw internal::ConfigError("led supports raw greedy generation");
    const auto requested = *config_get<std::int64_t>(options, fields, "max_new_tokens");
    if (requested < INT32_MIN || requested > config_.max_decode_length)
        throw internal::ConfigError("led requested tokens exceed decoder capacity");
    const auto limit =
        requested > 0 ? requested : *config_get<std::int64_t>({}, fields, "max_new_tokens");
    const auto requested_eos =
        config_get<std::int64_t>(options, fields, "eos_token_id").value_or(config_.eos_token_id);
    const auto forced_bos = *config_get<std::int64_t>(options, fields, "forced_bos_token_id");
    if (requested_eos < INT32_MIN || forced_bos < INT32_MIN ||
        requested_eos >= config_.vocab_size || forced_bos >= config_.vocab_size)
        throw internal::ConfigError("led invalid generation token ID");
    const auto eos =
        requested_eos < 0 ? config_.eos_token_id : static_cast<std::int32_t>(requested_eos);
    const auto length = config_.max_source_length;
    const auto cache_length = config_.max_decode_length;
    const auto hidden = config_.hidden_size;
    std::vector<std::int32_t> ids;
    if (const auto* text = std::get_if<std::string_view>(&request.source)) {
        // The longest byte-level token in the LED checkpoint represents 128 input bytes.
        constexpr std::uint64_t max_bytes_per_position = 128;
        if (text->size() > max_bytes_per_position * static_cast<std::uint64_t>(length))
            throw std::invalid_argument("led raw source exceeds the bundle byte limit");
        ids = tokenizer_->encode(std::string(*text));
    } else {
        const auto tokens = std::get<Span<const std::int32_t>>(request.source);
        if (tokens.empty() || !tokens.data() || tokens.size() > static_cast<std::size_t>(length))
            throw std::invalid_argument("led invalid source token span or length");
        ids.assign(tokens.begin(), tokens.end());
    }
    if (ids.empty() || ids.size() > static_cast<std::size_t>(length))
        throw std::invalid_argument("led source exceeds the bundle source capacity");
    if (std::any_of(ids.begin(), ids.end(),
                    [this](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("led source token ID outside vocabulary");
    std::vector<float> mask(length, -1e9F);
    std::fill_n(mask.begin(), ids.size(), 0.0F);
    ids.resize(length, config_.pad_token_id);
    const auto start = std::chrono::steady_clock::now();
    auto encoded = encoder_->forward({{"input_ids", tensor(ids.data(), {length}, DType::kInt32)},
                                      {"attention_mask", tensor(mask.data(), {length})}});
    auto memory = copy_output(encoded, "encoder_output", {length, hidden});
    const auto prefilled = std::chrono::steady_clock::now();

    // These buffers are request-local. A repeated call cannot retain a prior
    // prompt's encoder memory, self-attention cache, or decoder position.
    const auto count = static_cast<std::size_t>(cache_length) * hidden;
    std::vector<std::vector<float>> keys(config_.decoder_layers, std::vector<float>(count));
    std::vector<std::vector<float>> values(config_.decoder_layers, std::vector<float>(count));
    std::int32_t current = config_.decoder_start_token_id;
    TextResult result;
    for (std::int32_t position = 0; position < limit; ++position) {
        TensorMap inputs{
            {"input_ids", tensor(&current, {1}, DType::kInt32)},
            {"position", tensor(&position, {1}, DType::kInt32)},
            {"encoder_output", tensor(memory.data(), {length, hidden})},
            {"attention_mask", tensor(mask.data(), {length})},
        };
        for (std::int32_t layer = 0; layer < config_.decoder_layers; ++layer) {
            inputs["past_k_" + std::to_string(layer)] =
                tensor(keys[layer].data(), {cache_length, hidden});
            inputs["past_v_" + std::to_string(layer)] =
                tensor(values[layer].data(), {cache_length, hidden});
        }
        const auto outputs = decoder_->forward(inputs);
        const auto logits = copy_output(outputs, "logits", {1, config_.vocab_size});
        for (std::int32_t layer = 0; layer < config_.decoder_layers; ++layer) {
            keys[layer] =
                copy_output(outputs, "present_k_" + std::to_string(layer), {cache_length, hidden});
            values[layer] =
                copy_output(outputs, "present_v_" + std::to_string(layer), {cache_length, hidden});
        }
        current = position == 0 && forced_bos >= 0
                      ? static_cast<std::int32_t>(forced_bos)
                      : static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                                  logits.begin());
        result.token_ids.push_back(current);
        if (current == eos)
            break;
    }
    result.text = tokenizer_->decode(result.token_ids);
    const auto finished = std::chrono::steady_clock::now();
    result.prefill_ms = std::chrono::duration<double, std::milli>(prefilled - start).count();
    result.decode_ms = std::chrono::duration<double, std::milli>(finished - prefilled).count();
    return result;
}

} // namespace trtmc::led
