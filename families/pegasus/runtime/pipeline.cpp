/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pegasus/runtime/pipeline.h"

#include "trtmc/internal/config.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace trtmc::pegasus {
namespace {

constexpr std::size_t kMaxPromptBytes = 64 * 1024;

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
        throw std::runtime_error("pegasus invalid engine output: " + name);
    const auto* start = static_cast<const float*>(it->second.data);
    std::vector<float> values(start, start + it->second.numel());
    if (!std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("pegasus nonfinite engine output: " + name);
    return values;
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
                   std::unique_ptr<ITokenizer> tokenizer, Config config)
    : encoder_(std::move(encoder)), decoder_(std::move(decoder)), tokenizer_(std::move(tokenizer)),
      config_(config) {
    if (!encoder_ || !encoder_->ok() || !decoder_ || !decoder_->ok() || !tokenizer_)
        throw std::invalid_argument("pegasus requires an encoder, decoder, and tokenizer");
    if (config_.hidden_size <= 0 || config_.vocab_size <= 0 || config_.decoder_layers <= 0 ||
        config_.max_sequence_length <= 0)
        throw std::invalid_argument("pegasus invalid runtime geometry");
    for (auto id : {config_.decoder_start_token_id, config_.eos_token_id, config_.pad_token_id}) {
        if (id < 0 || id >= config_.vocab_size)
            throw std::invalid_argument("pegasus invalid special token ID");
    }
}

std::int32_t Pipeline::default_max_new_tokens() const {
    return std::min(64, config_.max_sequence_length);
}

TextResult Pipeline::generate(const std::string& prompt, const TextGenerationConfig& request) {
    if (request.top_k != 1 || request.repetition_penalty != 1.0F || request.use_chat_template ||
        !request.system_prompt.empty() || !request.lora_adapter_id.empty() ||
        request.source_language_token_id >= 0 ||
        (request.text_generation_mode != "auto" && request.text_generation_mode != "raw"))
        throw internal::ConfigError("pegasus supports raw greedy generation");
    const auto limit =
        request.max_new_tokens > 0 ? request.max_new_tokens : default_max_new_tokens();
    if (limit > config_.max_sequence_length)
        throw internal::ConfigError("pegasus requested tokens exceed cache capacity");
    const auto eos = request.eos_token_id >= 0 ? request.eos_token_id : config_.eos_token_id;
    if (eos >= config_.vocab_size || request.forced_bos_token_id >= config_.vocab_size)
        throw internal::ConfigError("pegasus generation token ID exceeds vocabulary");
    if (prompt.size() > kMaxPromptBytes)
        throw internal::ConfigError("pegasus prompt exceeds the 64 KiB preprocessing limit");
    const auto length = config_.max_sequence_length;
    const auto hidden = config_.hidden_size;
    auto ids = tokenizer_->encode(prompt);
    if (ids.empty() || ids.back() != config_.eos_token_id)
        ids.push_back(config_.eos_token_id);
    if (ids.size() > static_cast<std::size_t>(length)) {
        ids.resize(length);
        ids.back() = config_.eos_token_id;
    }
    if (std::any_of(ids.begin(), ids.end(),
                    [this](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::runtime_error("pegasus tokenizer emitted an invalid ID");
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
    const auto count = static_cast<std::size_t>(length) * hidden;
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
                tensor(keys[layer].data(), {length, hidden});
            inputs["past_v_" + std::to_string(layer)] =
                tensor(values[layer].data(), {length, hidden});
        }
        const auto outputs = decoder_->forward(inputs);
        const auto logits = copy_output(outputs, "logits", {1, config_.vocab_size});
        for (std::int32_t layer = 0; layer < config_.decoder_layers; ++layer) {
            keys[layer] =
                copy_output(outputs, "present_k_" + std::to_string(layer), {length, hidden});
            values[layer] =
                copy_output(outputs, "present_v_" + std::to_string(layer), {length, hidden});
        }
        current = position == 0 && request.forced_bos_token_id >= 0
                      ? request.forced_bos_token_id
                      : static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                                  logits.begin());
        if (current == eos)
            break;
        result.token_ids.push_back(current);
    }
    result.text = tokenizer_->decode(result.token_ids);
    const auto finished = std::chrono::steady_clock::now();
    result.prefill_ms = std::chrono::duration<double, std::milli>(prefilled - start).count();
    result.decode_ms = std::chrono::duration<double, std::milli>(finished - prefilled).count();
    return result;
}

} // namespace trtmc::pegasus
