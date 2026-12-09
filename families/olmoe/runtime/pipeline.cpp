/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/olmoe/runtime/pipeline.h"

#include "trtmc/internal/config.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::olmoe {
namespace {

Tensor tensor(void* data, std::vector<std::int64_t> shape, DType dtype = DType::kFloat32) {
    Tensor value;
    value.data = data;
    value.shape = std::move(shape);
    value.dtype = dtype;
    return value;
}

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("olmoe CUDA: ") + cudaGetErrorString(status));
}

void* fp32_buffer(ITrtModule& module, const std::string& name,
                  const std::vector<std::int64_t>& shape) {
    auto* address = module.device_ptr(name);
    if (!address || module.tensor_shape(name) != shape ||
        module.tensor_dtype(name) != DType::kFloat32)
        throw std::runtime_error("olmoe invalid device tensor: " + name);
    return address;
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
                   Config config)
    : decoder_(std::move(decoder)), tokenizer_(std::move(tokenizer)), config_(config) {
    if (!decoder_ || !decoder_->ok() || !tokenizer_ || config_.vocab_size <= 0 ||
        config_.num_layers <= 0 || config_.kv_width <= 0 || config_.max_sequence_length <= 0 ||
        config_.bos_token_id < 0 || config_.bos_token_id >= config_.vocab_size ||
        config_.eos_token_id < 0 || config_.eos_token_id >= config_.vocab_size)
        throw std::invalid_argument("olmoe invalid decoder or cache geometry");
}

TextResult Pipeline::generate(const std::string& prompt, const TextGenerationConfig& request) {
    if (request.top_k != 1 || request.repetition_penalty != 1.0F || request.use_chat_template ||
        !request.system_prompt.empty() || !request.lora_adapter_id.empty() ||
        request.source_language_token_id >= 0 || request.forced_bos_token_id >= 0 ||
        (request.text_generation_mode != "auto" && request.text_generation_mode != "raw"))
        throw internal::ConfigError("olmoe supports raw greedy generation");
    const auto limit =
        request.max_new_tokens > 0 ? request.max_new_tokens : default_max_new_tokens();
    const auto capacity = config_.max_sequence_length;
    constexpr std::size_t kMaximumPromptBytes = 16384;
    if (prompt.size() > kMaximumPromptBytes)
        throw internal::ConfigError("olmoe prompt exceeds the tokenizer byte budget");
    if (limit >= capacity)
        throw internal::ConfigError("olmoe request exceeds the bundle cache capacity");
    const auto eos = request.eos_token_id >= 0 ? request.eos_token_id : config_.eos_token_id;
    if (eos >= config_.vocab_size)
        throw internal::ConfigError("olmoe invalid EOS override");

    const std::lock_guard<std::mutex> lock(generation_mutex_);
    auto ids = tokenizer_->encode(prompt);
    if (ids.empty())
        ids.push_back(config_.bos_token_id);
    if (ids.size() > static_cast<std::size_t>(capacity - limit))
        throw internal::ConfigError("olmoe request exceeds the bundle cache capacity");
    if (std::any_of(ids.begin(), ids.end(),
                    [this](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("olmoe tokenizer emitted invalid token IDs");
    const auto width = config_.kv_width;
    const auto stream = decoder_->stream();
    struct Cache {
        void* past;
        const void* present;
        std::size_t bytes;
    };
    std::vector<Cache> caches;
    auto add_cache = [&](const std::string& name, std::int32_t stride) {
        const std::vector<std::int64_t> shape{capacity, stride};
        const auto bytes = static_cast<std::size_t>(capacity) * stride * sizeof(float);
        auto* past = fp32_buffer(*decoder_, "past_" + name, shape);
        const auto* present = fp32_buffer(*decoder_, "present_" + name, shape);
        check_cuda(cudaMemsetAsync(past, 0, bytes, stream));
        caches.push_back({past, present, bytes});
    };
    for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
        add_cache("k_" + std::to_string(layer), width);
        add_cache("v_" + std::to_string(layer), width);
    }
    const auto* device_logits = fp32_buffer(*decoder_, "logits", {1, config_.vocab_size});
    std::int32_t position = 0;
    auto step = [&](std::int32_t token) {
        decoder_->forward_async({
            {"input_ids", tensor(&token, {1}, DType::kInt32)},
            {"position", tensor(&position, {1}, DType::kInt32)},
        });
        std::vector<float> result(config_.vocab_size);
        check_cuda(cudaMemcpyAsync(result.data(), device_logits, result.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        for (const auto& cache : caches)
            if (cache.past != cache.present)
                check_cuda(cudaMemcpyAsync(cache.past, cache.present, cache.bytes,
                                           cudaMemcpyDeviceToDevice, stream));
        check_cuda(cudaStreamSynchronize(stream));
        if (!std::all_of(result.begin(), result.end(),
                         [](float value) { return std::isfinite(value); }))
            throw std::runtime_error("olmoe nonfinite engine logits");
        ++position;
        return result;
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

} // namespace trtmc::olmoe
