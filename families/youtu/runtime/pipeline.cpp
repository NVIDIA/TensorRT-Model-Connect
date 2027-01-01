/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/youtu/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace trtmc::youtu {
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
        throw std::runtime_error(std::string("youtu CUDA: ") + cudaGetErrorString(status));
}

void* device_buffer(ITrtModule& module, const std::string& name,
                    const std::vector<std::int64_t>& shape, DType dtype) {
    auto* address = module.device_ptr(name);
    if (!address || module.tensor_shape(name) != shape || module.tensor_dtype(name) != dtype)
        throw std::runtime_error("youtu invalid device tensor: " + name);
    return address;
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
                   Config config)
    : decoder_(std::move(decoder)), tokenizer_(std::move(tokenizer)), config_(config) {
    if (!decoder_ || !decoder_->ok() || !tokenizer_ || config_.vocab_size <= 0 ||
        config_.num_layers <= 0 || config_.key_width <= 0 || config_.value_width <= 0 ||
        config_.max_sequence_length <= 0 || config_.bos_token_id < 0 ||
        config_.bos_token_id >= config_.vocab_size || config_.eos_token_id < 0 ||
        config_.eos_token_id >= config_.vocab_size ||
        (config_.cache_dtype != DType::kFloat32 && config_.cache_dtype != DType::kFloat16))
        throw std::invalid_argument("youtu invalid decoder or cache geometry");
}

TextResult Pipeline::generate(const std::string& prompt, const TextGenerationConfig& request) {
    const std::lock_guard<std::mutex> lock(generation_mutex_);
    if (request.top_k != 1 || request.repetition_penalty != 1.0F || request.use_chat_template ||
        !request.system_prompt.empty() || !request.lora_adapter_id.empty() ||
        request.source_language_token_id >= 0 || request.forced_bos_token_id >= 0 ||
        (request.text_generation_mode != "auto" && request.text_generation_mode != "raw"))
        throw std::invalid_argument("youtu supports raw greedy generation");
    const auto limit = request.max_new_tokens;
    if (limit <= 0)
        throw std::invalid_argument("youtu max_new_tokens must be positive");
    constexpr std::size_t kMaximumPromptBytes = 64 * 1024;
    if (prompt.size() > kMaximumPromptBytes)
        throw std::invalid_argument("youtu prompt exceeds 64 KiB");
    auto ids = tokenizer_->encode(prompt);
    if (ids.empty())
        ids.push_back(config_.bos_token_id);
    const auto capacity = config_.max_sequence_length;
    if (limit > capacity || ids.size() > static_cast<std::size_t>(capacity - limit))
        throw std::invalid_argument("youtu request exceeds the bundle cache capacity");
    if (std::any_of(ids.begin(), ids.end(),
                    [this](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("youtu tokenizer emitted invalid token IDs");
    const auto eos = request.eos_token_id >= 0 ? request.eos_token_id : config_.eos_token_id;
    if (eos >= config_.vocab_size)
        throw std::invalid_argument("youtu invalid EOS override");
    const auto width = config_.key_width;
    const auto value_width = config_.value_width;
    const auto stream = decoder_->stream();
    struct Cache {
        void* past;
        const void* present;
        std::size_t bytes;
    };
    std::vector<Cache> caches;
    auto add_cache = [&](const std::string& name, std::int32_t stride) {
        const std::vector<std::int64_t> shape{capacity, stride};
        const auto element =
            config_.cache_dtype == DType::kFloat16 ? sizeof(std::uint16_t) : sizeof(float);
        const auto bytes = static_cast<std::size_t>(capacity) * stride * element;
        auto* past = device_buffer(*decoder_, "past_" + name, shape, config_.cache_dtype);
        const auto* present =
            device_buffer(*decoder_, "present_" + name, shape, config_.cache_dtype);
        check_cuda(cudaMemsetAsync(past, 0, bytes, stream));
        caches.push_back({past, present, bytes});
    };
    for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
        add_cache("k_" + std::to_string(layer), width);
        add_cache("v_" + std::to_string(layer), value_width);
    }
    const auto* device_logits =
        device_buffer(*decoder_, "logits", {1, config_.vocab_size}, DType::kFloat32);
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
            throw std::runtime_error("youtu nonfinite engine logits");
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

} // namespace trtmc::youtu
