/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/biogpt/runtime/pipeline.h"

#include "trtmc/internal/config.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace trtmc::biogpt {
namespace {

constexpr std::size_t kMaxPromptBytes = 64 * 1024;

struct DecoderInputs {
    std::int32_t token;
    std::int32_t position;
};
static_assert(sizeof(DecoderInputs) % alignof(float) == 0);

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("biogpt ") + operation + ": " +
                                 cudaGetErrorString(status));
}

void* device_binding(ITrtModule& module, const std::string& name,
                     const std::vector<std::int64_t>& shape, DType dtype, bool input) {
    auto* ptr = module.device_ptr(name);
    if (!ptr || !(input ? module.has_input(name) : module.has_output(name)) ||
        module.tensor_dtype(name) != dtype || module.tensor_shape(name) != shape)
        throw std::runtime_error("biogpt invalid engine binding: " + name);
    return ptr;
}

struct CacheBinding {
    float* past;
    const float* present;
};

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
                   Config config)
    : decoder_(std::move(decoder)), tokenizer_(std::move(tokenizer)), config_(config) {
    if (!decoder_ || !decoder_->ok() || !decoder_->stream() || !tokenizer_ ||
        config_.vocab_size <= 0 || config_.num_layers <= 0 || config_.kv_width <= 0 ||
        config_.max_sequence_length <= 0 || config_.bos_token_id < 0 ||
        config_.bos_token_id >= config_.vocab_size || config_.eos_token_id < 0 ||
        config_.eos_token_id >= config_.vocab_size)
        throw std::invalid_argument("biogpt invalid decoder or cache geometry");
    const auto bytes =
        sizeof(DecoderInputs) + static_cast<std::size_t>(config_.vocab_size) * sizeof(float);
    check_cuda(cudaMallocHost(&host_io_, bytes), "allocate pinned decoder staging");
}

Pipeline::~Pipeline() {
    // A failed drain leaves us without a completion guarantee. Keep the bounded
    // CUDA allocation alive in that case instead of freeing buffers in flight.
    if (!stream_failed_ || cudaStreamSynchronize(decoder_->stream()) == cudaSuccess)
        cudaFreeHost(host_io_);
}

TextResult Pipeline::generate(const std::string& prompt, const TextGenerationConfig& request) {
    if (request.top_k != 1 || request.repetition_penalty != 1.0F || request.use_chat_template ||
        !request.system_prompt.empty() || !request.lora_adapter_id.empty() ||
        request.source_language_token_id >= 0 || request.forced_bos_token_id >= 0 ||
        (request.text_generation_mode != "auto" && request.text_generation_mode != "raw"))
        throw internal::ConfigError("biogpt supports raw greedy generation");
    const auto limit =
        request.max_new_tokens > 0 ? request.max_new_tokens : default_max_new_tokens();
    const auto capacity = config_.max_sequence_length;
    if (limit >= capacity)
        throw internal::ConfigError("biogpt request exceeds the bundle cache capacity");
    if (prompt.size() > kMaxPromptBytes)
        throw internal::ConfigError("biogpt prompt exceeds the 64 KiB preprocessing limit");
    auto ids = tokenizer_->encode(prompt);
    if (ids.empty())
        ids.push_back(config_.bos_token_id);
    if (ids.size() > static_cast<std::size_t>(capacity - limit))
        throw internal::ConfigError("biogpt request exceeds the bundle cache capacity");
    if (std::any_of(ids.begin(), ids.end(),
                    [this](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("biogpt tokenizer emitted invalid token IDs");
    const auto eos = request.eos_token_id >= 0 ? request.eos_token_id : config_.eos_token_id;
    if (eos >= config_.vocab_size)
        throw internal::ConfigError("biogpt invalid EOS override");
    const std::lock_guard lock(execution_);
    if (stream_failed_)
        throw std::runtime_error("biogpt TensorRT stream failed to synchronize");
    const auto stream = decoder_->stream();
    const auto width = static_cast<std::size_t>(config_.kv_width);
    const auto cache_bytes = static_cast<std::size_t>(capacity) * width * sizeof(float);
    const auto token_input = device_binding(*decoder_, "input_ids", {1}, DType::kInt32, true);
    const auto position_input = device_binding(*decoder_, "position", {1}, DType::kInt32, true);
    const auto logits_output =
        device_binding(*decoder_, "logits", {1, config_.vocab_size}, DType::kFloat32, false);
    const std::vector<std::int64_t> shape{capacity, config_.kv_width};
    std::vector<CacheBinding> cache;
    for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
        for (const char* kind : {"k_", "v_"}) {
            const auto suffix = kind + std::to_string(layer);
            auto* past = static_cast<float*>(
                device_binding(*decoder_, "past_" + suffix, shape, DType::kFloat32, true));
            const auto* present = static_cast<const float*>(
                device_binding(*decoder_, "present_" + suffix, shape, DType::kFloat32, false));
            cache.push_back({past, present});
        }
    }

    auto& host_inputs = *static_cast<DecoderInputs*>(host_io_);
    auto* logits =
        reinterpret_cast<float*>(static_cast<std::byte*>(host_io_) + sizeof(DecoderInputs));
    const auto logits_count = static_cast<std::size_t>(config_.vocab_size);
    std::int32_t position = 0;
    auto step = [&](std::int32_t token, bool read_logits) {
        try {
            if (position == 0) {
                for (const auto& binding : cache)
                    check_cuda(cudaMemsetAsync(binding.past, 0, cache_bytes, stream),
                               "reset KV cache");
            }
            host_inputs = {token, position};
            check_cuda(cudaMemcpyAsync(token_input, &host_inputs.token, sizeof(host_inputs.token),
                                       cudaMemcpyHostToDevice, stream),
                       "upload token");
            check_cuda(cudaMemcpyAsync(position_input, &host_inputs.position,
                                       sizeof(host_inputs.position), cudaMemcpyHostToDevice,
                                       stream),
                       "upload position");
            decoder_->forward_device_async({});
            // Only the row at this position differs from the past cache input.
            const auto offset = static_cast<std::size_t>(position) * width;
            for (const auto& binding : cache) {
                check_cuda(cudaMemcpyAsync(binding.past + offset, binding.present + offset,
                                           width * sizeof(float), cudaMemcpyDeviceToDevice, stream),
                           "update KV cache row");
            }
            if (read_logits) {
                check_cuda(cudaMemcpyAsync(logits, logits_output, logits_count * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream),
                           "download logits");
            }
            // The stream completes both copies before host access or staging reuse.
            decoder_->sync();
        } catch (...) {
            stream_failed_ = true;
            decoder_->sync();
            stream_failed_ = false;
            throw;
        }
        if (read_logits && !std::all_of(logits, logits + logits_count,
                                        [](float value) { return std::isfinite(value); }))
            throw std::runtime_error("biogpt nonfinite engine output: logits");
        ++position;
    };
    for (std::size_t i = 0; i < ids.size(); ++i)
        step(ids[i], i + 1 == ids.size());
    TextResult result;
    for (std::int32_t index = 0; index < limit; ++index) {
        const auto next =
            static_cast<std::int32_t>(std::max_element(logits, logits + logits_count) - logits);
        result.token_ids.push_back(next);
        if (next == eos)
            break;
        if (index + 1 < limit)
            step(next, true);
    }
    result.text = tokenizer_->decode(result.token_ids);
    return result;
}

} // namespace trtmc::biogpt
