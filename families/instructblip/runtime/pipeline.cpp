/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/instructblip/runtime/pipeline.h"

#include "trtmc/internal/config.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace trtmc::instructblip {
namespace {

Tensor tensor(void* data, std::vector<std::int64_t> shape, DType dtype = DType::kFloat32) {
    Tensor result;
    result.data = data;
    result.shape = std::move(shape);
    result.dtype = dtype;
    return result;
}

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("instructblip CUDA: ") + cudaGetErrorString(status));
}

void* fp32_buffer(ITrtModule& module, const std::string& name,
                  const std::vector<std::int64_t>& shape) {
    auto* address = module.device_ptr(name);
    if (!address || module.tensor_shape(name) != shape ||
        module.tensor_dtype(name) != DType::kFloat32)
        throw std::runtime_error("instructblip invalid device tensor: " + name);
    return address;
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
                   std::unique_ptr<ITokenizer> text, std::unique_ptr<ITokenizer> instruction,
                   Config config)
    : encoder_(std::move(encoder)), decoder_(std::move(decoder)), text_(std::move(text)),
      instruction_(std::move(instruction)), config_(std::move(config)) {
    const auto& c = config_;
    if (!encoder_ || !encoder_->ok() || !decoder_ || !decoder_->ok() || !text_ || !instruction_ ||
        c.num_queries <= 0 || c.source_capacity <= c.num_queries || c.qformer_capacity < 2 ||
        c.decoder_capacity <= 0 || c.num_layers <= 0 || c.kv_width <= 0 || c.vocab_size <= 0 ||
        c.decoder_start_token_id < 0 || c.decoder_start_token_id >= c.vocab_size ||
        c.eos_token_id < 0 || c.eos_token_id >= c.vocab_size || c.pad_token_id < 0 ||
        c.pad_token_id >= c.vocab_size)
        throw std::invalid_argument("instructblip invalid runtime geometry");
}

std::int32_t Pipeline::default_vision_max_new_tokens() const noexcept {
    return std::min(config_.decoder_capacity, TextGenerationConfig{}.max_new_tokens);
}

TextResult Pipeline::generate(const std::string& prompt, const float* image_pixels,
                              std::int32_t height, std::int32_t width,
                              const TextGenerationConfig& request) {
    return generate_impl(prompt, image_pixels, height, width, request, nullptr);
}

TextResult Pipeline::generate_with_pixels(const std::string& prompt, const float* image_pixels,
                                          std::int32_t height, std::int32_t width,
                                          const TextGenerationConfig& request,
                                          std::vector<float>& pixels) {
    return generate_impl(prompt, image_pixels, height, width, request, &pixels);
}

TextResult Pipeline::generate_impl(const std::string& prompt, const float* image_pixels,
                                   std::int32_t height, std::int32_t width,
                                   const TextGenerationConfig& request, std::vector<float>* trace) {
    constexpr std::size_t kMaximumPromptBytes = 16384;
    if (prompt.size() > kMaximumPromptBytes)
        throw internal::ConfigError("instructblip prompt exceeds the tokenizer byte budget");
    if (request.top_k != 1 || request.repetition_penalty != 1.0F || request.use_chat_template ||
        !request.system_prompt.empty() || !request.lora_adapter_id.empty() ||
        request.source_language_token_id >= 0 || request.forced_bos_token_id >= 0 ||
        (request.text_generation_mode != "auto" && request.text_generation_mode != "raw"))
        throw internal::ConfigError("instructblip supports image-conditioned greedy generation");
    const auto limit = request.max_new_tokens > 0 ? request.max_new_tokens : 32;
    const auto eos = request.eos_token_id >= 0 ? request.eos_token_id : config_.eos_token_id;
    if (limit > config_.decoder_capacity || eos >= config_.vocab_size)
        throw internal::ConfigError("instructblip invalid generation length or EOS override");
    if (!image_pixels || height <= 0 || width <= 0 || height > 8192 || width > 8192)
        throw internal::ConfigError(
            "instructblip requires a nonempty RGB image with dimensions at most 8192");
    if (!std::all_of(image_pixels, image_pixels + static_cast<std::size_t>(height) * width * 3,
                     [](float x) { return std::isfinite(x) && x >= 0 && x <= 1; }))
        throw internal::ConfigError("instructblip requires finite RGB pixels in [0, 1]");
    auto question = text_->encode(prompt);
    auto instruction = instruction_->encode(prompt);
    const auto text_capacity = config_.source_capacity - config_.num_queries;
    if (question.empty() || question.size() > static_cast<std::size_t>(text_capacity) ||
        instruction.empty() ||
        instruction.size() > static_cast<std::size_t>(config_.qformer_capacity))
        throw internal::ConfigError("instructblip instruction exceeds the bundle prompt capacity");
    const auto image_token = text_->id_for_token("<image>");
    if (std::any_of(question.begin(), question.end(), [this, image_token](auto id) {
            return id < 0 || id >= config_.vocab_size || id == image_token;
        }))
        throw internal::ConfigError(
            "instructblip prompt contains invalid or reserved image tokens");
    std::vector<float> source_mask(config_.source_capacity), qformer_mask(config_.qformer_capacity);
    std::fill_n(source_mask.begin(), config_.num_queries + question.size(), 1.0F);
    std::fill_n(qformer_mask.begin(), instruction.size(), 1.0F);
    question.resize(text_capacity, config_.pad_token_id);
    instruction.resize(config_.qformer_capacity, 0);
    auto pixels = preprocess_instructblip_image(image_pixels, height, width, config_.preprocessing);
    if (trace)
        *trace = pixels;
    const auto size = config_.preprocessing.input_image_h;
    const std::lock_guard lock(generation_mutex_);
    using Clock = std::chrono::steady_clock;
    const auto prefill_started = Clock::now();
    auto prefill_completed = prefill_started;
    decoder_->sync();
    encoder_->forward_async(
        {{"pixel_values", tensor(pixels.data(), {1, 3, size, size})},
         {"qformer_ids", tensor(instruction.data(), {config_.qformer_capacity}, DType::kInt32)},
         {"qformer_mask", tensor(qformer_mask.data(), {config_.qformer_capacity})},
         {"text_ids", tensor(question.data(), {text_capacity}, DType::kInt32)},
         {"source_mask", tensor(source_mask.data(), {config_.source_capacity})}});
    encoder_->sync();
    const std::vector<std::int64_t> cross_shape{config_.source_capacity, config_.kv_width};
    const std::vector<std::int64_t> cache_shape{config_.decoder_capacity, config_.kv_width};
    const auto bytes =
        static_cast<std::size_t>(config_.decoder_capacity) * config_.kv_width * sizeof(float);
    const auto stream = decoder_->stream();
    std::vector<std::pair<void*, void*>> caches;
    for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
        for (const auto* kind : {"k_", "v_"}) {
            const auto name = kind + std::to_string(layer);
            const auto cross = "cross_" + name;
            auto* address = fp32_buffer(*encoder_, cross, cross_shape);
            fp32_buffer(*decoder_, cross, cross_shape);
            decoder_->bind_external(cross, address);
            auto* past = fp32_buffer(*decoder_, "past_" + name, cache_shape);
            auto* present = fp32_buffer(*decoder_, "present_" + name, cache_shape);
            caches.emplace_back(past, present);
        }
    }
    const auto* logits_device = fp32_buffer(*decoder_, "logits", {1, config_.vocab_size});
    std::vector<float> logits(config_.vocab_size);
    const auto check_queued = [&](cudaError_t status) {
        if (status != cudaSuccess) {
            decoder_->sync();
            check_cuda(status);
        }
    };
    for (const auto& cache : caches)
        check_queued(cudaMemsetAsync(cache.first, 0, bytes, stream));
    TextResult result;
    std::int32_t token = config_.decoder_start_token_id;
    for (std::int32_t position = 0; position < limit; ++position) {
        decoder_->forward_async(
            {{"input_ids", tensor(&token, {1}, DType::kInt32)},
             {"position", tensor(&position, {1}, DType::kInt32)},
             {"source_mask", tensor(source_mask.data(), {config_.source_capacity})}});
        const auto copy =
            cudaMemcpyAsync(logits.data(), logits_device, logits.size() * sizeof(float),
                            cudaMemcpyDeviceToHost, stream);
        decoder_->sync();
        check_cuda(copy);
        if (!std::all_of(logits.begin(), logits.end(),
                         [](float value) { return std::isfinite(value); }))
            throw std::runtime_error("instructblip nonfinite decoder logits");
        token = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                          logits.begin());
        result.token_ids.push_back(token);
        if (position == 0)
            prefill_completed = Clock::now();
        if (token == eos || position + 1 == limit)
            break;
        for (const auto& [past, present] : caches)
            if (past != present)
                check_queued(
                    cudaMemcpyAsync(past, present, bytes, cudaMemcpyDeviceToDevice, stream));
    }
    const auto decode_completed = Clock::now();
    using Milliseconds = std::chrono::duration<double, std::milli>;
    result.prefill_ms = Milliseconds(prefill_completed - prefill_started).count();
    if (result.token_ids.size() > 1)
        result.decode_ms = Milliseconds(decode_completed - prefill_completed).count();
    result.text = text_->decode(result.token_ids);
    return result;
}

} // namespace trtmc::instructblip
