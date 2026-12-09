/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/glm4_moe/runtime/model.h"

#include "families/glm4_moe/runtime/sampler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace trtmc::glm4_moe {
namespace {

using Clock = std::chrono::steady_clock;
using internal::ConfigField;
using internal::ConfigKind;

const ConfigField kTextFields[] = {
    {"max_new_tokens", ConfigKind::I64, std::int64_t{128}, "Maximum number of generated tokens"},
    {"temperature", ConfigKind::F64, 1.0, "Sampling temperature; 0 selects greedy decoding"},
    {"top_k", ConfigKind::I64, std::nullopt,
     "Top-k candidates; 1 is greedy, 0 is unlimited, omitted defaults to greedy unless top_p/min_p "
     "is set"},
    {"top_p", ConfigKind::F64, 1.0, "Nucleus probability mass; 1 disables nucleus filtering"},
    {"min_p", ConfigKind::F64, 0.0, "Minimum probability relative to the most likely token"},
    {"seed", ConfigKind::I64, std::int64_t{-1}, "Sampling seed; negative selects a fixed default"},
};

std::int64_t integer(internal::ConfigView supplied, std::string_view name) {
    return *internal::config_get<std::int64_t>(supplied, kTextFields, name);
}

double number(internal::ConfigView supplied, std::string_view name, double low, double high) {
    const auto value = *internal::config_get<double>(supplied, kTextFields, name);
    if (!std::isfinite(value) || value < low || value > high)
        throw internal::ConfigError("GLM-4 MoE config '" + std::string(name) + "' is out of range");
    return value;
}

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void check_cuda(cudaError_t status, const char* context) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("GLM-4 MoE ") + context + ": " +
                                 cudaGetErrorString(status));
}

} // namespace

OwnedStream::OwnedStream() {
    check_cuda(cudaStreamCreate(&stream_), "cudaStreamCreate failed");
}

OwnedStream::~OwnedStream() {
    if (stream_ != nullptr)
        (void)cudaStreamDestroy(stream_);
}

OwnedStream& OwnedStream::operator=(OwnedStream&& other) noexcept {
    if (this != &other) {
        if (stream_ != nullptr)
            (void)cudaStreamDestroy(stream_);
        stream_ = std::exchange(other.stream_, nullptr);
    }
    return *this;
}

Glm4MoeModel::Glm4MoeModel(OwnedStream stream, BundleReader reader,
                           std::vector<std::unique_ptr<ITrtModule>> layers,
                           std::unique_ptr<ITrtModule> head, std::unique_ptr<KvCache> cache,
                           std::unique_ptr<Tokenizer> tokenizer, ModelConfig config)
    : stream_(std::move(stream)), reader_(std::move(reader)), layers_(std::move(layers)),
      head_(std::move(head)), cache_(std::move(cache)), tokenizer_(std::move(tokenizer)),
      config_(std::move(config)),
      hidden_bufs_{DeviceTensor({1, config_.hidden_size}, DType::kBFloat16, stream_.get()),
                   DeviceTensor({1, config_.hidden_size}, DType::kBFloat16, stream_.get())},
      pos_buf_({1}, DType::kInt32, stream_.get()) {
    if (stream_.get() == nullptr || layers_.empty() || !head_ || !head_->ok() || !cache_ ||
        !cache_->ok() || !tokenizer_ || config_.vocab_size <= 0 || config_.hidden_size <= 0 ||
        static_cast<std::size_t>(config_.num_layers) != layers_.size() ||
        config_.eos_token_ids.empty() || !hidden_bufs_[0].ok() || !hidden_bufs_[1].ok() ||
        !pos_buf_.ok()) {
        throw std::invalid_argument("GLM-4 MoE model received an invalid runtime component");
    }
    for (const auto& layer : layers_) {
        if (!layer || !layer->ok())
            throw std::invalid_argument("GLM-4 MoE layer module is invalid");
    }
}

std::vector<internal::TaskInstance> Glm4MoeModel::task_bindings() {
    return {internal::bind<internal::ITextContinuation>(*this, kTextFields)};
}

std::vector<std::int32_t> Glm4MoeModel::prompt_ids(const internal::TextSource& prefix) const {
    if (const auto* text = std::get_if<std::string_view>(&prefix))
        return tokenizer_->encode(*text, static_cast<std::size_t>(cache_->capacity()));
    const auto tokens = std::get<Span<const std::int32_t>>(prefix);
    if (tokens.size() > static_cast<std::size_t>(cache_->capacity()))
        throw std::invalid_argument("GLM-4 MoE token prefix exceeds the cache capacity");
    std::vector<std::int32_t> ids(tokens.begin(), tokens.end());
    for (const auto id : ids) {
        if (id < 0 || id >= config_.vocab_size)
            throw std::invalid_argument("GLM-4 MoE token ID " + std::to_string(id) +
                                        " is outside the vocabulary");
    }
    return ids;
}

void Glm4MoeModel::step(std::int32_t token_id, std::int32_t position, bool need_logits,
                        std::vector<float>& logits) {
    if (token_id < 0 || token_id >= config_.vocab_size)
        throw std::invalid_argument("GLM-4 MoE token ID out of range");
    if (position < 0 || position >= cache_->capacity())
        throw std::invalid_argument("GLM-4 MoE position out of KV cache range");

    const std::uint64_t row_bytes = static_cast<std::uint64_t>(config_.hidden_size) * 2ULL;
    const std::uint64_t byte_offset = static_cast<std::uint64_t>(token_id) * row_bytes;
    host_embed_row_ = reader_.read_section_range("embed_tokens.bin", byte_offset, row_bytes);
    if (host_embed_row_.size() != row_bytes)
        throw std::runtime_error("GLM-4 MoE host embedding lookup returned truncated row");
    host_position_ = position;

    try {
        check_cuda(cudaMemcpyAsync(hidden_bufs_[0].data(), host_embed_row_.data(), row_bytes,
                                   cudaMemcpyHostToDevice, stream_.get()),
                   "embedding upload failed");
        check_cuda(cudaMemcpyAsync(pos_buf_.data(), &host_position_, sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream_.get()),
                   "position upload failed");

        for (std::size_t i = 0; i < layers_.size(); ++i) {
            auto& src = hidden_bufs_[i & 1U];
            auto& dst = hidden_bufs_[(i + 1U) & 1U];
            auto& module = *layers_[i];
            module.forward_device_async({{"hidden", &src}, {"position_id", &pos_buf_}});
            void* out_ptr = module.device_ptr("hidden_out");
            if (out_ptr == nullptr)
                throw std::runtime_error("GLM-4 MoE layer missing hidden_out device buffer");
            check_cuda(cudaMemcpyAsync(dst.data(), out_ptr, dst.nbytes(), cudaMemcpyDeviceToDevice,
                                       stream_.get()),
                       "layer hidden_out copy failed");
        }

        if (need_logits) {
            auto& final_hidden = hidden_bufs_[layers_.size() & 1U];
            head_->forward_device_async({{"hidden", &final_hidden}});
            void* logits_ptr = head_->device_ptr("logits");
            if (logits_ptr == nullptr)
                throw std::runtime_error("GLM-4 MoE head missing logits device buffer");
            logits.resize(static_cast<std::size_t>(config_.vocab_size));
            check_cuda(cudaMemcpyAsync(logits.data(), logits_ptr, logits.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream_.get()),
                       "logits download failed");
        }
        const auto sync_status = cudaStreamSynchronize(stream_.get());
        if (sync_status != cudaSuccess) {
            stream_failed_ = true;
            check_cuda(sync_status, "stream synchronize failed");
        }
    } catch (...) {
        if (cudaStreamSynchronize(stream_.get()) != cudaSuccess)
            stream_failed_ = true;
        throw;
    }
    cache_->advance();
}

TextResult Glm4MoeModel::run(const internal::TextContinuationRequest& request,
                             internal::ConfigView supplied) {
    internal::validate_config(kTextFields, supplied);
    const auto max_new_tokens = integer(supplied, "max_new_tokens");
    const auto top_k_opt = internal::config_get<std::int64_t>(supplied, kTextFields, "top_k");
    if (max_new_tokens <= 0 || max_new_tokens > std::numeric_limits<std::int32_t>::max() ||
        (top_k_opt && (*top_k_opt < 0 || *top_k_opt > std::numeric_limits<std::int32_t>::max())))
        throw internal::ConfigError("GLM-4 MoE max_new_tokens or top_k is out of range");

    SamplingParams params;
    params.temperature = number(supplied, "temperature", 0.0, std::numeric_limits<double>::max());
    params.top_p = number(supplied, "top_p", 0.0, 1.0);
    params.min_p = number(supplied, "min_p", 0.0, 1.0);
    params.seed = integer(supplied, "seed");
    if (top_k_opt)
        params.top_k = static_cast<std::int32_t>(*top_k_opt);
    else
        params.top_k = (params.top_p < 1.0 || params.min_p > 0.0) ? 0 : 1;

    std::unique_lock<std::mutex> lock(generation_, std::try_to_lock);
    if (!lock.owns_lock())
        throw std::invalid_argument("GLM-4 MoE model already has an active generation");
    if (stream_failed_)
        throw std::runtime_error("GLM-4 MoE CUDA stream is unusable after a previous failure");

    const auto setup_start = Clock::now();
    const auto input = prompt_ids(request.prefix);
    if (input.empty())
        throw std::invalid_argument("GLM-4 MoE continuation requires a non-empty prefix");
    const auto capacity = static_cast<std::int64_t>(cache_->capacity());
    if (static_cast<std::int64_t>(input.size()) > capacity ||
        max_new_tokens - 1 > capacity - static_cast<std::int64_t>(input.size())) {
        throw std::invalid_argument(
            "GLM-4 MoE prefix plus generated decode steps exceeds the bundle's KV cache capacity");
    }

    cache_->reset();
    Sampler sampler(params);
    std::vector<float> logits;

    const auto prefill_start = Clock::now();
    std::int32_t position = 0;
    for (std::size_t idx = 0; idx < input.size(); ++idx) {
        const bool last_prompt_token = (idx + 1 == input.size());
        step(input[idx], position++, last_prompt_token, logits);
    }

    const auto decode_start = Clock::now();
    std::vector<std::int32_t> generated;
    generated.reserve(static_cast<std::size_t>(max_new_tokens));
    for (std::int64_t index = 0; index < max_new_tokens; ++index) {
        const auto token = sampler.sample(logits);
        generated.push_back(token);
        const bool eos = std::find(config_.eos_token_ids.begin(), config_.eos_token_ids.end(),
                                   token) != config_.eos_token_ids.end();
        if (eos || index + 1 == max_new_tokens)
            break;
        step(token, position++, true, logits);
    }
    const auto decode_end = Clock::now();
    std::vector<std::int32_t> decodable;
    decodable.reserve(generated.size());
    const auto tok_vocab = tokenizer_->vocab_size();
    for (const auto id : generated) {
        if (id >= 0 && id < tok_vocab)
            decodable.push_back(id);
    }
    TextResult result(tokenizer_->decode(decodable), generated,
                      elapsed_ms(prefill_start, decode_start),
                      elapsed_ms(decode_start, decode_end));
    result.setup_ms = elapsed_ms(setup_start, prefill_start);
    return result;
}

} // namespace trtmc::glm4_moe
