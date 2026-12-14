/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/deepseek_vl_hybrid/runtime/pipeline.h"

#include "families/deepseek_vl_hybrid/runtime/submission.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace trtmc::deepseek_vl_hybrid {
namespace {

Span<const internal::ConfigField> fields() {
    static const std::vector<internal::ConfigField> result{
        {"max_new_tokens", internal::ConfigKind::I64, std::nullopt,
         "Maximum generated tokens including EOS; default from the checkpoint bundle."},
        {"temperature", internal::ConfigKind::F64, internal::ConfigValue{0.0},
         "Only deterministic greedy generation (0) is supported."},
    };
    return {result.data(), result.size()};
}

struct Input {
    const internal::ImageView* image = nullptr;
    std::string question;
};

Input request_input(const internal::ImagesTextToTextRequest& request) {
    if (!request.tools.empty() || request.messages.size() != 1 ||
        request.messages[0].role != internal::MessageRole::User)
        throw std::invalid_argument("DeepSeek-VL Hybrid requires one user message without tools");
    Input input;
    for (const auto& part : request.messages[0].parts) {
        if (const auto* image = std::get_if<internal::ImageView>(&part)) {
            if (input.image)
                throw std::invalid_argument("DeepSeek-VL Hybrid supports exactly one image");
            input.image = image;
        } else if (const auto* text = std::get_if<internal::TextPartView>(&part)) {
            if (text->text.size() + input.question.size() >= 8000)
                throw std::invalid_argument("DeepSeek-VL Hybrid question exceeds the byte limit");
            if (!input.image)
                throw std::invalid_argument("DeepSeek-VL Hybrid requires the image before text");
            if (!input.question.empty())
                input.question += ' ';
            input.question += text->text;
        } else {
            throw std::invalid_argument(
                "DeepSeek-VL Hybrid does not accept reasoning or tool input");
        }
    }
    if (!input.image)
        throw std::invalid_argument("DeepSeek-VL Hybrid requires an image");
    return input;
}

std::vector<float> output(const TensorMap& outputs, const char* name,
                          const std::vector<std::int64_t>& shape) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || found->second.dtype != DType::kFloat32 ||
        found->second.shape != shape || (!found->second.data && found->second.numel()))
        throw std::runtime_error(
            std::string("DeepSeek-VL Hybrid engine output violates its contract: ") + name);
    const auto* data = static_cast<const float*>(found->second.data);
    std::vector<float> result(data, data + found->second.numel());
    if (!std::all_of(result.begin(), result.end(),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("DeepSeek-VL Hybrid engine output contains nonfinite values");
    return result;
}

void checked_copy(void* output, const void* input, std::size_t bytes, cudaMemcpyKind kind,
                  cudaStream_t stream) {
    if (!output || !input)
        throw std::runtime_error("DeepSeek-VL Hybrid decoder buffer is missing");
    const auto status = cudaMemcpyAsync(output, input, bytes, kind, stream);
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("DeepSeek-VL Hybrid decoder copy failed: ") +
                                 cudaGetErrorString(status));
}

double milliseconds(std::chrono::steady_clock::time_point begin,
                    std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> decoder,
                   std::vector<float> embedding, Tokenizer tokenizer, RuntimeConfig config)
    : vision_(std::move(vision)), decoder_(std::move(decoder)), embedding_(std::move(embedding)),
      tokenizer_(std::move(tokenizer)), config_(std::move(config)) {
    if (embedding_.size() != static_cast<std::size_t>(kHiddenSize) * kVocabularySize)
        throw std::invalid_argument("DeepSeek-VL Hybrid embedding shape is invalid");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImagesTextToText>(*this, fields())};
}

std::vector<float> Pipeline::embed(std::int32_t id) const {
    if (id < 0 || id >= kVocabularySize)
        throw std::invalid_argument("DeepSeek-VL Hybrid input token is outside the vocabulary");
    const auto begin = embedding_.begin() + static_cast<std::size_t>(id) * kHiddenSize;
    return {begin, begin + kHiddenSize};
}

std::vector<float> Pipeline::prompt(const internal::ImageView& image,
                                    const std::vector<std::int32_t>& ids) {
    auto pixels = preprocess(image);
    const auto vision = submit(
        vision_,
        TensorMap{
            {"pixel_values", {pixels.low.data(), {1, 3, kLowSize, kLowSize}, DType::kFloat32}},
            {"high_res_pixel_values",
             {pixels.high.data(), {1, 3, kHighSize, kHighSize}, DType::kFloat32}},
        });
    const auto features = output(vision, "image_features", {kImageTokens, kHiddenSize});
    std::vector<float> embeddings;
    embeddings.reserve(ids.size() * kHiddenSize);
    std::size_t image_row = 0;
    for (const auto id : ids) {
        if (id == kImageTokenId) {
            const auto start = features.begin() + image_row++ * kHiddenSize;
            embeddings.insert(embeddings.end(), start, start + kHiddenSize);
        } else {
            const auto start = embedding_.begin() + static_cast<std::size_t>(id) * kHiddenSize;
            embeddings.insert(embeddings.end(), start, start + kHiddenSize);
        }
    }
    return embeddings;
}

std::vector<float> Pipeline::decode(const std::vector<float>& embedding, std::int32_t& cached) {
    if (embedding.empty() || embedding.size() % static_cast<std::size_t>(kHiddenSize))
        throw std::invalid_argument("DeepSeek-VL Hybrid decoder embedding shape is invalid");
    const auto length = static_cast<std::int32_t>(embedding.size() / kHiddenSize);
    if (cached < 0 || length > config_.max_sequence_length - cached)
        throw std::invalid_argument(
            "DeepSeek-VL Hybrid decoder input exceeds the bundle sequence capacity");
    std::vector<std::int32_t> positions(static_cast<std::size_t>(length));
    std::iota(positions.begin(), positions.end(), cached);
    const auto total = cached + length;
    std::vector<float> mask(static_cast<std::size_t>(length) * total, 0.0F);
    for (std::int32_t row = 0; row < length; ++row)
        std::fill(mask.begin() + static_cast<std::size_t>(row) * total + cached + row + 1,
                  mask.begin() + static_cast<std::size_t>(row + 1) * total, -1.0e30F);
    const std::vector<std::int64_t> cache_shape{kLayers, kHeads, cached, kHeadSize};
    // Null host data updates the runtime K/V shape without transferring cache data from the host.
    const TensorMap inputs{
        {"inputs_embeds",
         {const_cast<float*>(embedding.data()), {length, kHiddenSize}, DType::kFloat32}},
        {"position_ids", {positions.data(), {length}, DType::kInt32}},
        {"attention_mask", {mask.data(), {length, total}, DType::kFloat32}},
        {"past_key", {nullptr, cache_shape, DType::kFloat32}},
        {"past_value", {nullptr, cache_shape, DType::kFloat32}},
    };
    std::vector<float> logits(kVocabularySize);
    const auto stream = decoder_->stream();
    try {
        if (cached > 0) {
            const auto bytes =
                static_cast<std::size_t>(kLayers) * kHeads * cached * kHeadSize * sizeof(float);
            checked_copy(decoder_->device_ptr("past_key"), decoder_->device_ptr("present_key"),
                         bytes, cudaMemcpyDeviceToDevice, stream);
            checked_copy(decoder_->device_ptr("past_value"), decoder_->device_ptr("present_value"),
                         bytes, cudaMemcpyDeviceToDevice, stream);
        }
        decoder_->forward_async(inputs);
        checked_copy(logits.data(), decoder_->device_ptr("logits"), logits.size() * sizeof(float),
                     cudaMemcpyDeviceToHost, stream);
        decoder_->sync();
    } catch (...) {
        try {
            decoder_->sync();
        } catch (...) {
            // Drain accepted work before retiring a failed context.
        }
        decoder_.reset();
        throw;
    }
    if (!std::all_of(logits.begin(), logits.end(),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("DeepSeek-VL Hybrid decoder logits contain nonfinite values");
    cached = total;
    return logits;
}

TextResult Pipeline::run(const internal::ImagesTextToTextRequest& request,
                         internal::ConfigView supplied) {
    internal::validate_config(fields(), supplied);
    const auto requested = internal::config_get<std::int64_t>(supplied, fields(), "max_new_tokens");
    const auto temperature =
        internal::config_get<double>(supplied, fields(), "temperature").value();
    if (!std::isfinite(temperature) || temperature != 0 || (requested && *requested <= 0))
        throw std::invalid_argument(
            "DeepSeek-VL Hybrid requires greedy generation and a positive token budget");
    const auto input = request_input(request);
    const auto limit = static_cast<std::size_t>(config_.max_sequence_length - 1);
    auto tokens_in = tokenizer_.encode(config_.prompt_prefix, limit - kImageTokens - 1);
    tokens_in.insert(tokens_in.begin(), kBosToken);
    tokens_in.insert(tokens_in.end(), kImageTokens, kImageTokenId);
    const auto tail =
        tokenizer_.encode(std::string(rstrip_unicode(input.question)) + config_.prompt_suffix,
                          limit - tokens_in.size());
    tokens_in.insert(tokens_in.end(), tail.begin(), tail.end());
    const auto remaining =
        config_.max_sequence_length - static_cast<std::int32_t>(tokens_in.size());
    const auto maximum = requested.value_or(std::min<std::int64_t>(128, remaining));
    if (maximum > remaining)
        throw std::invalid_argument("DeepSeek-VL Hybrid output exceeds the remaining context");
    const std::lock_guard lock(run_mutex_);
    if (!vision_ || !decoder_)
        throw std::runtime_error(
            "DeepSeek-VL Hybrid requires reloading the model after a failed submission");
    const auto started = std::chrono::steady_clock::now();
    auto prepared = prompt(*input.image, tokens_in);
    std::int32_t cached = 0;
    auto logits = decode(prepared, cached);
    const auto prefilled = std::chrono::steady_clock::now();
    std::vector<std::int32_t> tokens;
    for (std::int64_t index = 0; index < maximum; ++index) {
        const auto token = static_cast<std::int32_t>(
            std::max_element(logits.begin(), logits.end()) - logits.begin());
        tokens.push_back(token);
        if (token == kEosToken || index + 1 == maximum)
            break;
        logits = decode(embed(token), cached);
    }
    const auto finished = std::chrono::steady_clock::now();
    return {tokenizer_.decode(tokens), tokens, milliseconds(started, prefilled),
            milliseconds(prefilled, finished)};
}

} // namespace trtmc::deepseek_vl_hybrid
