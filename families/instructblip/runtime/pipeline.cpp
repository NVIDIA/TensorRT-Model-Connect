/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/instructblip/runtime/pipeline.h"

#include <algorithm>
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

std::vector<float> copy(const TensorMap& output, const std::string& name,
                        const std::vector<std::int64_t>& shape) {
    const auto found = output.find(name);
    if (found == output.end() || found->second.shape != shape ||
        found->second.dtype != DType::kFloat32 || !found->second.data)
        throw std::runtime_error("instructblip invalid engine output: " + name);
    const auto* start = static_cast<const float*>(found->second.data);
    std::vector<float> result(start, start + found->second.numel());
    if (!std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("instructblip nonfinite engine output: " + name);
    return result;
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
                   std::unique_ptr<ITokenizer> text, std::unique_ptr<ITokenizer> instruction, Config config)
    : encoder_(std::move(encoder)), decoder_(std::move(decoder)), text_(std::move(text)),
      instruction_(std::move(instruction)), config_(std::move(config)) {
    const auto& c = config_;
    if (!encoder_ || !encoder_->ok() || !decoder_ || !decoder_->ok() || !text_ || !instruction_ ||
        c.num_queries <= 0 || c.source_capacity <= c.num_queries || c.qformer_capacity < 2 ||
        c.decoder_capacity <= 0 || c.num_layers <= 0 || c.kv_width <= 0 || c.vocab_size <= 0 ||
        c.decoder_start_token_id < 0 || c.decoder_start_token_id >= c.vocab_size ||
        c.eos_token_id < 0 || c.eos_token_id >= c.vocab_size || c.pad_token_id < 0 || c.pad_token_id >= c.vocab_size)
        throw std::invalid_argument("instructblip invalid runtime geometry");
}

TextResult Pipeline::generate(const std::string& prompt, const float* image_pixels,
                              std::int32_t height, std::int32_t width,
                              const TextGenerationConfig& request) {
    if (request.top_k != 1 || request.repetition_penalty != 1.0F || request.use_chat_template ||
        !request.system_prompt.empty() || !request.lora_adapter_id.empty() ||
        request.source_language_token_id >= 0 || request.forced_bos_token_id >= 0 ||
        (request.text_generation_mode != "auto" && request.text_generation_mode != "raw"))
        throw std::invalid_argument("instructblip supports image-conditioned greedy generation");
    const auto limit = request.max_new_tokens > 0 ? request.max_new_tokens : 32;
    const auto eos = request.eos_token_id >= 0 ? request.eos_token_id : config_.eos_token_id;
    if (limit > config_.decoder_capacity || eos >= config_.vocab_size)
        throw std::invalid_argument("instructblip invalid generation length or EOS override");
    if (!image_pixels || height <= 0 || width <= 0 || height > 8192 || width > 8192)
        throw std::invalid_argument("instructblip requires a nonempty RGB image with dimensions at most 8192");
    if (!std::all_of(image_pixels, image_pixels + static_cast<std::size_t>(height) * width * 3,
                    [](float x) { return std::isfinite(x) && x >= 0 && x <= 1; }))
        throw std::invalid_argument("instructblip requires finite RGB pixels in [0, 1]");
    auto question = text_->encode(prompt);
    auto instruction = instruction_->encode(prompt);
    const auto text_capacity = config_.source_capacity - config_.num_queries;
    if (question.empty() || question.size() > static_cast<std::size_t>(text_capacity) ||
        instruction.empty() || instruction.size() > static_cast<std::size_t>(config_.qformer_capacity))
        throw std::invalid_argument("instructblip instruction exceeds the bundle prompt capacity");
    const auto image_token = text_->id_for_token("<image>");
    if (std::any_of(question.begin(), question.end(), [this, image_token](auto id) {
            return id < 0 || id >= config_.vocab_size || id == image_token; }))
        throw std::invalid_argument("instructblip prompt contains invalid or reserved image tokens");
    std::vector<float> source_mask(config_.source_capacity), qformer_mask(config_.qformer_capacity);
    std::fill_n(source_mask.begin(), config_.num_queries + question.size(), 1.0F);
    std::fill_n(qformer_mask.begin(), instruction.size(), 1.0F);
    question.resize(text_capacity, config_.pad_token_id);
    instruction.resize(config_.qformer_capacity, 0);
    auto pixels = preprocess_instructblip_image(image_pixels, height, width, config_.preprocessing);
    const auto size = config_.preprocessing.input_image_h;
    auto encoded = encoder_->forward({
        {"pixel_values", tensor(pixels.data(), {1, 3, size, size})},
        {"qformer_ids", tensor(instruction.data(), {config_.qformer_capacity}, DType::kInt32)},
        {"qformer_mask", tensor(qformer_mask.data(), {config_.qformer_capacity})},
        {"text_ids", tensor(question.data(), {text_capacity}, DType::kInt32)},
        {"source_mask", tensor(source_mask.data(), {config_.source_capacity})}});
    std::vector<std::vector<float>> cross_k(config_.num_layers), cross_v(config_.num_layers);
    const auto cache_count = static_cast<std::size_t>(config_.decoder_capacity) * config_.kv_width;
    std::vector<std::vector<float>> keys(config_.num_layers, std::vector<float>(cache_count));
    std::vector<std::vector<float>> values(config_.num_layers, std::vector<float>(cache_count));
    for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
        cross_k[layer] = copy(encoded, "cross_k_" + std::to_string(layer), {config_.source_capacity, config_.kv_width});
        cross_v[layer] = copy(encoded, "cross_v_" + std::to_string(layer), {config_.source_capacity, config_.kv_width});
    }
    TextResult result;
    std::int32_t token = config_.decoder_start_token_id;
    for (std::int32_t position = 0; position < limit; ++position) {
        TensorMap inputs{{"input_ids", tensor(&token, {1}, DType::kInt32)},
            {"position", tensor(&position, {1}, DType::kInt32)},
            {"source_mask", tensor(source_mask.data(), {config_.source_capacity})}};
        for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
            const auto suffix = std::to_string(layer);
            inputs["cross_k_" + suffix] = tensor(cross_k[layer].data(), {config_.source_capacity, config_.kv_width});
            inputs["cross_v_" + suffix] = tensor(cross_v[layer].data(), {config_.source_capacity, config_.kv_width});
            inputs["past_k_" + suffix] = tensor(keys[layer].data(), {config_.decoder_capacity, config_.kv_width});
            inputs["past_v_" + suffix] = tensor(values[layer].data(), {config_.decoder_capacity, config_.kv_width});
        }
        const auto output = decoder_->forward(inputs);
        const auto logits = copy(output, "logits", {1, config_.vocab_size});
        token = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        result.token_ids.push_back(token);
        if (token == eos)
            break;
        for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
            keys[layer] = copy(output, "present_k_" + std::to_string(layer), {config_.decoder_capacity, config_.kv_width});
            values[layer] = copy(output, "present_v_" + std::to_string(layer), {config_.decoder_capacity, config_.kv_width});
        }
    }
    result.text = text_->decode(result.token_ids);
    return result;
}

} // namespace trtmc::instructblip
