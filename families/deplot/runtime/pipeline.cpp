/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/deplot/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::deplot {
namespace {

Tensor tensor(void* data, std::vector<std::int64_t> shape, DType dtype = DType::kFloat32) {
    Tensor value;
    value.data = data;
    value.shape = std::move(shape);
    value.dtype = dtype;
    return value;
}

std::vector<float> copy(const TensorMap& output, const std::string& name,
                        const std::vector<std::int64_t>& shape) {
    const auto found = output.find(name);
    if (found == output.end() || found->second.shape != shape || found->second.dtype != DType::kFloat32 || !found->second.data)
        throw std::runtime_error("deplot invalid engine output: " + name);
    const auto* start = static_cast<const float*>(found->second.data);
    std::vector<float> result(start, start + found->second.numel());
    if (!std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("deplot nonfinite engine output: " + name);
    return result;
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
                   std::unique_ptr<ITokenizer> tokenizer, Config config)
    : encoder_(std::move(encoder)), decoder_(std::move(decoder)), tokenizer_(std::move(tokenizer)), config_(std::move(config)) {
    if (!encoder_ || !encoder_->ok() || !decoder_ || !decoder_->ok() || !tokenizer_ || config_.fixed_prompt.empty() ||
        config_.decoder_capacity <= 0 || config_.num_layers <= 0 || config_.kv_width <= 0 || config_.vocab_size <= 0 ||
        config_.decoder_start_token_id < 0 || config_.decoder_start_token_id >= config_.vocab_size ||
        config_.eos_token_id < 0 || config_.eos_token_id >= config_.vocab_size)
        throw std::invalid_argument("deplot invalid runtime geometry");
}

TextResult Pipeline::generate(const std::string& prompt, const float* pixels,
                              std::int32_t height, std::int32_t width, const TextGenerationConfig& request) {
    if ((!prompt.empty() && prompt != config_.fixed_prompt) || request.top_k != 1 ||
        request.repetition_penalty != 1.0F || request.use_chat_template || !request.system_prompt.empty() ||
        !request.lora_adapter_id.empty() || request.source_language_token_id >= 0 || request.forced_bos_token_id >= 0 ||
        (request.text_generation_mode != "auto" && request.text_generation_mode != "raw"))
        throw std::invalid_argument("deplot supports greedy chart-to-table generation with its published question");
    const auto limit = request.max_new_tokens > 0 ? request.max_new_tokens : 128;
    const auto eos = request.eos_token_id >= 0 ? request.eos_token_id : config_.eos_token_id;
    if (limit > config_.decoder_capacity || eos >= config_.vocab_size)
        throw std::invalid_argument("deplot invalid generation length or EOS override");
    auto features = preprocess(pixels, height, width, config_.preprocessing);
    const auto patches = config_.preprocessing.max_patches;
    const auto patch_width = config_.preprocessing.patch_size * config_.preprocessing.patch_size * 3 + 2;
    auto encoded = encoder_->forward({{"flattened_patches", tensor(features.patches.data(), {patches, patch_width})},
                                      {"source_mask", tensor(features.mask.data(), {patches})}});
    std::vector<std::vector<float>> cross_k(config_.num_layers), cross_v(config_.num_layers);
    const auto count = static_cast<std::size_t>(config_.decoder_capacity) * config_.kv_width;
    std::vector<std::vector<float>> keys(config_.num_layers, std::vector<float>(count));
    std::vector<std::vector<float>> values(config_.num_layers, std::vector<float>(count));
    for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
        cross_k[layer] = copy(encoded, "cross_k_" + std::to_string(layer), {patches, config_.kv_width});
        cross_v[layer] = copy(encoded, "cross_v_" + std::to_string(layer), {patches, config_.kv_width});
    }
    TextResult result;
    std::int32_t token = config_.decoder_start_token_id;
    for (std::int32_t position = 0; position < limit; ++position) {
        TensorMap inputs{{"input_ids", tensor(&token, {1}, DType::kInt32)},
            {"position", tensor(&position, {1}, DType::kInt32)}, {"source_mask", tensor(features.mask.data(), {patches})}};
        for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
            const auto suffix = std::to_string(layer);
            inputs["cross_k_" + suffix] = tensor(cross_k[layer].data(), {patches, config_.kv_width});
            inputs["cross_v_" + suffix] = tensor(cross_v[layer].data(), {patches, config_.kv_width});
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
    result.text = tokenizer_->decode(result.token_ids);
    return result;
}

} // namespace trtmc::deplot
