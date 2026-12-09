/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/deplot/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace trtmc::deplot {
namespace {

using internal::ConfigKind;
const internal::ConfigField fields[] = {
    {"max_new_tokens", ConfigKind::I64, std::nullopt,
     "Maximum generated tokens; nonpositive selects min(128, decoder capacity)."},
    {"eos_token_id", ConfigKind::I64, std::nullopt,
     "A negative or omitted stop token selects the bundle EOS."},
    {"generation_mode", ConfigKind::String, std::string_view{"auto"},
     "Both auto and raw use the fixed chart prompt."},
    {"top_k", ConfigKind::I64, std::int64_t{1}, "Greedy generation requires one candidate."},
    {"repetition_penalty", ConfigKind::F64, 1.0,
     "Greedy decoding requires a neutral repetition penalty."},
    {"use_chat_template", ConfigKind::Bool, false, "The fixed chart question requires false."},
    {"temperature", ConfigKind::F64, 1.0,
     "Nonnegative temperature. Greedy argmax is deterministic."},
    {"top_p", ConfigKind::F64, 1.0, "Probability cutoff in [0,1]. Greedy argmax is deterministic."},
    {"min_p", ConfigKind::F64, 0.0, "Probability cutoff in [0,1]. Greedy argmax is deterministic."},
    {"seed", ConfigKind::I64, std::int64_t{-1}, "Greedy decoding does not sample."},
};

std::int32_t integer_option(internal::ConfigView config, std::string_view key,
                            std::int32_t fallback) {
    const auto value = internal::config_get<std::int64_t>(config, fields, key).value_or(fallback);
    if (value < std::numeric_limits<std::int32_t>::min() ||
        value > std::numeric_limits<std::int32_t>::max())
        throw internal::ConfigError("deplot " + std::string(key) +
                                    " must fit in a signed 32-bit integer");
    return static_cast<std::int32_t>(value);
}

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
    if (found == output.end() || found->second.shape != shape ||
        found->second.dtype != DType::kFloat32 || !found->second.data)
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
    : encoder_(std::move(encoder)), decoder_(std::move(decoder)), tokenizer_(std::move(tokenizer)),
      config_(std::move(config)) {
    if (!encoder_ || !encoder_->ok() || !decoder_ || !decoder_->ok() || !tokenizer_ ||
        config_.fixed_prompt.empty() || config_.decoder_capacity <= 0 || config_.num_layers <= 0 ||
        config_.kv_width <= 0 || config_.vocab_size <= 0 || config_.decoder_start_token_id < 0 ||
        config_.decoder_start_token_id >= config_.vocab_size || config_.eos_token_id < 0 ||
        config_.eos_token_id >= config_.vocab_size)
        throw std::invalid_argument("deplot invalid runtime geometry");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImagesTextToText>(*this, fields)};
}

TextResult Pipeline::run(const internal::ImagesTextToTextRequest& request,
                         internal::ConfigView config) {
    if (!request.tools.empty() || request.messages.size() != 1 || !request.messages.data() ||
        request.messages[0].role != internal::MessageRole::User)
        throw std::invalid_argument("deplot requires one user chart message without tools");
    const auto parts = request.messages[0].parts;
    if (!parts.data() || parts.size() != 2)
        throw std::invalid_argument("deplot requires one chart image and one question text part");
    const internal::ImageView* image = nullptr;
    const internal::TextPartView* question = nullptr;
    for (const auto& part : parts) {
        if (const auto* chart = std::get_if<internal::ImageView>(&part); chart && !image)
            image = chart;
        else if (const auto* text = std::get_if<internal::TextPartView>(&part); text && !question)
            question = text;
        else
            throw std::invalid_argument(
                "deplot requires one chart image and one question text part");
    }
    if (!image || !image->data || image->format != internal::ImageFormat::Float32 ||
        image->channels != 3 || !image->height || !image->width || image->height > 8192 ||
        image->width > 8192 ||
        image->byte_size !=
            static_cast<std::uint64_t>(image->height) * image->width * 3 * sizeof(float))
        throw std::invalid_argument("deplot requires one contiguous float32 RGB chart image");
    if (!question || (!question->text.empty() && question->text != config_.fixed_prompt))
        throw std::invalid_argument("deplot requires the published chart question");
    internal::validate_config(fields, config);
    const auto mode = *internal::config_get<std::string_view>(config, fields, "generation_mode");
    if ((mode != "auto" && mode != "raw") ||
        internal::config_get<std::int64_t>(config, fields, "top_k") != 1 ||
        internal::config_get<double>(config, fields, "repetition_penalty") != 1.0 ||
        internal::config_get<bool>(config, fields, "use_chat_template") != false)
        throw internal::ConfigError("deplot requires greedy chart-to-table generation");
    const auto temp = *internal::config_get<double>(config, fields, "temperature");
    const auto top_p = *internal::config_get<double>(config, fields, "top_p");
    const auto min_p = *internal::config_get<double>(config, fields, "min_p");
    if (!std::isfinite(temp) || temp < 0 || !(top_p >= 0 && top_p <= 1) ||
        !(min_p >= 0 && min_p <= 1))
        throw internal::ConfigError(
            "deplot requires finite nonnegative temperature and cutoffs in [0,1]");
    const auto default_limit = std::min(128, config_.decoder_capacity);
    (void)integer_option(config, "seed", -1); // Greedy decoding never samples.
    const auto requested = integer_option(config, "max_new_tokens", default_limit);
    const auto limit = requested > 0 ? requested : default_limit;
    const auto override_eos = integer_option(config, "eos_token_id", -1);
    const auto eos = override_eos >= 0 ? override_eos : config_.eos_token_id;
    if (limit > config_.decoder_capacity || eos >= config_.vocab_size)
        throw internal::ConfigError("deplot invalid generation length or EOS override");
    auto features = preprocess(static_cast<const float*>(image->data), image->height, image->width,
                               config_.preprocessing);
    const auto patches = config_.preprocessing.max_patches;
    const auto patch_width =
        config_.preprocessing.patch_size * config_.preprocessing.patch_size * 3 + 2;
    const std::lock_guard<std::mutex> lock(mutex_);
    encoder_->forward_async(
        {{"flattened_patches", tensor(features.patches.data(), {patches, patch_width})},
         {"source_mask", tensor(features.mask.data(), {patches})}});
    if (const auto status = cudaStreamSynchronize(encoder_->stream()); status != cudaSuccess)
        throw std::runtime_error(std::string("deplot encoder failed: ") +
                                 cudaGetErrorString(status));
    const auto count = static_cast<std::size_t>(config_.decoder_capacity) * config_.kv_width;
    std::vector<std::vector<float>> keys(config_.num_layers, std::vector<float>(count));
    std::vector<std::vector<float>> values(config_.num_layers, std::vector<float>(count));
    const std::vector<std::int64_t> cross_shape{patches, config_.kv_width};
    for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
        const auto suffix = std::to_string(layer);
        for (const auto& name : {"cross_k_" + suffix, "cross_v_" + suffix}) {
            auto* address = encoder_->device_ptr(name);
            if (!address || encoder_->tensor_dtype(name) != DType::kFloat32 ||
                encoder_->tensor_shape(name) != cross_shape ||
                decoder_->tensor_shape(name) != cross_shape ||
                decoder_->tensor_dtype(name) != DType::kFloat32)
                throw std::runtime_error("deplot invalid device cross-attention state: " + name);
            decoder_->bind_external(name, address);
        }
    }
    TextResult result;
    std::int32_t token = config_.decoder_start_token_id;
    for (std::int32_t position = 0; position < limit; ++position) {
        TensorMap inputs{{"input_ids", tensor(&token, {1}, DType::kInt32)},
                         {"position", tensor(&position, {1}, DType::kInt32)},
                         {"source_mask", tensor(features.mask.data(), {patches})}};
        for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
            const auto suffix = std::to_string(layer);
            inputs["past_k_" + suffix] =
                tensor(keys[layer].data(), {config_.decoder_capacity, config_.kv_width});
            inputs["past_v_" + suffix] =
                tensor(values[layer].data(), {config_.decoder_capacity, config_.kv_width});
        }
        const auto output = decoder_->forward(inputs);
        const auto logits = copy(output, "logits", {1, config_.vocab_size});
        token = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                          logits.begin());
        result.token_ids.push_back(token);
        if (token == eos)
            break;
        for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
            keys[layer] = copy(output, "present_k_" + std::to_string(layer),
                               {config_.decoder_capacity, config_.kv_width});
            values[layer] = copy(output, "present_v_" + std::to_string(layer),
                                 {config_.decoder_capacity, config_.kv_width});
        }
    }
    result.text = tokenizer_->decode(result.token_ids);
    return result;
}

} // namespace trtmc::deplot
