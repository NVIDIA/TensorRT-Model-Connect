/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/git/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <stdexcept>

namespace trtmc::git {
namespace {
using internal::ConfigField;
using internal::ConfigKind;
const ConfigField fields[] = {
    {"max_new_tokens", ConfigKind::I64, std::nullopt,
     "Target token limit. Omitted or nonpositive uses min(16, text capacity minus one)."},
    {"eos_token_id", ConfigKind::I64, std::nullopt,
     "Stop token override; omitted or negative uses checkpoint SEP."},
    {"generation_mode", ConfigKind::String, std::string_view{"auto"},
     "Raw greedy captioning accepts auto or raw."},
    {"use_chat_template", ConfigKind::Bool, false, "Caption prefixes use no chat template."},
    {"top_k", ConfigKind::I64, std::int64_t{1}, "Greedy generation requires one candidate."},
    {"repetition_penalty", ConfigKind::F64, 1.0,
     "The checkpoint uses a neutral repetition penalty."},
    {"temperature", ConfigKind::F64, 1.0,
     "Nonnegative temperature; greedy decoding selects argmax."},
    {"top_p", ConfigKind::F64, 1.0, "Nucleus cutoff in [0,1]; greedy decoding selects argmax."},
    {"min_p", ConfigKind::F64, 0.0, "Probability cutoff in [0,1]; greedy decoding selects argmax."},
    {"seed", ConfigKind::I64, std::int64_t{-1},
     "Signed int32 seed; greedy output is deterministic."},
};
Tensor tensor(void* data, std::vector<std::int64_t> shape, DType dtype = DType::kFloat32) {
    Tensor value;
    value.data = data;
    value.shape = std::move(shape);
    value.dtype = dtype;
    return value;
}

std::vector<float> copy_output(const TensorMap& outputs, const std::string& name,
                               const std::vector<std::int64_t>& shape) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != shape ||
        reinterpret_cast<std::uintptr_t>(found->second.data) % alignof(float))
        throw std::runtime_error("git invalid engine output: " + name);
    const auto* values = static_cast<const float*>(found->second.data);
    std::vector<float> result(values, values + found->second.numel());
    if (!std::all_of(result.begin(), result.end(),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("git nonfinite engine output: " + name);
    return result;
}
} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> prefill,
                   std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
                   Config config)
    : vision_(std::move(vision)), prefill_(std::move(prefill)), decoder_(std::move(decoder)),
      tokenizer_(std::move(tokenizer)), config_(std::move(config)) {
    if (!vision_ || !vision_->ok() || !prefill_ || !prefill_->ok() || !decoder_ ||
        !decoder_->ok() || !tokenizer_ || config_.hidden_size <= 0 || config_.num_layers <= 0 ||
        config_.visual_tokens <= 0 || config_.max_sequence_length <= 1 ||
        config_.visual_tokens > INT32_MAX - config_.max_sequence_length ||
        config_.vocab_size <= 0 || config_.bos_token_id < 0 ||
        config_.bos_token_id >= config_.vocab_size || config_.eos_token_id < 0 ||
        config_.eos_token_id >= config_.vocab_size)
        throw std::invalid_argument("git invalid vision or decoder geometry");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImagesTextToText>(*this, fields)};
}

TextResult Pipeline::run(const internal::ImagesTextToTextRequest& request,
                         internal::ConfigView options) {
    if (!request.tools.empty() || request.messages.size() != 1 || !request.messages.data() ||
        request.messages[0].role != internal::MessageRole::User)
        throw std::invalid_argument("git requires one user image message without tools");
    const auto parts = request.messages[0].parts;
    if (parts.size() != 2 || !parts.data())
        throw std::invalid_argument("git requires one RGB image and one caption text part");
    const internal::ImageView* image = nullptr;
    const internal::TextPartView* text = nullptr;
    for (const auto& part : parts) {
        if (const auto* item = std::get_if<internal::ImageView>(&part); item && !image)
            image = item;
        else if (const auto* item = std::get_if<internal::TextPartView>(&part); item && !text)
            text = item;
        else
            throw std::invalid_argument("git supports one image and one raw caption text part");
    }
    if (!image || !image->data || image->channels != 3 || !image->height || !image->width ||
        image->height > INT32_MAX || image->width > INT32_MAX ||
        image->height > std::vector<float>().max_size() / image->width / 3)
        throw std::invalid_argument("git requires a nonempty, contiguous RGB image");
    const auto n = static_cast<std::size_t>(image->height) * image->width * 3;
    const auto height = static_cast<std::int32_t>(image->height),
               width = static_cast<std::int32_t>(image->width);
    if (!text)
        throw std::invalid_argument("git requires a caption text part, which may be empty");
    const auto prefix = text->text;
    if (prefix.size() > 16384)
        throw std::invalid_argument("git caption prefix exceeds the tokenizer byte budget");
    using internal::config_get;
    internal::validate_config(fields, options);
    const auto mode = *config_get<std::string_view>(options, fields, "generation_mode");
    const auto temperature = *config_get<double>(options, fields, "temperature");
    const auto top_p = *config_get<double>(options, fields, "top_p"),
               min_p = *config_get<double>(options, fields, "min_p");
    const auto seed = *config_get<std::int64_t>(options, fields, "seed");
    if ((mode != "auto" && mode != "raw") ||
        *config_get<bool>(options, fields, "use_chat_template") ||
        *config_get<std::int64_t>(options, fields, "top_k") != 1 ||
        *config_get<double>(options, fields, "repetition_penalty") != 1.0 ||
        !(temperature >= 0 && std::isfinite(temperature)) || !(top_p >= 0 && top_p <= 1) ||
        !(min_p >= 0 && min_p <= 1) || seed < INT32_MIN || seed > INT32_MAX)
        throw internal::ConfigError("git requires raw greedy image captioning");
    const auto capacity = config_.max_sequence_length;
    const auto default_limit = std::min(16, capacity - 1);
    const auto requested =
        config_get<std::int64_t>(options, fields, "max_new_tokens").value_or(default_limit);
    const auto override_eos =
        config_get<std::int64_t>(options, fields, "eos_token_id").value_or(-1);
    if (requested < INT32_MIN || requested > capacity || override_eos < INT32_MIN ||
        override_eos >= config_.vocab_size)
        throw internal::ConfigError(
            "git generation limit or EOS override is outside the bundle profile");
    const auto limit = requested > 0 ? static_cast<std::int32_t>(requested) : default_limit;
    const auto eos =
        override_eos >= 0 ? static_cast<std::int32_t>(override_eos) : config_.eos_token_id;
    auto ids = tokenizer_->encode(std::string(prefix));
    if (ids.size() < 2 || ids.front() != config_.bos_token_id || ids.back() != config_.eos_token_id)
        throw std::runtime_error("git tokenizer must frame its caption prefix with CLS and SEP");
    ids.pop_back();
    if (ids.size() > static_cast<std::size_t>(capacity - limit))
        throw std::invalid_argument("git request exceeds the bundle text capacity");
    if (std::any_of(ids.begin(), ids.end(),
                    [this](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("git invalid caption token ID");
    std::vector<float> normalized;
    const float* source = nullptr;
    if (image->format == internal::ImageFormat::Float32 && image->byte_size == n * sizeof(float) &&
        reinterpret_cast<std::uintptr_t>(image->data) % alignof(float) == 0) {
        source = static_cast<const float*>(image->data);
        if (!std::all_of(source, source + n, [](float v) { return v >= 0 && v <= 1; }))
            throw std::invalid_argument("git requires finite RGB pixels in [0,1]");
    } else if (image->format == internal::ImageFormat::UInt8 && image->byte_size == n) {
        const auto* bytes = static_cast<const std::uint8_t*>(image->data);
        normalized.reserve(n);
        std::transform(bytes, bytes + n, std::back_inserter(normalized),
                       [](std::uint8_t b) { return static_cast<float>(b) / 255.F; });
        source = normalized.data();
    } else
        throw std::invalid_argument("git RGB storage must match its FP32 or UInt8 dimensions");
    auto pixels = preprocess_git_image(source, height, width, config_.preprocess);
    auto features = copy_output(
        vision_->forward(
            {{"pixel_values", tensor(pixels.data(), {1, 3, config_.preprocess.input_image_h,
                                                     config_.preprocess.input_image_w})}}),
        "visual_features", {config_.visual_tokens, config_.hidden_size});
    const auto visual = prefill_->forward(
        {{"visual_features",
          tensor(features.data(), {config_.visual_tokens, config_.hidden_size})}});
    const auto total = config_.visual_tokens + capacity;
    const auto count = static_cast<std::size_t>(total) * config_.hidden_size;
    std::vector<std::vector<float>> keys(config_.num_layers, std::vector<float>(count));
    std::vector<std::vector<float>> values(config_.num_layers, std::vector<float>(count));
    for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
        const auto key = copy_output(visual, "visual_k_" + std::to_string(layer),
                                     {config_.visual_tokens, config_.hidden_size});
        const auto value = copy_output(visual, "visual_v_" + std::to_string(layer),
                                       {config_.visual_tokens, config_.hidden_size});
        std::copy(key.begin(), key.end(), keys[layer].begin());
        std::copy(value.begin(), value.end(), values[layer].begin());
    }
    std::int32_t position = 0;
    auto step = [&](std::int32_t token) {
        TensorMap inputs{{"input_ids", tensor(&token, {1}, DType::kInt32)},
                         {"position", tensor(&position, {1}, DType::kInt32)}};
        for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
            inputs["past_k_" + std::to_string(layer)] =
                tensor(keys[layer].data(), {total, config_.hidden_size});
            inputs["past_v_" + std::to_string(layer)] =
                tensor(values[layer].data(), {total, config_.hidden_size});
        }
        const auto outputs = decoder_->forward(inputs);
        for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
            keys[layer] = copy_output(outputs, "present_k_" + std::to_string(layer),
                                      {total, config_.hidden_size});
            values[layer] = copy_output(outputs, "present_v_" + std::to_string(layer),
                                        {total, config_.hidden_size});
        }
        ++position;
        return copy_output(outputs, "logits", {1, config_.vocab_size});
    };
    std::vector<float> logits;
    for (const auto id : ids)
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

} // namespace trtmc::git
