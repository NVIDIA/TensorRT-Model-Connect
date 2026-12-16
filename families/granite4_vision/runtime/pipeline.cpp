/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/granite4_vision/runtime/pipeline.h"

#include "families/granite4_vision/runtime/preprocess.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace trtmc::granite4_vision {
namespace {
Tensor tensor(void* data, std::vector<std::int64_t> shape, DType dtype = DType::kFloat32) {
    Tensor value;
    value.data = data;
    value.shape = std::move(shape);
    value.dtype = dtype;
    return value;
}
std::vector<float> output(const TensorMap& outputs, const char* name,
                          const std::vector<std::int64_t>& shape) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != shape)
        throw std::runtime_error(std::string("granite4_vision invalid engine output: ") + name);
    if (reinterpret_cast<std::uintptr_t>(found->second.data) % alignof(float))
        throw std::runtime_error("granite4_vision unaligned engine output");
    const auto* first = static_cast<const float*>(found->second.data);
    std::vector<float> values(first, first + found->second.numel());
    if (!std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error(std::string("granite4_vision nonfinite engine output: ") + name);
    return values;
}
constexpr std::size_t kMaximumPromptBytes = 8 * 1024;
using internal::ConfigKind;
const internal::ConfigField fields[] = {
    {"max_new_tokens", ConfigKind::I64, std::int64_t{128},
     "Positive new token budget within the 512-token sequence profile"},
    {"temperature", ConfigKind::F64, 1.0, "Greedy decoder requires temperature 1"},
    {"top_k", ConfigKind::I64, std::int64_t{1}, "Greedy decoder requires top-k 1"},
    {"top_p", ConfigKind::F64, 1.0, "Greedy decoder requires top-p 1"},
    {"min_p", ConfigKind::F64, 0.0, "Greedy decoder requires min-p 0"},
    {"repetition_penalty", ConfigKind::F64, 1.0,
     "The decoder requires a neutral repetition penalty"},
    {"seed", ConfigKind::I64, std::int64_t{-1},
     "Signed 32-bit seed accepted by the deterministic decoder"},
    {"eos_token_id", ConfigKind::I64, std::int64_t{-1},
     "Use the checkpoint EOS or -1 for the default"},
    {"generation_mode", ConfigKind::String, std::string_view{"auto"}, "Accepts auto or chat"},
    {"use_chat_template", ConfigKind::Bool, false,
     "The family always renders its fixed one-turn image chat template"},
    {"enable_thinking", ConfigKind::Bool, true,
     "Compatibility flag for the fixed one-turn chat template"},
    {"system_prompt", ConfigKind::String, std::string_view{},
     "The fixed checkpoint template requires an empty override"},
};
TextGenerationConfig controls(internal::ConfigView options) {
    internal::validate_config(fields, options);
    auto integer = [&](std::string_view name) {
        const auto value = *internal::config_get<int64_t>(options, fields, name);
        if (value < INT32_MIN || value > INT32_MAX)
            throw internal::ConfigError(std::string(name) + " must fit a signed 32-bit integer");
        return static_cast<int32_t>(value);
    };
    auto number = [&](std::string_view name) {
        return *internal::config_get<double>(options, fields, name);
    };
    if (number("temperature") != 1 || integer("top_k") != 1 || number("top_p") != 1 ||
        number("min_p") != 0 || number("repetition_penalty") != 1)
        throw internal::ConfigError("granite4_vision requires its greedy generation settings");
    TextGenerationConfig cfg;
    cfg.max_new_tokens = integer("max_new_tokens");
    if (cfg.max_new_tokens <= 0 || cfg.max_new_tokens >= 512)
        throw internal::ConfigError(
            "granite4_vision requires a generation budget between 1 and 511");
    cfg.eos_token_id = integer("eos_token_id");
    cfg.seed = integer("seed");
    const auto mode = *internal::config_get<std::string_view>(options, fields, "generation_mode");
    if ((mode != "auto" && mode != "chat") ||
        (cfg.eos_token_id != -1 && cfg.eos_token_id != 100257) ||
        !internal::config_get<std::string_view>(options, fields, "system_prompt")->empty())
        throw internal::ConfigError(
            "granite4_vision requires its checkpoint chat template and EOS");
    cfg.text_generation_mode = mode;
    cfg.use_chat_template = *internal::config_get<bool>(options, fields, "use_chat_template");
    cfg.enable_thinking = *internal::config_get<bool>(options, fields, "enable_thinking");
    return cfg;
}

template <class T>
bool aligned(const T* p) {
    return p && reinterpret_cast<std::uintptr_t>(p) % alignof(T) == 0;
}
} // namespace
Pipeline::Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> text,
                   Tokenizer tokenizer, Config config)
    : vision_(std::move(vision)), text_(std::move(text)), tokenizer_(std::move(tokenizer)),
      config_(std::move(config)) {
    if (!vision_ || !vision_->ok() || !text_ || !text_->ok() || config_.capacity != 512 ||
        config_.hidden_size <= 0 || config_.vocab_size != 100352 ||
        config_.image_token_id != 100266 || config_.eos_token_id != 100257 ||
        config_.feature_layers != std::vector<int>{9, 6, 3, 0, 12, 15, 18, 21} ||
        config_.mean.size() != 3 || config_.standard_deviation.size() != 3)
        throw std::invalid_argument("granite4_vision invalid engine or multimodal geometry");
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImagesTextToText>(*this, fields)};
}
TextResult Pipeline::run(const internal::ImagesTextToTextRequest& request,
                         internal::ConfigView options) {
    auto cfg = controls(options);
    const auto messages = request.messages;
    if (!request.tools.empty() || messages.size() != 1 || !aligned(messages.data()))
        throw std::invalid_argument("granite4_vision requires one user message without tools");
    const auto& user = messages[0];
    if (user.role != internal::MessageRole::User || user.parts.size() != 2 ||
        !aligned(user.parts.data()))
        throw std::invalid_argument(
            "granite4_vision requires one user image followed by its instruction");
    const auto* image = std::get_if<internal::ImageView>(&user.parts[0]);
    const auto* prompt = std::get_if<internal::TextPartView>(&user.parts[1]);
    constexpr size_t count = 384 * 384 * 3;
    if (!prompt || (!prompt->text.empty() && !prompt->text.data()) || !image || !image->data ||
        image->height != 384 || image->width != 384 || image->channels != 3)
        throw std::invalid_argument(
            "granite4_vision requires one 384x384 RGB image followed by text");
    if (prompt->text.size() > kMaximumPromptBytes)
        throw std::invalid_argument("granite4_vision prompt exceeds 8192 bytes");
    if (image->format == internal::ImageFormat::Float32 &&
        image->byte_size == count * sizeof(float) &&
        aligned(static_cast<const float*>(image->data)))
        return generate(std::string(prompt->text), static_cast<const float*>(image->data), 384, 384,
                        cfg);
    if (image->format != internal::ImageFormat::UInt8 || image->byte_size != count)
        throw std::invalid_argument("granite4_vision requires packed bytes or aligned float32 RGB");
    const auto* bytes = static_cast<const uint8_t*>(image->data);
    std::vector<float> pixels(count);
    std::transform(bytes, bytes + count, pixels.begin(),
                   [](uint8_t value) { return value / 255.0F; });
    return generate(std::string(prompt->text), pixels.data(), 384, 384, cfg);
}
TextResult Pipeline::generate(const std::string& prompt, const float* pixels, int height, int width,
                              const TextGenerationConfig& request) {
    if (request.top_k != 1 || request.top_p != 1 || request.min_p != 0 ||
        request.temperature != 1 || request.repetition_penalty != 1 ||
        !request.system_prompt.empty() || !request.lora_adapter_id.empty() ||
        request.source_language_token_id >= 0 || request.forced_bos_token_id >= 0 ||
        (request.text_generation_mode != "auto" && request.text_generation_mode != "chat") ||
        (request.eos_token_id != -1 && request.eos_token_id != config_.eos_token_id) ||
        request.block_length != 0 || request.confidence_threshold != -1 ||
        request.stop_on_boxed_answer || request.guidance_scale != -1 || request.cfg_scale != -1 ||
        request.num_steps != -1 || request.sde_gamma != -1 || !request.initial_latents.empty() ||
        !request.condition_latents.empty() || !request.condition_mask.empty() ||
        !request.sampling_steps.empty() || !request.sde_noises.empty())
        throw std::invalid_argument(
            "granite4_vision supports one-turn image-conditioned greedy chat");
    if (prompt.size() > kMaximumPromptBytes || request.max_new_tokens <= 0 ||
        request.max_new_tokens >= config_.capacity)
        throw std::invalid_argument(
            "granite4_vision prompt or generation budget exceeds its profile");
    auto ids = tokenizer_.encode_prompt(prompt);
    if (ids.size() > static_cast<std::size_t>(config_.capacity - request.max_new_tokens))
        throw std::invalid_argument(
            "granite4_vision prompt and generation exceed the bundle sequence capacity");
    if (std::any_of(ids.begin(), ids.end(),
                    [this](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("granite4_vision token outside decoder vocabulary");
    if (std::count(ids.begin(), ids.end(), config_.image_token_id) != 300)
        throw std::invalid_argument("granite4_vision requires exactly 300 image placeholders");
    auto prepared = preprocess(pixels, height, width, config_.mean, config_.standard_deviation);
    const std::lock_guard lock(generation_mutex_);
    const auto encoded =
        vision_->forward({{"pixel_values", tensor(prepared.data(), {2, 3, 384, 384})}});
    std::vector<std::vector<float>> features;
    for (int layer : config_.feature_layers) {
        const auto name = "features_" + std::to_string(layer);
        features.push_back(output(encoded, name.c_str(), {1, 300, config_.hidden_size}));
    }
    TextResult result;
    for (int step = 0; step < request.max_new_tokens; ++step) {
        std::vector<std::int32_t> input(config_.capacity, 0), positions(config_.capacity, 0);
        std::copy(ids.begin(), ids.end(), input.begin());
        int visual = 0;
        for (std::size_t i = 0; i < ids.size(); ++i)
            if (input[i] == config_.image_token_id)
                positions[i] = visual++;
        std::int32_t last = static_cast<std::int32_t>(ids.size()) - 1;
        TensorMap inputs{
            {"input_ids", tensor(input.data(), {1, config_.capacity}, DType::kInt32)},
            {"image_indices", tensor(positions.data(), {1, config_.capacity}, DType::kInt32)},
            {"last_index", tensor(&last, {1}, DType::kInt32)}};
        for (std::size_t i = 0; i < features.size(); ++i)
            inputs["features_" + std::to_string(config_.feature_layers[i])] =
                tensor(features[i].data(), {300, config_.hidden_size});
        auto logits = output(text_->forward(inputs), "logits", {1, 1, config_.vocab_size});
        logits[config_.image_token_id] = -std::numeric_limits<float>::infinity();
        const auto id = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                                  logits.begin());
        result.token_ids.push_back(id);
        if (id == config_.eos_token_id)
            break;
        ids.push_back(id);
    }
    result.text = tokenizer_.decode(result.token_ids);
    return result;
}
} // namespace trtmc::granite4_vision
