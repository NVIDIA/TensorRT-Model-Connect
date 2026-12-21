/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/glm4v/runtime/pipeline.h"

#include "families/glm4v/runtime/positions.h"
#include "families/glm4v/runtime/preprocess.h"
#include "trtmc/internal/config.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace trtmc::glm4v {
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
        throw std::runtime_error(std::string("glm4v invalid engine output: ") + name);
    if (reinterpret_cast<std::uintptr_t>(found->second.data) % alignof(float))
        throw std::runtime_error("glm4v unaligned engine output");
    const auto* first = static_cast<const float*>(found->second.data);
    std::vector<float> values(first, first + found->second.numel());
    if (!std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error(std::string("glm4v nonfinite engine output: ") + name);
    return values;
}
using internal::ConfigKind;
constexpr std::size_t kMaxTextBytes = 256 * 1024;
const internal::ConfigField fields[] = {
    {"fixed_image_height", ConfigKind::I64, std::int64_t{224},
     "Required height of the decoded RGB input."},
    {"fixed_image_width", ConfigKind::I64, std::int64_t{224},
     "Required width of the decoded RGB input."},
    {"max_new_tokens", ConfigKind::I64, std::int64_t{128},
     "Positive new token budget within the 256-token sequence profile"},
    {"temperature", ConfigKind::F64, 1.0, "Greedy decoder requires temperature 1"},
    {"top_k", ConfigKind::I64, std::int64_t{1}, "Greedy decoder requires top-k 1"},
    {"top_p", ConfigKind::F64, 1.0, "Greedy decoder requires top-p 1"},
    {"min_p", ConfigKind::F64, 0.0, "Greedy decoder requires min-p 0"},
    {"repetition_penalty", ConfigKind::F64, 1.0,
     "The decoder requires a neutral repetition penalty"},
    {"seed", ConfigKind::I64, std::int64_t{-1},
     "Signed 32-bit seed accepted by the deterministic decoder"},
    {"eos_token_id", ConfigKind::I64, std::int64_t{-1},
     "Use the four checkpoint EOS IDs or select one explicitly"},
    {"generation_mode", ConfigKind::String, std::string_view{"auto"}, "Accepts auto or raw"},
    {"use_chat_template", ConfigKind::Bool, false, "Render the checkpoint image chat template"},
    {"enable_thinking", ConfigKind::Bool, true,
     "The fixed checkpoint thinking template requires true"},
    {"system_prompt", ConfigKind::String, std::string_view{},
     "Optional system instruction for chat mode"},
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
        throw internal::ConfigError("glm4v requires its greedy generation settings");
    if (integer("fixed_image_height") != 224 || integer("fixed_image_width") != 224)
        throw internal::ConfigError("glm4v requires 224x224 input");
    TextGenerationConfig cfg;
    cfg.max_new_tokens = integer("max_new_tokens");
    cfg.eos_token_id = integer("eos_token_id");
    cfg.seed = integer("seed");
    const auto mode = *internal::config_get<std::string_view>(options, fields, "generation_mode");
    if (mode != "auto" && mode != "raw")
        throw internal::ConfigError("glm4v requires auto or raw generation");
    cfg.text_generation_mode = mode;
    cfg.use_chat_template = *internal::config_get<bool>(options, fields, "use_chat_template");
    cfg.enable_thinking = *internal::config_get<bool>(options, fields, "enable_thinking");
    if (!cfg.enable_thinking)
        throw internal::ConfigError("glm4v does not support disabling the thinking template");
    const auto system = *internal::config_get<std::string_view>(options, fields, "system_prompt");
    if (system.size() > kMaxTextBytes)
        throw internal::ConfigError("glm4v system prompt exceeds 256 KiB");
    cfg.system_prompt = system;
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
      config_(config) {
    if (!vision_ || !vision_->ok() || !text_ || !text_->ok() || config_.capacity != 256 ||
        config_.latent_queries != 64 || config_.hidden_size <= 0 || config_.vocab_size != 151552)
        throw std::invalid_argument("glm4v invalid engine or multimodal geometry");
}
std::pair<std::int32_t, std::int32_t> Pipeline::vision_input_shape() const noexcept {
    return {224, 224};
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImagesTextToText>(*this, fields)};
}
TextResult Pipeline::run(const internal::ImagesTextToTextRequest& request,
                         internal::ConfigView options) {
    auto cfg = controls(options);
    const auto messages = request.messages;
    if (!request.tools.empty() || (messages.size() != 1 && messages.size() != 2) ||
        !aligned(messages.data()))
        throw std::invalid_argument(
            "glm4v requires one image and instruction, optionally preceded by a system message");
    if (messages.size() == 2) {
        const auto& system = messages[0];
        if (system.role != internal::MessageRole::System || system.parts.size() != 1 ||
            !aligned(system.parts.data()))
            throw std::invalid_argument("glm4v requires one text part in the system message");
        const auto* text = std::get_if<internal::TextPartView>(&system.parts[0]);
        if (!text || text->text.size() > kMaxTextBytes ||
            (!text->text.empty() && !text->text.data()))
            throw std::invalid_argument("glm4v invalid system text");
        if ((!cfg.system_prompt.empty() && cfg.system_prompt != text->text) ||
            (!cfg.use_chat_template &&
             std::any_of(options.begin(), options.end(),
                         [](const auto& entry) { return entry.name == "use_chat_template"; })))
            throw internal::ConfigError("glm4v conflicting system message and chat options");
        cfg.use_chat_template = true;
        cfg.system_prompt = text->text;
    }
    const auto& user = messages[messages.size() - 1];
    if (user.role != internal::MessageRole::User || user.parts.size() != 2 ||
        !aligned(user.parts.data()))
        throw std::invalid_argument("glm4v requires one user image followed by its instruction");
    const auto* image = std::get_if<internal::ImageView>(&user.parts[0]);
    const auto* prompt = std::get_if<internal::TextPartView>(&user.parts[1]);
    constexpr size_t count = 224 * 224 * 3;
    if (!prompt || (!prompt->text.empty() && !prompt->text.data()) || !image || !image->data ||
        image->height != 224 || image->width != 224 || image->channels != 3)
        throw std::invalid_argument("glm4v requires one 224x224 RGB image followed by text");
    if (prompt->text.size() > kMaxTextBytes - cfg.system_prompt.size())
        throw std::invalid_argument("glm4v instruction and system prompt exceed 256 KiB");
    if (image->format == internal::ImageFormat::Float32 &&
        image->byte_size == count * sizeof(float) &&
        aligned(static_cast<const float*>(image->data)))
        return generate(std::string(prompt->text), static_cast<const float*>(image->data), 224, 224,
                        cfg);
    if (image->format != internal::ImageFormat::UInt8 || image->byte_size != count)
        throw std::invalid_argument("glm4v requires packed bytes or aligned float32 RGB");
    const auto* bytes = static_cast<const uint8_t*>(image->data);
    std::vector<float> pixels(count);
    std::transform(bytes, bytes + count, pixels.begin(),
                   [](uint8_t value) { return value / 255.0F; });
    return generate(std::string(prompt->text), pixels.data(), 224, 224, cfg);
}
TextResult Pipeline::generate(const std::string& prompt, const float* pixels, int height, int width,
                              const TextGenerationConfig& request) {
    if (request.top_k != 1 || request.top_p != 1 || request.min_p != 0 ||
        request.temperature != 1 || request.repetition_penalty != 1 ||
        (!request.use_chat_template && !request.system_prompt.empty()) ||
        !request.lora_adapter_id.empty() || request.source_language_token_id >= 0 ||
        request.forced_bos_token_id >= 0 ||
        (request.text_generation_mode != "auto" && request.text_generation_mode != "raw") ||
        (request.eos_token_id != -1 && request.eos_token_id != 151329 &&
         request.eos_token_id != 151336 && request.eos_token_id != 151338 &&
         request.eos_token_id != 151348) ||
        request.block_length != 0 || request.confidence_threshold != -1 ||
        request.stop_on_boxed_answer || request.guidance_scale != -1 || request.cfg_scale != -1 ||
        request.num_steps != -1 || request.sde_gamma != -1 || !request.initial_latents.empty() ||
        !request.condition_latents.empty() || !request.condition_mask.empty() ||
        !request.sampling_steps.empty() || !request.sde_noises.empty())
        throw internal::ConfigError("glm4v supports raw image-conditioned greedy generation");
    auto ids = tokenizer_.encode_prompt(prompt, request.use_chat_template, request.system_prompt);
    if (request.max_new_tokens <= 0 || request.max_new_tokens > config_.capacity ||
        ids.size() + static_cast<std::size_t>(request.max_new_tokens) >
            static_cast<std::size_t>(config_.capacity))
        throw internal::ConfigError(
            "glm4v prompt and generation exceed the bundle sequence capacity");
    const auto [required_height, required_width] = vision_input_shape();
    if (!pixels || height != required_height || width != required_width)
        throw internal::ConfigError("glm4v requires a 224x224 RGB image");
    if (std::any_of(ids.begin(), ids.end(),
                    [this](auto token) { return token < 0 || token >= config_.vocab_size; }))
        throw std::invalid_argument("glm4v formatted token outside checkpoint vocabulary");
    auto positions = image_positions(ids, config_.capacity);
    auto prepared = preprocess(pixels, height, width);
    auto images = output(vision_->forward({{"pixel_values", tensor(prepared.data(), {256, 1176})}}),
                         "image_features", {1, config_.latent_queries, config_.hidden_size});
    TextResult result;
    for (int step = 0; step < request.max_new_tokens; ++step) {
        std::vector<std::int32_t> input(config_.capacity, 151329);
        std::copy(ids.begin(), ids.end(), input.begin());
        if (step > 0)
            positions = image_positions(ids, config_.capacity);
        std::int32_t last = static_cast<std::int32_t>(ids.size()) - 1;
        auto logits = output(
            text_->forward(
                {{"input_ids", tensor(input.data(), {1, config_.capacity}, DType::kInt32)},
                 {"image_indices",
                  tensor(positions.image_indices.data(), {1, config_.capacity}, DType::kInt32)},
                 {"position_ids",
                  tensor(positions.coordinates.data(), {3, config_.capacity}, DType::kInt32)},
                 {"image_features",
                  tensor(images.data(), {1, config_.latent_queries, config_.hidden_size})},
                 {"last_index", tensor(&last, {1}, DType::kInt32)}}),
            "logits", {1, 1, config_.vocab_size});
        // The generated sequence must retain exactly one image block.
        logits[151343] = -std::numeric_limits<float>::infinity();
        const auto id = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                                  logits.begin());
        result.token_ids.push_back(id);
        const bool eos = request.eos_token_id >= 0
                             ? id == request.eos_token_id
                             : (id == 151329 || id == 151336 || id == 151338 || id == 151348);
        if (eos)
            break;
        ids.push_back(id);
    }
    result.text = tokenizer_.decode(result.token_ids);
    return result;
}
} // namespace trtmc::glm4v
