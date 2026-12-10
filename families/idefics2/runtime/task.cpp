/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/idefics2/runtime/pipeline.h"

#include <algorithm>
#include <limits>

namespace trtmc::idefics2 {
namespace {
using internal::ConfigField;
using internal::ConfigKind;
const ConfigField fields[] = {
    {"max_new_tokens", ConfigKind::I64, std::int64_t{128},
     "Positive suffix budget within the 512-token sequence"},
    {"eos_token_id", ConfigKind::I64, std::int64_t{-1},
     "Stop at EOS 2 or 32002, or both at the checkpoint default (-1)"},
    {"seed", ConfigKind::I64, std::int64_t{-1},
     "Signed seed accepted by the deterministic decoder"},
    {"temperature", ConfigKind::F64, 1.0, "Greedy decoding requires temperature 1"},
    {"top_k", ConfigKind::I64, std::int64_t{1}, "Greedy decoding requires top-k 1"},
    {"top_p", ConfigKind::F64, 1.0, "Greedy decoding requires top-p 1"},
    {"min_p", ConfigKind::F64, 0.0, "Greedy decoding requires min-p 0"},
    {"repetition_penalty", ConfigKind::F64, 1.0, "The repetition penalty must be 1"},
    {"generation_mode", ConfigKind::String, std::string_view{"auto"},
     "Raw prompt mode (auto or raw)"},
    {"use_chat_template", ConfigKind::Bool, false, "The raw prompt profile requires false"},
    {"system_prompt", ConfigKind::String, std::string_view{},
     "The raw prompt profile requires an empty system prompt"},
};
TextGenerationConfig controls(internal::ConfigView options) {
    internal::validate_config(fields, options);
    const auto integer = [&](std::string_view name) {
        const auto value = *internal::config_get<std::int64_t>(options, fields, name);
        if (value < INT32_MIN || value > INT32_MAX)
            throw internal::ConfigError(std::string(name) + " must fit int32");
        return static_cast<std::int32_t>(value);
    };
    const auto number = [&](std::string_view name) {
        return *internal::config_get<double>(options, fields, name);
    };
    TextGenerationConfig config;
    config.max_new_tokens = integer("max_new_tokens");
    config.eos_token_id = integer("eos_token_id");
    config.seed = integer("seed");
    const auto mode = *internal::config_get<std::string_view>(options, fields, "generation_mode");
    if (config.max_new_tokens <= 0 || config.max_new_tokens > 512 ||
        (config.eos_token_id != -1 && config.eos_token_id != 2 && config.eos_token_id != 32002) ||
        integer("top_k") != 1 || number("temperature") != 1 || number("top_p") != 1 ||
        number("min_p") != 0 || number("repetition_penalty") != 1 ||
        (mode != "raw" && mode != "auto") ||
        *internal::config_get<bool>(options, fields, "use_chat_template") ||
        !internal::config_get<std::string_view>(options, fields, "system_prompt")->empty())
        throw internal::ConfigError(
            "idefics2 requires raw greedy image-conditioned generation within its profile");
    return config;
}
template <class T>
bool aligned(const T* pointer) {
    return pointer != nullptr && reinterpret_cast<std::uintptr_t>(pointer) % alignof(T) == 0;
}
} // namespace

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImagesTextToText>(*this, fields)};
}
TextResult Pipeline::run(const internal::ImagesTextToTextRequest& request,
                         internal::ConfigView options) {
    const auto config = controls(options);
    if (!request.tools.empty() || request.messages.size() != 1 || !aligned(request.messages.data()))
        throw std::invalid_argument("idefics2 requires a single user message without tools");
    const auto& user = request.messages[0];
    if (user.role != internal::MessageRole::User || user.parts.size() != 2 ||
        !aligned(user.parts.data()))
        throw std::invalid_argument("idefics2 requires one image followed by raw text");
    const auto* image = std::get_if<internal::ImageView>(&user.parts[0]);
    const auto* prompt = std::get_if<internal::TextPartView>(&user.parts[1]);
    if (!image || !image->data || !prompt || (!prompt->text.empty() && !prompt->text.data()) ||
        image->height < 2 || image->height > 378 || image->width != image->height ||
        image->channels != 3)
        throw std::invalid_argument(
            "idefics2 requires one square RGB image with side 2..378 followed by text");
    if (prompt->text.size() > Tokenizer::kMaximumPromptBytes)
        throw std::invalid_argument("idefics2 raw prompt exceeds the tokenizer coordinate range");
    const std::size_t count = image->height * image->width * 3;
    const std::string raw(prompt->text);
    if (image->format == internal::ImageFormat::Float32 &&
        image->byte_size == count * sizeof(float) &&
        aligned(static_cast<const float*>(image->data)))
        return generate(raw, static_cast<const float*>(image->data), image->height, image->width,
                        config);
    if (image->format != internal::ImageFormat::UInt8 || image->byte_size != count)
        throw std::invalid_argument(
            "idefics2 requires contiguous RGB bytes or normalized FP32 pixels");
    const auto* bytes = static_cast<const std::uint8_t*>(image->data);
    std::vector<float> pixels(count);
    std::transform(bytes, bytes + count, pixels.begin(),
                   [](std::uint8_t v) { return static_cast<float>(v) / 255.0F; });
    return generate(raw, pixels.data(), image->height, image->width, config);
}
} // namespace trtmc::idefics2
