/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/internal/language.h"
#include "trtmc/task.h"

#include <algorithm>
#include <cmath>
#include <limits>
namespace trtmc::internvl {
using internal::ConfigKind;
struct TaskFields {
    int32_t default_limit;
    const internal::ConfigField entries[12] = {
        {"max_new_tokens", ConfigKind::I64, int64_t{default_limit},
         "Omitted uses the loaded profile's budget. Explicit nonpositive uses 128."},
        {"temperature", ConfigKind::F64, 1.0, "Nonnegative sampling temperature."},
        {"top_k", ConfigKind::I64, int64_t{1}, "Sampling cutoff."},
        {"top_p", ConfigKind::F64, 1.0, "Nucleus sampling probability."},
        {"min_p", ConfigKind::F64, 0.0, "Native minimum probability; Edge requires zero."},
        {"seed", ConfigKind::I64, int64_t{-1}, "Native seed. Edge uses -1."},
        {"eos_token_id", ConfigKind::I64, int64_t{-1}, "Native EOS override. Edge uses -1."},
        {"repetition_penalty", ConfigKind::F64, 1.0,
         "Positive native compatibility setting; Edge requires one."},
        {"use_chat_template", ConfigKind::Bool, false,
         "Compatibility flag. The family uses fixed image framing and raw text continuation."},
        {"enable_thinking", ConfigKind::Bool, true,
         "Compatibility flag for the fixed prompt format."},
        {"system_prompt", ConfigKind::String, std::string_view{},
         "The family owns its one-turn prompt. Supply an empty system message."},
        {"generation_mode", ConfigKind::String, std::string_view{"auto"},
         "Native modes: auto, ar, raw, slow or autoregressive. Edge supports auto and "
         "autoregressive."}};
};

inline TextGenerationConfig task_config(internal::ConfigView options, const TaskFields& fields,
                                        int32_t vocab, bool edge) {
    const auto& sdk_fields = fields.entries;
    internal::validate_config(sdk_fields, options);
    auto integer = [&](std::string_view name, int32_t fallback = 0) {
        const auto x = internal::config_get<int64_t>(options, sdk_fields, name).value_or(fallback);
        if (x < INT32_MIN || x > INT32_MAX)
            throw internal::ConfigError(std::string(name) + " must fit int32");
        return static_cast<int32_t>(x);
    };
    auto real = [&](std::string_view name, double hi) {
        const auto x = *internal::config_get<double>(options, sdk_fields, name);
        if (!(x >= 0 && x <= hi))
            throw internal::ConfigError(std::string(name) + " outside sampling range");
        auto v = static_cast<float>(x);
        if (x > 0 && v == 0)
            throw internal::ConfigError(std::string(name) + " below float32 sampling range");
        return v;
    };
    TextGenerationConfig cfg;
    cfg.max_new_tokens = integer("max_new_tokens");
    cfg.seed = integer("seed");
    cfg.top_k = integer("top_k");
    cfg.eos_token_id = integer("eos_token_id");
    cfg.temperature = real("temperature", std::numeric_limits<float>::max());
    cfg.min_p = real("min_p", 1);
    cfg.top_p = real("top_p", 1);
    cfg.repetition_penalty = real("repetition_penalty", std::numeric_limits<float>::max());
    if (!internal::config_get<std::string_view>(options, sdk_fields, "system_prompt")->empty())
        throw internal::ConfigError("InternVL does not accept a separate system prompt");
    const auto mode =
        *internal::config_get<std::string_view>(options, sdk_fields, "generation_mode");
    if (mode != "auto" && mode != "autoregressive" &&
        (edge || (mode != "ar" && mode != "slow" && mode != "raw")))
        throw internal::ConfigError("unsupported InternVL generation mode");
    if (cfg.eos_token_id >= vocab || cfg.repetition_penalty <= 0 ||
        (edge && (cfg.top_k < 0 || cfg.top_p <= 0 || cfg.min_p != 0 || cfg.seed != -1 ||
                  cfg.eos_token_id != -1 ||
                  *internal::config_get<double>(options, sdk_fields, "repetition_penalty") != 1.0)))
        throw internal::ConfigError("unsupported InternVL decoding configuration");
    // Only the Edge request carries the mode spelling to the external runtime.
    if (edge)
        cfg.text_generation_mode = mode;
    cfg.use_chat_template = *internal::config_get<bool>(options, sdk_fields, "use_chat_template");
    cfg.enable_thinking = *internal::config_get<bool>(options, sdk_fields, "enable_thinking");
    return cfg;
}
inline std::vector<int32_t> token_prefix(Span<const int32_t> ids, std::size_t cap, int32_t vocab) {
    if (ids.size() > cap)
        throw internal::ConfigError("InternVL prefix exceeds the active cache");
    if (ids.empty())
        return {};
    if (!ids.data() || reinterpret_cast<uintptr_t>(ids.data()) % alignof(int32_t) ||
        std::any_of(ids.begin(), ids.end(), [&](int32_t id) { return id < 0 || id >= vocab; }))
        throw std::invalid_argument("InternVL invalid checkpoint token IDs");
    return {ids.begin(), ids.end()};
}
struct ImageQuestion {
    internal::ImageView image;
    std::string_view prompt;
};
inline ImageQuestion image_prompt(const internal::ImagesTextToTextRequest& request) {
    const auto messages = request.messages;
    if (!request.tools.empty() || messages.size() != 1 || !messages.data() ||
        reinterpret_cast<uintptr_t>(messages.data()) % alignof(internal::ImagesTextMessage) ||
        messages[0].role != internal::MessageRole::User)
        throw std::invalid_argument("InternVL expects one user message");
    const auto parts = messages[0].parts;
    if (parts.size() != 2 || !parts.data() ||
        reinterpret_cast<uintptr_t>(parts.data()) % alignof(internal::ImagesTextPart))
        throw std::invalid_argument("InternVL expects an image followed by a question");
    const auto* im = std::get_if<internal::ImageView>(&parts[0]);
    const auto* text = std::get_if<internal::TextPartView>(&parts[1]);
    if (!im || !text || (!text->text.empty() && !text->text.data()) || !im->data || !im->height ||
        !im->width || im->height > 8192 || im->width > 8192 || im->channels != 3)
        throw std::invalid_argument("InternVL requires packed RGB and a question");
    const auto count = static_cast<size_t>(im->height) * im->width * 3;
    if (im->format == internal::ImageFormat::UInt8 && im->byte_size == count)
        return {*im, text->text};
    if (im->format != internal::ImageFormat::Float32 || count > PTRDIFF_MAX / sizeof(float) ||
        im->byte_size != count * sizeof(float) ||
        reinterpret_cast<uintptr_t>(im->data) % alignof(float))
        throw std::invalid_argument("InternVL image storage does not match its RGB shape");
    return {*im, text->text};
}
inline Span<const uint8_t> rgb_bytes(const internal::ImageView& im, std::vector<uint8_t>& owned) {
    const auto n = static_cast<size_t>(im.height) * im.width * 3;
    if (im.format == internal::ImageFormat::UInt8)
        return {static_cast<const uint8_t*>(im.data), n};
    const auto* values = static_cast<const float*>(im.data);
    owned.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const float v = values[i];
        if (!(v >= 0 && v <= 1))
            throw std::invalid_argument("InternVL float RGB must be finite in [0,1]");
        owned.push_back(static_cast<uint8_t>(v * 255.0F + 0.5F));
    }
    return {owned.data(), owned.size()};
}
} // namespace trtmc::internvl
