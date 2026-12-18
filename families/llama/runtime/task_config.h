/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/internal/text.h"
#include "trtmc/task.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace trtmc::llama {
inline Span<const internal::ConfigField> task_fields(bool native) {
    using internal::ConfigField;
    using internal::ConfigKind;
    static const std::vector<ConfigField> common{
        {"max_new_tokens", ConfigKind::I64, std::int64_t{128},
         "Token budget. Nonpositive values select 128."},
        {"generation_mode", ConfigKind::String, std::string_view{"auto"},
         "Autoregressive generation mode."},
        {"temperature", ConfigKind::F64, 1.0, "Nonnegative sampling temperature."},
        {"top_k", ConfigKind::I64, std::int64_t{1}, "Top-k sampling cutoff."},
        {"top_p", ConfigKind::F64, 1.0, "Nucleus sampling probability."},
        {"system_prompt", ConfigKind::String, std::string_view{},
         "Compatibility option. These one-turn templates render only the supplied user prompt."},
        {"use_chat_template", ConfigKind::Bool, false,
         "Format one user message. Native retained text is limited to 256 KiB."},
        {"enable_thinking", ConfigKind::Bool, true,
         "Thinking control for checkpoint chat templates."},
    };
    static const auto native_fields = [] {
        auto result = common;
        result.insert(
            result.end(),
            {
                {"min_p", ConfigKind::F64, 0.0, "Minimum relative probability."},
                {"seed", ConfigKind::I64, std::int64_t{-1},
                 "A negative seed selects the native default."},
                {"eos_token_id", ConfigKind::I64, std::int64_t{-1},
                 "A negative override selects the checkpoint EOS."},
                {"repetition_penalty", ConfigKind::F64, 1.0,
                 "Positive compatibility setting. Native sampling retains its original scores."},
                {"stop_on_boxed_answer", ConfigKind::Bool, false,
                 "Inspect the decoded suffix for the family's boxed and final-answer markers."},
                {"stop_check_interval", ConfigKind::I64, std::int64_t{16},
                 "Number of generated tokens between answer checks."},
            });
        return result;
    }();
    static const auto edge_fields = [] {
        auto result = common;
        result.insert(
            result.end(),
            {
                {"repetition_penalty", ConfigKind::F64, 1.0,
                 "Edge accepts the neutral repetition penalty."},
                {"min_p", ConfigKind::F64, 0.0, "Edge accepts zero for min-p."},
                {"seed", ConfigKind::I64, std::int64_t{-1}, "Edge requires its default seed (-1)."},
                {"eos_token_id", ConfigKind::I64, std::int64_t{-1},
                 "Edge uses the checkpoint EOS (-1)."},
            });
        return result;
    }();
    const auto& selected = native ? native_fields : edge_fields;
    return {selected.data(), selected.size()};
}
inline TextGenerationConfig task_config(internal::ConfigView supplied, bool native,
                                        Span<const internal::ConfigField> fields = {}) {
    if (fields.empty())
        fields = task_fields(native);
    internal::validate_config(fields, supplied);
    auto integer = [&](std::string_view name) {
        auto value = *internal::config_get<std::int64_t>(supplied, fields, name);
        if (value < INT32_MIN || value > INT32_MAX)
            throw internal::ConfigError(std::string(name) + " is outside the native int32 range");
        return static_cast<int32_t>(value);
    };
    auto number = [&](std::string_view name, double maximum) {
        const double value = *internal::config_get<double>(supplied, fields, name);
        if (!std::isfinite(value) || value < 0.0 || value > maximum)
            throw internal::ConfigError(std::string(name) + " is outside the supported range");
        const auto narrowed = static_cast<float>(value);
        if (value > 0.0 && narrowed == 0.0F)
            throw internal::ConfigError(std::string(name) + " is too small for the sampler");
        return narrowed;
    };
    TextGenerationConfig config;
    config.max_new_tokens = integer("max_new_tokens");
    config.top_k = integer("top_k");
    config.temperature = number("temperature", std::numeric_limits<float>::max());
    config.top_p = number("top_p", 1.0);
    const auto mode = *internal::config_get<std::string_view>(supplied, fields, "generation_mode");
    if (mode.size() > std::string_view("autoregressive").size())
        throw internal::ConfigError("unsupported Llama generation mode");
    config.text_generation_mode = mode;
    config.use_chat_template = *internal::config_get<bool>(supplied, fields, "use_chat_template");
    config.enable_thinking = *internal::config_get<bool>(supplied, fields, "enable_thinking");
    config.min_p = number("min_p", 1);
    config.seed = integer("seed");
    config.eos_token_id = integer("eos_token_id");
    if (!native && *internal::config_get<double>(supplied, fields, "repetition_penalty") != 1.0)
        throw internal::ConfigError("Llama Edge requires a neutral repetition penalty");
    config.repetition_penalty = number("repetition_penalty", std::numeric_limits<float>::max());
    if (config.repetition_penalty == 0)
        throw internal::ConfigError("Llama repetition penalty must be positive");
    if (native && internal::find_config_field(fields, "stop_on_boxed_answer")) {
        config.stop_check_interval = integer("stop_check_interval");
        config.stop_on_boxed_answer =
            *internal::config_get<bool>(supplied, fields, "stop_on_boxed_answer");
    } else if (!native && (config.top_k < 0 || config.top_p <= 0 || config.min_p != 0 ||
                           config.seed != -1 || config.eos_token_id != -1 ||
                           (config.text_generation_mode != "auto" &&
                            config.text_generation_mode != "autoregressive"))) {
        throw internal::ConfigError("unsupported Llama Edge generation options");
    }
    return config;
}

inline std::vector<std::int32_t> token_prefix(Span<const std::int32_t> ids, std::size_t capacity,
                                              std::int32_t vocabulary, bool chat) {
    if (chat)
        throw internal::ConfigError("Llama token prefixes must already contain chat formatting");
    if (ids.size() > capacity)
        throw internal::ConfigError("Llama token prefix exceeds bundle capacity");
    if (ids.empty())
        return {};
    if (!ids.data() || reinterpret_cast<std::uintptr_t>(ids.data()) % alignof(std::int32_t))
        throw std::invalid_argument("Llama requires aligned prefix token storage");
    if (std::any_of(ids.begin(), ids.end(), [&](auto id) { return id < 0 || id >= vocabulary; }))
        throw std::invalid_argument("Llama token prefix contains an out-of-vocabulary ID");
    return {ids.begin(), ids.end()};
}
} // namespace trtmc::llama
