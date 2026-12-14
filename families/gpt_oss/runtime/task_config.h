/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/config.h"
#include "trtmc/task.h"

#include <limits>

namespace trtmc::gpt_oss {
using internal::ConfigKind;
inline const internal::ConfigField fields[] = {
    {"max_new_tokens", ConfigKind::I64, std::int64_t{128},
     "New token limit; nonpositive selects 128"},
    {"temperature", ConfigKind::F64, 1.0, "Nonnegative sampling temperature"},
    {"top_k", ConfigKind::I64, std::int64_t{1}, "Sampling candidate limit"},
    {"top_p", ConfigKind::F64, 1.0, "Nucleus sampling cutoff"},
    {"min_p", ConfigKind::F64, 0.0, "Minimum probability cutoff"},
    {"seed", ConfigKind::I64, std::int64_t{-1},
     "Signed sampling seed; negative selects the default"},
    {"eos_token_id", ConfigKind::I64, std::int64_t{-1},
     "Stop token; negative selects checkpoint EOS"},
    {"generation_mode", ConfigKind::String, std::string_view{"auto"},
     "Autoregressive generation: auto, ar, or autoregressive"},
    {"use_chat_template", ConfigKind::Bool, false,
     "Format text with the bundled template when available"},
    {"enable_thinking", ConfigKind::Bool, true,
     "Control thinking in compatible templates; Harmony uses its default medium effort"},
    {"stop_on_boxed_answer", ConfigKind::Bool, false, "Stop on a boxed or final answer"},
    {"stop_check_interval", ConfigKind::I64, std::int64_t{16},
     "Steps between answer checks; nonpositive selects one"},
    {"repetition_penalty", ConfigKind::F64, 1.0,
     "Positive compatibility control; the family samples unpenalized logits"},
};

inline TextGenerationConfig generation_config(internal::ConfigView options, int32_t vocabulary) {
    internal::validate_config(fields, options);
    auto integer = [&](std::string_view key) {
        const auto value = *internal::config_get<std::int64_t>(options, fields, key);
        if (value < INT32_MIN || value > INT32_MAX)
            throw internal::ConfigError(std::string(key) + " must fit a signed 32-bit integer");
        return static_cast<std::int32_t>(value);
    };
    auto number = [&](std::string_view key, double upper) {
        const auto value = *internal::config_get<double>(options, fields, key);
        if (!(value >= 0.0 && value <= upper))
            throw internal::ConfigError(std::string(key) + " is outside the sampling range");
        const auto narrowed = static_cast<float>(value);
        if (value != 0.0 && narrowed == 0.0F)
            throw internal::ConfigError(std::string(key) + " is too small for float32");
        return narrowed;
    };
    auto flag = [&](std::string_view key) {
        return *internal::config_get<bool>(options, fields, key);
    };
    TextGenerationConfig config;
    config.max_new_tokens = integer("max_new_tokens");
    config.temperature = number("temperature", std::numeric_limits<float>::max());
    config.top_k = integer("top_k");
    config.top_p = number("top_p", 1.0);
    config.min_p = number("min_p", 1.0);
    config.seed = integer("seed");
    config.eos_token_id = integer("eos_token_id");
    if (config.eos_token_id >= vocabulary)
        throw internal::ConfigError("gpt_oss EOS token is outside the model vocabulary");
    const auto mode = *internal::config_get<std::string_view>(options, fields, "generation_mode");
    if (mode.size() > std::string_view{"autoregressive"}.size())
        throw internal::ConfigError("gpt_oss unsupported generation mode");
    config.text_generation_mode = mode;
    config.use_chat_template = flag("use_chat_template");
    config.enable_thinking = flag("enable_thinking");
    config.stop_on_boxed_answer = flag("stop_on_boxed_answer");
    config.stop_check_interval = integer("stop_check_interval");
    if (number("repetition_penalty", std::numeric_limits<float>::max()) <= 0.0F)
        throw internal::ConfigError("gpt_oss requires a positive finite repetition penalty");
    return config;
}
} // namespace trtmc::gpt_oss
