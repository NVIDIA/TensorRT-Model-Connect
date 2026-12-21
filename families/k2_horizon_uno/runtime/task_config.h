/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/k2_horizon_uno/runtime/algorithm.h"
#include "trtmc/internal/config.h"

#include <cmath>
#include <limits>

namespace trtmc::k2_horizon_uno {
using internal::ConfigKind;
inline const internal::ConfigField fields[] = {
    {"max_new_tokens", ConfigKind::I64, int64_t{128},
     "Maximum generated tokens; zero returns the empty suffix."},
    {"generation_mode", ConfigKind::String, std::string_view{"auto"},
     "Select linear speculative decoding or base autoregression."},
    {"block_length", ConfigKind::I64, int64_t{0},
     "Zero selects the mode default: eight draft rows or one autoregressive row."},
    {"eos_token_id", ConfigKind::I64, int64_t{-1},
     "Negative selects the checkpoint EOS set; raw input also accepts a vocabulary ID."},
    {"top_k", ConfigKind::I64, int64_t{1},
     "Greedy token selection uses the existing sampler controls."},
    {"temperature", ConfigKind::F64, 1.0, "Nonnegative temperature. Zero selects greedy decoding."},
    {"top_p", ConfigKind::F64, 1.0, "Probability in [0,1]. Zero selects greedy decoding."},
    {"min_p", ConfigKind::F64, 0.0, "Uno requires min-p zero."},
    {"repetition_penalty", ConfigKind::F64, 1.0, "Uno requires the neutral penalty of one."},
    {"seed", ConfigKind::I64, int64_t{-1},
     "Deterministic draft noise requires the native seed sentinel -1."},
    {"use_chat_template", ConfigKind::Bool, false,
     "Render the publisher's single-user chat template for UTF-8 text."},
    {"enable_thinking", ConfigKind::Bool, true,
     "The publisher chat template requires high reasoning mode."},
    {"stop_on_boxed_answer", ConfigKind::Bool, false, "Answer-marker stopping is unavailable."},
};
inline TextGenerationConfig task_config(internal::ConfigView options) {
    internal::validate_config(fields, options);
    const auto integer = [&](const char* key) {
        const auto n = *internal::config_get<int64_t>(options, fields, key);
        if (n < INT32_MIN || n > INT32_MAX)
            throw internal::ConfigError(std::string("Uno option exceeds int32: ") + key);
        return static_cast<int32_t>(n);
    };
    const auto number = [&](const char* key, double max) {
        const double n = *internal::config_get<double>(options, fields, key);
        if (!(n >= 0 && n <= max))
            throw internal::ConfigError(std::string("Uno option is outside its range: ") + key);
        const auto value = static_cast<float>(n);
        if (n != 0 && value == 0.F)
            throw internal::ConfigError(std::string("Uno option underflows float32: ") + key);
        return value;
    };
    TextGenerationConfig cfg;
    cfg.max_new_tokens = integer("max_new_tokens");
    cfg.block_length = integer("block_length");
    cfg.eos_token_id = integer("eos_token_id");
    cfg.top_k = integer("top_k");
    cfg.seed = integer("seed");
    cfg.temperature = number("temperature", std::numeric_limits<float>::max());
    cfg.top_p = number("top_p", 1.0);
    if (*internal::config_get<double>(options, fields, "min_p") != 0 ||
        *internal::config_get<double>(options, fields, "repetition_penalty") != 1)
        throw internal::ConfigError("Uno requires min-p 0 and repetition penalty 1");
    const auto mode = *internal::config_get<std::string_view>(options, fields, "generation_mode");
    if (mode.size() > std::string_view{"linear_spec_lora"}.size())
        throw internal::ConfigError("invalid Uno generation mode");
    cfg.text_generation_mode = mode;
    cfg.use_chat_template = *internal::config_get<bool>(options, fields, "use_chat_template");
    cfg.enable_thinking = *internal::config_get<bool>(options, fields, "enable_thinking");
    cfg.stop_on_boxed_answer = *internal::config_get<bool>(options, fields, "stop_on_boxed_answer");
    try {
        (void)k2_horizon_uno_resolve_generate_config(cfg);
    } catch (const std::invalid_argument& e) {
        throw internal::ConfigError(e.what());
    }
    return cfg;
}
} // namespace trtmc::k2_horizon_uno
