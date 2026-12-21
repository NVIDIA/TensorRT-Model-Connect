/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/internal/config.h"
#include "trtmc/task.h"

#include <cmath>
#include <limits>

namespace trtmc::lfm3 {
using internal::ConfigField;
using internal::ConfigKind;

inline constexpr ConfigField generation_fields[] = {
    {"max_new_tokens", ConfigKind::I64, std::int64_t{128},
     "Target token limit; nonpositive selects 128."},
    {"temperature", ConfigKind::F64, 1.0, "Nonnegative sampling temperature."},
    {"top_k", ConfigKind::I64, std::int64_t{1},
     "Top-k cutoff. Native nonpositive values leave the vocabulary unrestricted."},
    {"top_p", ConfigKind::F64, 1.0, "Nucleus probability cutoff."},
    {"repetition_penalty", ConfigKind::F64, 1.0, "Positive token repetition penalty."},
    {"seed", ConfigKind::I64, std::int64_t{-1}, "Sampling seed; -1 selects the provider default."},
    {"generation_mode", ConfigKind::String, std::string_view{"auto"},
     "Use auto or autoregressive decoding."},
    {"use_chat_template", ConfigKind::Bool, false,
     "Render one user message with the checkpoint template."},
    {"enable_thinking", ConfigKind::Bool, true, "Request a thinking prefix when rendering chat."},
};
// The native sampler also provides minimum-probability filtering and an EOS override.
inline const ConfigField native_sampling_fields[] = {
    {"min_p", ConfigKind::F64, 0.0, "Minimum probability relative to the most likely token."},
    {"eos_token_id", ConfigKind::I64, std::nullopt,
     "Override the checkpoint EOS IDs with one token."},
};

inline std::int32_t config_integer(internal::ConfigView options, Span<const ConfigField> fields,
                                   std::string_view name, std::int32_t fallback = -1) {
    const auto value = internal::config_get<std::int64_t>(options, fields, name).value_or(fallback);
    if (value < INT32_MIN || value > INT32_MAX)
        throw internal::ConfigError(std::string(name) + " must fit a signed 32-bit integer");
    return static_cast<std::int32_t>(value);
}

inline TextGenerationConfig generation_config(internal::ConfigView options,
                                              Span<const ConfigField> fields, bool native) {
    internal::validate_config(fields, options);
    TextGenerationConfig cfg;
    cfg.max_new_tokens = config_integer(options, fields, "max_new_tokens");
    cfg.top_k = config_integer(options, fields, "top_k");
    cfg.seed = config_integer(options, fields, "seed");
    const auto number = [&](const char* name, double maximum) {
        const auto value = internal::config_get<double>(options, fields, name).value();
        if (!std::isfinite(value) || value < 0 || value > maximum)
            throw internal::ConfigError(std::string(name) + " is outside its supported range");
        const auto result = static_cast<float>(value);
        if (value > 0 && result == 0.0F)
            throw internal::ConfigError(std::string(name) + " is too small for a positive float");
        return result;
    };
    cfg.temperature = number("temperature", std::numeric_limits<float>::max());
    cfg.top_p = number("top_p", 1.0);
    cfg.repetition_penalty = number("repetition_penalty", std::numeric_limits<float>::max());
    cfg.use_chat_template =
        internal::config_get<bool>(options, fields, "use_chat_template").value();
    cfg.enable_thinking = internal::config_get<bool>(options, fields, "enable_thinking").value();
    const auto mode = *internal::config_get<std::string_view>(options, fields, "generation_mode");
    if (mode != "auto" && mode != "autoregressive")
        throw internal::ConfigError("LFM3 requires autoregressive generation");
    cfg.text_generation_mode = mode;
    if (native) {
        cfg.min_p = number("min_p", 1.0);
        cfg.eos_token_id = config_integer(options, fields, "eos_token_id");
    }
    if ((!native && (cfg.top_k < 0 || cfg.top_p == 0 || cfg.seed < -1)) ||
        cfg.repetition_penalty <= 0)
        throw internal::ConfigError("unsupported LFM3 sampling configuration");
    return cfg;
}

inline std::string checked_text(std::string_view text) {
    if (text.size() > 256 * 1024 || (!text.empty() && !text.data()))
        throw std::invalid_argument("LFM3 requires valid text up to 256 KiB");
    return std::string(text);
}

inline std::vector<std::int32_t> raw_prefix(Span<const std::int32_t> ids, std::size_t limit,
                                            int vocab_size, bool use_template) {
    if (use_template)
        throw internal::ConfigError("LFM3 accepts chat templating only for a text prefix");
    if (ids.empty() || !ids.data() ||
        reinterpret_cast<std::uintptr_t>(ids.data()) % alignof(std::int32_t))
        throw std::invalid_argument("LFM3 requires a nonempty aligned token prefix");
    if (ids.size() > limit)
        throw internal::ConfigError("LFM3 token prefix exceeds bundle capacity");
    for (auto id : ids)
        if (id < 0 || id >= vocab_size)
            throw std::invalid_argument("LFM3 token ID outside the checkpoint vocabulary");
    return {ids.begin(), ids.end()};
}
} // namespace trtmc::lfm3
