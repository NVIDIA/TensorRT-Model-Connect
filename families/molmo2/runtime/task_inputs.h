/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"

#include <cmath>
#include <limits>

namespace trtmc::molmo2 {
inline const internal::ConfigField fields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::int64_t{128},
     "Positive suffix budget within the loaded sequence capacity"},
    {"eos_token_id", internal::ConfigKind::I64, std::int64_t{-1},
     "Signed stopping token ID; a negative value uses the checkpoint EOS"},
    {"seed", internal::ConfigKind::I64, std::int64_t{-1},
     "Signed 32-bit seed accepted by the greedy decoder"},
    {"temperature", internal::ConfigKind::F64, 1.0,
     "Nonnegative temperature accepted by the greedy decoder"},
    {"top_k", internal::ConfigKind::I64, std::int64_t{1}, "Greedy decoding requires top-k 1"},
    {"top_p", internal::ConfigKind::F64, 1.0, "Greedy decoding requires top-p 1"},
    {"min_p", internal::ConfigKind::F64, 0.0, "Greedy decoding requires min-p 0"},
    {"repetition_penalty", internal::ConfigKind::F64, 1.0,
     "Greedy decoding requires repetition penalty 1"},
    {"generation_mode", internal::ConfigKind::String, std::string_view{"auto"},
     "Compatibility selector (auto, raw or chat); use_chat_template controls text framing"},
    {"use_chat_template", internal::ConfigKind::Bool, false,
     "Apply the one-turn template to a text prompt; images always use the checkpoint template"},
    {"system_prompt", internal::ConfigKind::String, std::string_view{},
     "The checkpoint requires an empty system override"},
};
inline TextGenerationConfig task_config(internal::ConfigView config, int capacity) {
    internal::validate_config(fields, config);
    const auto integer = [&](std::string_view name) {
        const auto value = *internal::config_get<std::int64_t>(config, fields, name);
        if (value < INT32_MIN || value > INT32_MAX)
            throw internal::ConfigError(std::string(name) + " must fit int32");
        return static_cast<std::int32_t>(value);
    };
    const auto number = [&](std::string_view name) {
        return *internal::config_get<double>(config, fields, name);
    };
    TextGenerationConfig result;
    result.max_new_tokens = integer("max_new_tokens");
    result.eos_token_id = integer("eos_token_id");
    result.seed = integer("seed");
    result.use_chat_template = *internal::config_get<bool>(config, fields, "use_chat_template");
    const auto mode = *internal::config_get<std::string_view>(config, fields, "generation_mode");
    if (mode != "auto" && mode != "raw" && mode != "chat")
        throw internal::ConfigError("Molmo2 requires a recognized generation_mode");
    result.text_generation_mode = mode;
    const auto temperature = number("temperature");
    if (result.max_new_tokens < 1 || result.max_new_tokens >= capacity ||
        !std::isfinite(temperature) || temperature < 0 ||
        temperature > std::numeric_limits<float>::max() ||
        (temperature != 0 && static_cast<float>(temperature) == 0) || integer("top_k") != 1 ||
        number("top_p") != 1 || number("min_p") != 0 || number("repetition_penalty") != 1 ||
        !internal::config_get<std::string_view>(config, fields, "system_prompt")->empty())
        throw internal::ConfigError(
            "Molmo2 requires greedy generation and a positive budget within the bundle capacity");
    result.temperature = static_cast<float>(temperature);
    return result;
}
template <class T>
bool aligned(const T* data) {
    return data && reinterpret_cast<std::uintptr_t>(data) % alignof(T) == 0;
}
} // namespace trtmc::molmo2
