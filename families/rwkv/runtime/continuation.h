/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/rwkv/runtime/chat_templates.h"
#include "families/rwkv/runtime/tokenizer.h"
#include "trtmc/internal/text.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace trtmc {

struct RecurrentGenConfig {
    int32_t vocab_size{0};
    int32_t id_bos{0};
    int32_t id_eos{0};
    bool has_position_input{false};
    std::string chat_template_format{};
};

namespace rwkv {

inline Span<const internal::ConfigField> continuation_fields() {
    using namespace internal;
    static const ConfigField fields[] = {
        {"max_new_tokens", ConfigKind::I64, ConfigValue{std::int64_t{128}},
         "Maximum continuation length in tokens. Zero returns an empty result."},
        {"temperature", ConfigKind::F64, ConfigValue{1.0}, "Sampling temperature"},
        {"top_k", ConfigKind::I64, ConfigValue{std::int64_t{1}}, "Top-k sampling cutoff"},
        {"top_p", ConfigKind::F64, ConfigValue{1.0}, "Nucleus sampling cutoff"},
        {"min_p", ConfigKind::F64, ConfigValue{0.0}, "Minimum relative token probability"},
        {"seed", ConfigKind::I64, ConfigValue{std::int64_t{-1}}, "Negative uses the default seed"},
        {"eos_token_id", ConfigKind::I64, ConfigValue{std::int64_t{-1}},
         "Negative uses the bundle EOS"},
        {"use_chat_template", ConfigKind::Bool, ConfigValue{false},
         "Render a text prefix using the bundled template"},
        {"enable_thinking", ConfigKind::Bool, ConfigValue{true},
         "Enable thinking if supported by the template"},
        {"system_prompt", ConfigKind::String, ConfigValue{std::string_view{}},
         "Accepted from chat clients. RWKV only tokenizes the user prefix."},
        {"stop_on_boxed_answer", ConfigKind::Bool, ConfigValue{false},
         "Accepted from the dataset runner. RWKV stops at EOS or the token limit."},
        {"stop_check_interval", ConfigKind::I64, ConfigValue{std::int64_t{16}},
         "Positive dataset interval. RWKV does not scan for boxed answers."},
        {"repetition_penalty", ConfigKind::F64, ConfigValue{1.0},
         "Must be positive. RWKV samples unpenalized logits."},
        {"generation_mode", ConfigKind::String, ConfigValue{std::string_view{"auto"}},
         "Autoregressive decoding (auto, ar, autoregressive)"},
    };
    return fields;
}

inline TextGenerationConfig continuation_config(internal::ConfigView supplied, int32_t vocab_size) {
    using namespace internal;
    const auto fields = continuation_fields();
    validate_config(fields, supplied);
    auto integer = [&](std::string_view name) {
        const auto value = config_get<std::int64_t>(supplied, fields, name).value();
        if (value < std::numeric_limits<int32_t>::min() ||
            value > std::numeric_limits<int32_t>::max())
            throw ConfigError(std::string(name) + " exceeds int32 range");
        return static_cast<int32_t>(value);
    };
    auto real = [&](std::string_view name, double upper) {
        const auto value = config_get<double>(supplied, fields, name).value();
        if (!std::isfinite(value) || value < 0 || value > upper)
            throw ConfigError(std::string(name) + " is outside the supported range");
        return static_cast<float>(value);
    };
    TextGenerationConfig cfg;
    cfg.max_new_tokens = integer("max_new_tokens");
    cfg.top_k = integer("top_k");
    if (cfg.max_new_tokens < 0 || cfg.top_k < 0)
        throw ConfigError("max_new_tokens and top_k must be nonnegative");
    cfg.temperature = real("temperature", std::numeric_limits<float>::max());
    cfg.top_p = real("top_p", 1.0);
    cfg.min_p = real("min_p", 1.0);
    cfg.seed = integer("seed");
    cfg.eos_token_id = integer("eos_token_id");
    if (cfg.eos_token_id >= vocab_size)
        throw ConfigError("eos_token_id outside the vocabulary");
    cfg.use_chat_template = config_get<bool>(supplied, fields, "use_chat_template").value();
    cfg.enable_thinking = config_get<bool>(supplied, fields, "enable_thinking").value();

    // The dataset runner, server and CLI also pass controls that the original
    // RWKV pipeline accepted without changing its prefix or sampling behavior.
    if (integer("stop_check_interval") < 1)
        throw ConfigError("stop_check_interval must be positive");
    if (real("repetition_penalty", std::numeric_limits<float>::max()) <= 0)
        throw ConfigError("repetition_penalty must be positive");
    const auto mode = config_get<std::string_view>(supplied, fields, "generation_mode").value();
    if (mode != "auto" && mode != "ar" && mode != "autoregressive")
        throw ConfigError("RWKV only supports autoregressive generation");
    return cfg;
}

inline std::vector<int32_t> prefix_ids(const internal::TextContinuationRequest& request,
                                       const TextGenerationConfig& cfg,
                                       const RecurrentGenConfig& model,
                                       const ITokenizer& tokenizer) {
    // The recurrent position includes every prompt token and every non-EOS decode step.
    const auto remaining =
        static_cast<std::size_t>(std::numeric_limits<int32_t>::max() - cfg.max_new_tokens);
    std::vector<int32_t> ids;
    if (const auto* text = std::get_if<std::string_view>(&request.prefix)) {
        std::string prompt(*text);
        const bool templated = cfg.use_chat_template && !model.chat_template_format.empty();
        if (templated)
            prompt =
                rwkv_apply_chat_template(model.chat_template_format, prompt, cfg.enable_thinking);
        ids = tokenizer.encode(prompt);
        if (templated && ids.size() >= 2 && model.id_bos >= 0 && ids[0] == model.id_bos &&
            ids[1] == model.id_bos)
            ids.erase(ids.begin());
    } else {
        const auto tokens = std::get<Span<const int32_t>>(request.prefix);
        if (cfg.use_chat_template)
            throw internal::ConfigError("use_chat_template requires a text prefix");
        if (!tokens.data() || tokens.empty() || tokens.size() > remaining)
            throw std::invalid_argument("invalid RWKV token prefix");
        ids.assign(tokens.begin(), tokens.end());
    }
    if (ids.size() > remaining || std::any_of(ids.begin(), ids.end(), [&](int32_t id) {
            return id < 0 || id >= model.vocab_size;
        }))
        throw std::invalid_argument("RWKV prefix exceeds the position or vocabulary range");
    return ids;
}

} // namespace rwkv
} // namespace trtmc
