/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "chat_encoder.h"
#include "sampler.h"
#include "trtmc/internal/model.h"

#include <limits>
#include <stdexcept>

namespace trtmc::qwen4_moe::generation {
using namespace trtmc::internal;
struct RunOptions {
    std::optional<std::int32_t> max_new_tokens;
    SamplingParams sampling{};
    std::string reasoning_effort{"high"};
    bool use_chat_template{false};
};

inline Span<const ConfigField> option_schema(bool multimodal) {
    static const std::vector<ConfigField> text_fields{
        {"max_new_tokens", ConfigKind::I64, std::nullopt, "Generated token budget"},
        {"temperature", ConfigKind::F64, 0.0, "Sampling temperature (0 = greedy)"},
        {"top_k", ConfigKind::I64, std::int64_t{0}, "Top-k sampling (0 = full vocabulary)"},
        {"top_p", ConfigKind::F64, 1.0, "Nucleus sampling cumulative probability"},
        {"seed", ConfigKind::I64, std::int64_t{-1}, "Sampling seed (-1 = default)"},
        {"use_chat_template", ConfigKind::Bool, false, "Wrap prompt with Qwen4 chat encoder"},
        {"enable_thinking", ConfigKind::Bool, std::nullopt,
         "Enable Qwen4 thinking mode (maps to reasoning_effort)"},
        {"reasoning_effort", ConfigKind::String, std::nullopt,
         "Qwen4 reasoning effort: off, low, high, xhigh"},
    };
    static const std::vector<ConfigField> mm_fields{
        {"max_new_tokens", ConfigKind::I64, std::nullopt, "Generated token budget"},
        {"temperature", ConfigKind::F64, 0.0, "Sampling temperature (0 = greedy)"},
        {"top_k", ConfigKind::I64, std::int64_t{0}, "Top-k sampling (0 = full vocabulary)"},
        {"top_p", ConfigKind::F64, 1.0, "Nucleus sampling cumulative probability"},
        {"seed", ConfigKind::I64, std::int64_t{-1}, "Sampling seed (-1 = default)"},
        {"enable_thinking", ConfigKind::Bool, std::nullopt,
         "Enable Qwen4 thinking mode (maps to reasoning_effort)"},
        {"reasoning_effort", ConfigKind::String, std::nullopt,
         "Qwen4 reasoning effort: off, low, high, xhigh"},
    };
    const auto& chosen = multimodal ? mm_fields : text_fields;
    return {chosen.data(), chosen.size()};
}

inline RunOptions parse_options(ConfigView supplied, bool multimodal) {
    const auto schema = option_schema(multimodal);
    validate_config(schema, supplied);
    auto bounded_i32 = [&](const char* name, std::int32_t fallback, std::int32_t low,
                           std::int32_t high) -> std::int32_t {
        const auto val = config_get<std::int64_t>(supplied, schema, name).value_or(fallback);
        if (val < low || val > high)
            throw std::invalid_argument(std::string("Qwen4-MoE option out of range: ") + name);
        return static_cast<std::int32_t>(val);
    };
    RunOptions opts;
    if (const auto max_tok = config_get<std::int64_t>(supplied, schema, "max_new_tokens")) {
        if (*max_tok < 1 || *max_tok > 262144)
            throw std::invalid_argument("Qwen4-MoE option out of range: max_new_tokens");
        opts.max_new_tokens = static_cast<std::int32_t>(*max_tok);
    }
    opts.sampling.temperature = *config_get<double>(supplied, schema, "temperature");
    opts.sampling.top_k = bounded_i32("top_k", 0, 0, std::numeric_limits<std::int32_t>::max());
    opts.sampling.top_p = *config_get<double>(supplied, schema, "top_p");
    opts.sampling.seed = config_get<std::int64_t>(supplied, schema, "seed").value_or(-1);
    // Construct Sampler early to validate sampling parameters before running vision/decoder.
    (void)Sampler(opts.sampling);

    const auto enable_thinking = config_get<bool>(supplied, schema, "enable_thinking");
    const auto effort_sv = config_get<std::string_view>(supplied, schema, "reasoning_effort");
    opts.reasoning_effort = normalize_reasoning_effort(enable_thinking, effort_sv);
    opts.use_chat_template =
        multimodal ? true : *config_get<bool>(supplied, schema, "use_chat_template");
    return opts;
}

} // namespace trtmc::qwen4_moe::generation
