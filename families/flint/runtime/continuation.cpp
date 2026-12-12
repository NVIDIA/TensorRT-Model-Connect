/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/flint/runtime/continuation.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace trtmc::flint {
namespace {
using namespace internal;
Span<const ConfigField> fields() {
    static const ConfigField values[] = {
        {"max_new_tokens", ConfigKind::I64, ConfigValue{std::int64_t{128}},
         "Maximum number of generated tokens"},
        {"temperature", ConfigKind::F64, ConfigValue{1.0}, "Sampling temperature"},
        {"top_k", ConfigKind::I64, ConfigValue{std::int64_t{1}},
         "Top-k cutoff; nonpositive allows the full vocabulary"},
        {"top_p", ConfigKind::F64, ConfigValue{1.0}, "Nucleus probability cutoff"},
        {"min_p", ConfigKind::F64, ConfigValue{0.0}, "Minimum relative token probability"},
        {"seed", ConfigKind::I64, ConfigValue{std::int64_t{-1}},
         "Sampling seed; negative selects the family default"},
        {"eos_token_id", ConfigKind::I64, ConfigValue{std::int64_t{-1}},
         "End token override; negative uses checkpoint end tokens, out-of-vocabulary never "
         "matches"},
        {"use_chat_template", ConfigKind::Bool, ConfigValue{false},
         "Frame a single user message for generation"},
        {"system_prompt", ConfigKind::String, ConfigValue{std::string_view{}},
         "Optional system message for a templated prompt"},
        {"generation_mode", ConfigKind::String, ConfigValue{std::string_view{"auto"}},
         "Autoregressive generation; framing follows use_chat_template"},
    };
    return values;
}
std::int32_t integer(ConfigView values, std::string_view name) {
    auto value = *config_get<std::int64_t>(values, fields(), name);
    if (value < std::numeric_limits<std::int32_t>::min() ||
        value > std::numeric_limits<std::int32_t>::max())
        throw ConfigError(std::string(name) + " exceeds the int32 range");
    return static_cast<std::int32_t>(value);
}
float real(ConfigView values, std::string_view name, double maximum) {
    auto value = *config_get<double>(values, fields(), name);
    if (!std::isfinite(value) || value < 0 || value > maximum ||
        (value != 0 && static_cast<float>(value) == 0))
        throw ConfigError(std::string(name) + " exceeds its supported range");
    return static_cast<float>(value);
}
void validate_string(std::string_view input) {
    if (!input.empty() && !input.data())
        throw std::invalid_argument("Flint text has no storage");
    if (input.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
        throw ConfigError("Flint prompt exceeds tokenizer capacity");
}
std::string clean_text(std::string text) {
    text.erase(std::remove(text.begin(), text.end(), '\0'), text.end());
    // Preserve nested matches exposed by a deletion without repeatedly shifting the suffix.
    for (const std::string_view marker : {"<think>", "</think>"}) {
        std::size_t kept = 0;
        for (char c : text) {
            text[kept++] = c;
            if (kept >= marker.size() &&
                text.compare(kept - marker.size(), marker.size(), marker) == 0)
                kept -= marker.size();
        }
        text.resize(kept);
    }
    std::string escaped;
    for (std::size_t first = 0; first < text.size();) {
        const auto next = text.find('<', first);
        escaped.append(text, first, next == std::string::npos ? next : next - first);
        if (next == std::string::npos)
            break;
        first = next + 1;
        for (std::string_view label : {"|begin_of_text|", "|end_of_text|", "|system|",
                                       "|developer|", "|user|", "|assistant|", "|observation|"}) {
            const auto end = first + label.size();
            if (end < text.size() && text[end] == '>' &&
                text.compare(first, label.size(), label) == 0) {
                escaped.append("&lt;").append(label).append("&gt;");
                first = end + 1;
                break;
            }
        }
        if (first == next + 1)
            escaped.push_back('<');
    }
    return escaped;
}
} // namespace

Continuation::Continuation(const ITokenizer& tokenizer, std::int32_t vocab, std::int32_t limit,
                           Decode decode)
    : tokenizer_(tokenizer), vocab_(vocab), limit_(limit), decode_(std::move(decode)) {}
internal::TaskInstance Continuation::binding() {
    return internal::bind<internal::ITextContinuation>(*this, fields());
}

void Continuation::check_context_bytes(std::size_t bytes) const {
    const auto bound = tokenizer_.maximum_bytes_per_token();
    if (bound && bytes && (bytes - 1) / bound >= static_cast<std::size_t>(limit_))
        throw internal::ConfigError("Flint request exceeds the built context capacity");
}
void Continuation::validate_count(std::size_t count, const TextGenerationConfig& cfg) const {
    if (count == 0)
        throw std::invalid_argument("Flint requires a non-empty prefix");
    if (cfg.max_new_tokens > limit_ ||
        count > static_cast<std::size_t>(limit_ - cfg.max_new_tokens))
        throw internal::ConfigError("Flint request exceeds the built context capacity");
}
TextResult Continuation::decode(const std::vector<std::int32_t>& ids,
                                const TextGenerationConfig& cfg) const {
    validate_count(ids.size(), cfg);
    for (auto id : ids)
        if (id < 0 || id >= vocab_)
            throw std::invalid_argument("Flint token outside vocabulary");
    return decode_(ids, cfg);
}
TextResult Continuation::generate(std::string_view prompt, const TextGenerationConfig& cfg) {
    if (cfg.max_new_tokens < 0)
        throw std::invalid_argument("negative Flint output budget");
    if (!cfg.lora_adapter_id.empty() || cfg.stop_on_boxed_answer)
        throw std::invalid_argument("unsupported Flint adapter/stop condition");
    validate_string(prompt);
    std::string text;
    if (cfg.use_chat_template) {
        if (!cfg.system_prompt.empty())
            text = "<|system|>" + clean_text(cfg.system_prompt);
        text += "<|user|>" + clean_text(std::string(prompt)) + "<|assistant|>";
    } else {
        if (!cfg.system_prompt.empty())
            throw std::invalid_argument("Flint system_prompt requires the chat template");
        check_context_bytes(prompt.size());
        text = prompt;
    }
    validate_string(text);
    check_context_bytes(text.size());
    return decode(tokenizer_.encode(text), cfg);
}
TextResult Continuation::run(const internal::TextContinuationRequest& request,
                             internal::ConfigView values) {
    internal::validate_config(fields(), values);
    TextGenerationConfig cfg;
    cfg.max_new_tokens = integer(values, "max_new_tokens");
    if (cfg.max_new_tokens < 0)
        throw internal::ConfigError("max_new_tokens must be nonnegative");
    cfg.top_k = integer(values, "top_k");
    cfg.seed = integer(values, "seed");
    cfg.eos_token_id = integer(values, "eos_token_id");
    cfg.temperature = real(values, "temperature", std::numeric_limits<float>::max());
    cfg.top_p = real(values, "top_p", 1.0);
    cfg.min_p = real(values, "min_p", 1.0);
    cfg.use_chat_template = *internal::config_get<bool>(values, fields(), "use_chat_template");
    const auto system = *internal::config_get<std::string_view>(values, fields(), "system_prompt");
    const auto mode = *internal::config_get<std::string_view>(values, fields(), "generation_mode");
    if (mode != "auto" && mode != "raw" && mode != "chat")
        throw internal::ConfigError("unsupported Flint generation_mode");
    if (!system.empty() && !cfg.use_chat_template)
        throw internal::ConfigError("system_prompt requires use_chat_template");
    if (const auto* text = std::get_if<std::string_view>(&request.prefix)) {
        validate_string(*text);
        validate_string(system);
        // Templating may remove arbitrary stretches of text. A sparse vocabulary may
        // also omit unrepresentable pieces, so these borrowed inputs need their own bound.
        constexpr std::size_t max_transport_bytes = 1024 * 1024;
        if ((cfg.use_chat_template || tokenizer_.maximum_bytes_per_token() == 0) &&
            (text->size() > max_transport_bytes ||
             system.size() > max_transport_bytes - text->size()))
            throw std::invalid_argument("Flint borrowed prompt exceeds the 1 MiB transport limit");
        if (!system.empty())
            cfg.system_prompt = system;
        return generate(*text, cfg);
    }
    if (cfg.use_chat_template || !system.empty())
        throw internal::ConfigError("Flint token IDs already include prompt framing");
    auto ids = std::get<Span<const std::int32_t>>(request.prefix);
    validate_count(ids.size(), cfg);
    if (!ids.data() || reinterpret_cast<std::uintptr_t>(ids.data()) % alignof(std::int32_t))
        throw std::invalid_argument("Flint token IDs require aligned storage");
    return decode({ids.begin(), ids.end()}, cfg);
}
} // namespace trtmc::flint
