/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "chat_encoder.h"

#include <algorithm>
#include <stdexcept>

namespace trtmc::inkling2_loop {
namespace {

std::int32_t role_token_id(ChatRole role, const SpecialTokenIds& ids) {
    switch (role) {
    case ChatRole::System:
        return ids.message_system;
    case ChatRole::User:
        return ids.message_user;
    case ChatRole::Assistant:
        return ids.message_model;
    case ChatRole::Tool:
        return ids.message_tool;
    }
    throw std::invalid_argument("Unknown Inkling2-Loop chat role");
}

std::string_view trim_ascii(std::string_view s) {
    while (!s.empty() &&
           (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n'))
        s.remove_prefix(1);
    while (!s.empty() &&
           (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n'))
        s.remove_suffix(1);
    return s;
}

} // namespace

void validate_special_token_ids(const Tokenizer& tokenizer, const SpecialTokenIds& ids) {
    struct Entry {
        const char* literal;
        std::int32_t actual;
    };
    const Entry required[] = {
        {"<|message_user|>", ids.message_user},
        {"<|message_model|>", ids.message_model},
        {"<|message_system|>", ids.message_system},
        {"<|message_tool|>", ids.message_tool},
        {"<|content_text|>", ids.content_text},
        {"<|content_image|>", ids.content_image},
        {"<|content_thinking|>", ids.content_thinking},
        {"<|content_model_end_sampling|>", ids.content_model_end_sampling},
        {"<|end_message|>", ids.end_message},
    };
    for (const auto& e : required) {
        if (tokenizer.special_token_id(e.literal) != e.actual)
            throw std::invalid_argument(
                std::string("Inkling2-Loop runtime.json special_token mismatch for ") + e.literal);
        if (ids.image_token == e.actual)
            throw std::invalid_argument(
                "Inkling2-Loop image_token collides with chat control token");
    }
    if (!tokenizer.is_special_token_id(ids.image_token))
        throw std::invalid_argument("Inkling2-Loop image_token is not a special added token");
}

std::string normalize_reasoning_effort(std::optional<bool> enable_thinking,
                                       std::optional<std::string_view> reasoning_effort) {
    if (reasoning_effort.has_value()) {
        const std::string_view key = trim_ascii(*reasoning_effort);
        if (key == "none" || key == "off" || key == "0" || key == "0.0")
            return "0";
        if (key == "minimal")
            return "0.1";
        if (key == "low")
            return "0.2";
        if (key == "medium")
            return "0.7";
        if (key == "high")
            return "0.9";
        if (key == "xhigh" || key == "max")
            return "0.99";
        throw std::invalid_argument("Unsupported Inkling2-Loop reasoning_effort: " +
                                    std::string(*reasoning_effort));
    }
    if (enable_thinking.has_value())
        return *enable_thinking ? "0.9" : "0";
    return "0.9";
}

std::string resolve_reasoning_effort(bool use_chat_template, std::optional<bool> enable_thinking,
                                     std::optional<std::string_view> reasoning_effort) {
    if (!use_chat_template && (enable_thinking.has_value() || reasoning_effort.has_value()))
        throw std::invalid_argument(
            "Inkling2-Loop enable_thinking and reasoning_effort require use_chat_template=true");
    return normalize_reasoning_effort(enable_thinking, reasoning_effort);
}

std::vector<std::int32_t> encode_chat_messages(const Tokenizer& tokenizer,
                                               const SpecialTokenIds& ids,
                                               const std::vector<ChatMessage>& messages,
                                               std::string_view effort_literal,
                                               std::size_t max_tokens) {
    std::vector<std::int32_t> out;
    auto append = [&](std::int32_t tok) {
        if (out.size() >= max_tokens)
            throw std::invalid_argument("Inkling2-Loop formatted prompt exceeds max_input_length");
        out.push_back(tok);
    };
    auto append_text = [&](std::string_view text) {
        const auto sub = tokenizer.encode_chat_text(text, max_tokens - out.size());
        out.insert(out.end(), sub.begin(), sub.end());
    };
    auto emit_effort = [&]() {
        append(ids.message_system);
        append(ids.content_text);
        append_text("Thinking effort level: " + std::string(effort_literal));
        append(ids.end_message);
    };

    bool effort_emitted = false;
    for (const auto& msg : messages) {
        if (!effort_emitted && msg.role != ChatRole::System) {
            emit_effort();
            effort_emitted = true;
        }
        const std::int32_t rtok = role_token_id(msg.role, ids);
        for (const auto& part : msg.parts) {
            if (part.kind == ChatPartKind::Image) {
                if (msg.role != ChatRole::User && msg.role != ChatRole::Tool)
                    throw std::invalid_argument(
                        "Inkling2-Loop image content is only supported for user and tool messages");
                if (part.image_tokens <= 0)
                    throw std::invalid_argument("Inkling2-Loop image token count must be positive");
                append(rtok);
                append(ids.content_image);
                if (out.size() + static_cast<std::size_t>(part.image_tokens) > max_tokens)
                    throw std::invalid_argument(
                        "Inkling2-Loop formatted prompt exceeds max_input_length");
                out.insert(out.end(), static_cast<std::size_t>(part.image_tokens), ids.image_token);
                append(ids.end_message);
            } else if (part.kind == ChatPartKind::Reasoning) {
                if (msg.role != ChatRole::Assistant)
                    throw std::invalid_argument(
                        "Inkling2-Loop reasoning content is only supported for assistant messages");
                append(rtok);
                append(ids.content_thinking);
                append_text(part.text);
                append(ids.end_message);
            } else {
                append(rtok);
                append(ids.content_text);
                append_text(part.text);
                append(ids.end_message);
            }
        }
        if (msg.role == ChatRole::Assistant)
            append(ids.content_model_end_sampling);
    }
    if (!effort_emitted)
        emit_effort();
    return out;
}

} // namespace trtmc::inkling2_loop
