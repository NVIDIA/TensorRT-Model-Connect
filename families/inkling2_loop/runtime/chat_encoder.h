/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::inkling2_loop {

struct SpecialTokenIds {
    std::int32_t message_user{0};
    std::int32_t message_model{0};
    std::int32_t message_system{0};
    std::int32_t message_tool{0};
    std::int32_t content_text{0};
    std::int32_t content_image{0};
    std::int32_t content_thinking{0};
    std::int32_t content_model_end_sampling{0};
    std::int32_t end_message{0};
    std::int32_t image_token{0};
};

enum class ChatRole {
    System,
    User,
    Assistant,
    Tool,
};

enum class ChatPartKind {
    Text,
    Image,
    Reasoning,
};

struct ChatPart {
    ChatPartKind kind{ChatPartKind::Text};
    std::string_view text;
    std::int32_t image_tokens{0};
};

struct ChatMessage {
    ChatRole role{ChatRole::User};
    std::vector<ChatPart> parts;
};

// Validate that runtime.json control token IDs match the tokenizer's special added tokens.
void validate_special_token_ids(const Tokenizer& tokenizer, const SpecialTokenIds& ids);

// Normalize reasoning_effort string (none/minimal/low/medium/high/xhigh/max) into the exact
// literal emitted by Inkling 2's chat_template.jinja ("0", "0.1", "0.2", "0.7", "0.9", "0.99").
std::string normalize_reasoning_effort(std::optional<bool> enable_thinking,
                                       std::optional<std::string_view> reasoning_effort);

// Validate and normalize reasoning options with respect to whether chat templating is enabled.
std::string resolve_reasoning_effort(bool use_chat_template, std::optional<bool> enable_thinking,
                                     std::optional<std::string_view> reasoning_effort);

// Encode chat messages matching thinkingmachines/Inkling-2-Mini chat_template.jinja.
std::vector<std::int32_t> encode_chat_messages(const Tokenizer& tokenizer,
                                               const SpecialTokenIds& ids,
                                               const std::vector<ChatMessage>& messages,
                                               std::string_view effort_literal,
                                               std::size_t max_tokens);

} // namespace trtmc::inkling2_loop
