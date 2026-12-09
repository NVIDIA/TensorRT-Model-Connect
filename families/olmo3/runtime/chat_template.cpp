/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/olmo3/runtime/chat_template.h"

#include <limits>
#include <stdexcept>

namespace trtmc::olmo3 {

namespace {
constexpr std::string_view system_start = "<|im_start|>system\n";
constexpr std::string_view default_system =
    "You are a helpful function-calling AI assistant. You do not currently have access to any "
    "functions. <functions></functions>";
constexpr std::string_view user_start = "<|im_end|>\n<|im_start|>user\n";
constexpr std::string_view assistant_start = "<|im_end|>\n<|im_start|>assistant\n";
} // namespace

std::size_t chat_text_bytes(std::string_view user, std::string_view system_prompt) {
    const auto system = system_prompt.empty() ? default_system : system_prompt;
    constexpr auto framing = system_start.size() + user_start.size() + assistant_start.size();
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    if (user.size() > max - framing || system.size() > max - framing - user.size())
        throw std::length_error("Olmo 3 chat input is too large");
    return framing + system.size() + user.size();
}

std::string render_chat(std::string_view user, std::string_view system_prompt) {
    std::string prompt;
    prompt.reserve(chat_text_bytes(user, system_prompt));
    prompt.append(system_start);
    prompt.append(system_prompt.empty() ? default_system : system_prompt);
    prompt.append(user_start);
    prompt.append(user);
    prompt.append(assistant_start);
    return prompt;
}

} // namespace trtmc::olmo3
