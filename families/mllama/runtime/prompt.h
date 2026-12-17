/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/language.h"

#include <string>
#include <vector>

namespace trtmc::mllama {

struct ChatPrompt {
    // The released chat template rendered with add_generation_prompt.
    std::string text;
    internal::ImageView image;
};

// User and assistant turns with exactly one image, in a user turn, rendered
// as the released Llama 3.2 Vision chat template renders them. A system
// message is refused: the template stamps it with the current date. Text that
// contains a reserved (added-token) string is refused rather than tokenized
// as that token.
ChatPrompt render_chat(Span<const internal::ImagesTextMessage> messages,
                       Span<const internal::ToolDefinitionView> tools,
                       const std::vector<std::string>& reserved_text);

// HF clean_up_tokenization: the space removal the released tokenizer applies
// when it decodes (clean_up_tokenization_spaces=true).
std::string clean_up_tokenization(std::string text);

} // namespace trtmc::mllama
