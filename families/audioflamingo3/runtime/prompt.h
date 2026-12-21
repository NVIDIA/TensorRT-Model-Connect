/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <string>
#include <vector>

namespace trtmc::audioflamingo3 {

enum class PromptRole { System, User, Assistant };

// One message of the checkpoint chat template: whether it carries the audio, and its text parts
// joined without a separator (the template places the audio placeholder before the text, whatever
// the part order).
struct PromptMessage {
    PromptRole role{PromptRole::User};
    bool audio{false};
    std::string text;
};

struct PromptTokens {
    std::string audio{"<sound>"};
    std::string message_start{"<|im_start|>"};
    std::string message_end{"<|im_end|>"};
};

// The rendered prompt split at the audio placeholder: `before` + placeholder + `after`. Without
// audio, the whole prompt is `before`.
struct RenderedPrompt {
    std::string before;
    std::string after;
    bool audio{false};
};

// The checkpoint chat template with the generation prompt: a default system message when the first
// message is not a system message, then "<|im_start|>role\n" + [placeholder] + text +
// "<|im_end|>\n" per message, then
// "<|im_start|>assistant\n". At most one message may carry the audio.
RenderedPrompt render_chat(const std::vector<PromptMessage>& messages,
                           const std::string& default_system, const PromptTokens& tokens);

// Python bytes.decode("utf-8", errors="replace"): every maximal ill-formed subsequence becomes
// U+FFFD, so text cut off inside a character stays valid UTF-8.
std::string replace_invalid_utf8(const std::string& bytes);

} // namespace trtmc::audioflamingo3
