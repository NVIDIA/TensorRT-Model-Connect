/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/audioflamingo3/runtime/prompt.h"

#include <stdexcept>
#include <string_view>

namespace trtmc::audioflamingo3 {
namespace {

const char* role_name(PromptRole role) {
    switch (role) {
    case PromptRole::System:
        return "system";
    case PromptRole::User:
        return "user";
    case PromptRole::Assistant:
        return "assistant";
    }
    throw std::invalid_argument("Unknown Audio Flamingo 3 message role");
}

} // namespace

RenderedPrompt render_chat(const std::vector<PromptMessage>& messages,
                           const std::string& default_system, const PromptTokens& tokens) {
    if (messages.empty())
        throw std::invalid_argument("Audio Flamingo 3 requests need at least one message");
    RenderedPrompt prompt;
    std::string* out = &prompt.before;
    if (messages.front().role != PromptRole::System)
        *out += tokens.message_start + "system\n" + default_system + tokens.message_end + "\n";
    for (const auto& message : messages) {
        if (message.text.find(tokens.audio) != std::string::npos)
            throw std::invalid_argument(
                "Audio Flamingo 3 text must not contain the audio placeholder " + tokens.audio);
        *out += tokens.message_start + role_name(message.role) + "\n";
        if (message.audio) {
            if (prompt.audio)
                throw std::invalid_argument("Audio Flamingo 3 accepts one audio clip per request");
            prompt.audio = true;
            out = &prompt.after;
        }
        *out += message.text + tokens.message_end + "\n";
    }
    *out += tokens.message_start + "assistant\n";
    return prompt;
}

std::string replace_invalid_utf8(const std::string& bytes) {
    static constexpr std::string_view replacement{"\xef\xbf\xbd"};
    const auto byte = [&](std::size_t i) { return static_cast<unsigned char>(bytes[i]); };
    std::string out;
    out.reserve(bytes.size());
    for (std::size_t i = 0; i < bytes.size();) {
        const unsigned char lead = byte(i);
        if (lead < 0x80) {
            out += static_cast<char>(lead);
            ++i;
            continue;
        }
        // Well-formed sequences (Unicode Table 3-7): the second byte's range depends on the lead
        // byte.
        std::size_t length = 0;
        unsigned char low = 0x80, high = 0xbf;
        if (lead >= 0xc2 && lead <= 0xdf) {
            length = 2;
        } else if (lead >= 0xe0 && lead <= 0xef) {
            length = 3;
            low = lead == 0xe0 ? 0xa0 : 0x80;
            high = lead == 0xed ? 0x9f : 0xbf;
        } else if (lead >= 0xf0 && lead <= 0xf4) {
            length = 4;
            low = lead == 0xf0 ? 0x90 : 0x80;
            high = lead == 0xf4 ? 0x8f : 0xbf;
        }
        std::size_t valid = length ? 1 : 0;
        if (length && i + 1 < bytes.size() && byte(i + 1) >= low && byte(i + 1) <= high) {
            valid = 2;
            while (valid < length && i + valid < bytes.size() && byte(i + valid) >= 0x80 &&
                   byte(i + valid) <= 0xbf)
                ++valid;
        }
        if (length && valid == length) {
            out.append(bytes, i, length);
            i += length;
        } else {
            out += replacement;
            i += valid ? valid : 1;
        }
    }
    return out;
}

} // namespace trtmc::audioflamingo3
