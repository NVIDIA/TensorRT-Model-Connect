/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "tokenizer.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::qwen4_moe {

enum class ChatRole { System, User, Assistant };

struct MediaSpan {
    bool is_video{false};
    // For images: 1 entry with height*width tokens.
    // For videos: one entry per temporal group with its midpoint timestamp and h*w tokens.
    struct Group {
        std::int32_t token_count{0};
        double timestamp{0.0};
    };
    std::vector<Group> groups;
};

struct ChatPart {
    bool is_media{false};
    std::string text;
    MediaSpan media;
};

struct ChatMessage {
    ChatRole role{ChatRole::User};
    std::vector<ChatPart> parts;
    std::string reasoning;
};

struct SpecialTokenIds {
    std::int32_t endoftext{-1};
    std::int32_t im_start{-1};
    std::int32_t im_end{-1};
    std::int32_t vision_start{-1};
    std::int32_t vision_end{-1};
    std::int32_t image_pad{-1};
    std::int32_t video_pad{-1};
    std::int32_t think_start{-1};
    std::int32_t think_end{-1};
};

// Normalize (enable_thinking, reasoning_effort) to one of {"off", "low", "high", "xhigh"}.
std::string normalize_reasoning_effort(std::optional<bool> enable_thinking,
                                       std::optional<std::string_view> reasoning_effort);

// Render Qwen4 chat turns into token IDs using segment-based anti-injection encoding.
// Only scaffolding emits control token IDs; data text is encoded with encode_ordinary().
std::vector<std::int32_t>
encode_chat_messages(const Tokenizer& tokenizer, const SpecialTokenIds& ids,
                     const std::vector<ChatMessage>& messages, std::string_view reasoning_effort,
                     bool add_generation_prompt = true, std::size_t token_budget = 0);

} // namespace trtmc::qwen4_moe
