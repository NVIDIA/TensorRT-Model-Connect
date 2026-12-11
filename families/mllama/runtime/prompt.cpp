/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mllama/runtime/prompt.h"

#include <stdexcept>
#include <utility>
#include <variant>

namespace trtmc::mllama {

ChatPrompt render_chat(Span<const internal::ImagesTextMessage> messages,
                       Span<const internal::ToolDefinitionView> tools,
                       const std::vector<std::string>& reserved_text) {
    if (!tools.empty())
        throw std::invalid_argument("Mllama does not expose tools");
    if (messages.empty())
        throw std::invalid_argument("Mllama requires at least one message");
    ChatPrompt prompt;
    prompt.text = "<|begin_of_text|>";
    std::size_t images = 0;
    for (const auto& message : messages) {
        const char* role = nullptr;
        if (message.role == internal::MessageRole::User)
            role = "user";
        else if (message.role == internal::MessageRole::Assistant)
            role = "assistant";
        else if (message.role == internal::MessageRole::System)
            throw std::invalid_argument("Mllama does not take a system message: the released chat "
                                        "template stamps it with the current date");
        else
            throw std::invalid_argument("Mllama messages are user or assistant turns");
        prompt.text += "<|start_header_id|>";
        prompt.text += role;
        prompt.text += "<|end_header_id|>\n\n";
        for (const auto& part : message.parts) {
            if (const auto* image = std::get_if<internal::ImageView>(&part)) {
                if (message.role != internal::MessageRole::User)
                    throw std::invalid_argument("Mllama images belong in user messages");
                prompt.image = *image;
                prompt.text += "<|image|>";
                ++images;
            } else if (const auto* text = std::get_if<internal::TextPartView>(&part)) {
                for (const auto& reserved : reserved_text)
                    if (!reserved.empty() && text->text.find(reserved) != std::string_view::npos)
                        throw std::invalid_argument("Mllama text contains the special token " +
                                                    reserved);
                prompt.text += text->text;
            } else {
                throw std::invalid_argument("Mllama messages contain only images and text");
            }
        }
        prompt.text += "<|eot_id|>";
    }
    if (messages[messages.size() - 1].role != internal::MessageRole::User)
        throw std::invalid_argument("Mllama generates the reply to a final user message");
    if (images != 1)
        throw std::invalid_argument("Mllama takes exactly one image per request");
    prompt.text += "<|start_header_id|>assistant<|end_header_id|>\n\n";
    return prompt;
}

std::string clean_up_tokenization(std::string text) {
    static const std::pair<const char*, const char*> kReplacements[] = {
        {" .", "."},     {" ?", "?"},   {" !", "!"},   {" ,", ","},     {" ' ", "'"},
        {" n't", "n't"}, {" 'm", "'m"}, {" 's", "'s"}, {" 've", "'ve"}, {" 're", "'re"},
    };
    // Each replacement runs over the whole text before the next, as Python's
    // chained str.replace calls.
    for (const auto& [from, to] : kReplacements) {
        const std::string pattern(from), replacement(to);
        std::string result;
        std::size_t start = 0;
        for (std::size_t found; (found = text.find(pattern, start)) != std::string::npos;
             start = found + pattern.size())
            result.append(text, start, found - start).append(replacement);
        result.append(text, start, std::string::npos);
        text = std::move(result);
    }
    return text;
}

} // namespace trtmc::mllama
