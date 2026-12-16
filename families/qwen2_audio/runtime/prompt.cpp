/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/qwen2_audio/runtime/prompt.h"

#include <stdexcept>

namespace trtmc::qwen2_audio {
namespace {

const char* role_name(internal::MessageRole role) {
    switch (role) {
    case internal::MessageRole::System:
        return "system";
    case internal::MessageRole::User:
        return "user";
    case internal::MessageRole::Assistant:
        return "assistant";
    default:
        throw std::invalid_argument("Qwen2-Audio supports system, user, and assistant messages");
    }
}

} // namespace

Prompt make_prompt(const internal::AudioTextToTextRequest& request, const RuntimeConfig& config,
                   const ITokenizer& tokenizer) {
    if (request.messages.empty())
        throw std::invalid_argument("Qwen2-Audio requires at least one message");
    const auto budget = static_cast<std::size_t>(config.capacity - 1);
    const auto text_bytes = budget * 32;
    Prompt prompt;
    std::string rendered;
    if (request.messages[0].role != internal::MessageRole::System)
        rendered = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n";
    std::size_t media_tokens = 0;

    for (const auto& message : request.messages) {
        if (rendered.size() > text_bytes)
            throw std::invalid_argument("Qwen2-Audio prompt is too long");
        rendered += "<|im_start|>";
        rendered += role_name(message.role);
        rendered += '\n';
        for (const auto& part : message.parts) {
            if (const auto* text = std::get_if<internal::TextPartView>(&part)) {
                if (rendered.size() > text_bytes ||
                    text->text.size() > text_bytes - rendered.size())
                    throw std::invalid_argument("Qwen2-Audio prompt is too long");
                if (text->text.find("<|") != std::string_view::npos ||
                    (!text->text.empty() && text->text.front() == '|' && rendered.back() == '<'))
                    throw std::invalid_argument(
                        "Qwen2-Audio text may not contain reserved ChatML markers");
                rendered += text->text;
                continue;
            }
            const auto& audio = std::get<internal::AudioView>(part);
            const auto default_rate = static_cast<std::uint32_t>(config.frontend.sample_rate);
            if (audio.sample_rate.value_or(default_rate) != default_rate)
                throw std::invalid_argument("Qwen2-Audio requires 16,000 Hz PCM");
            const auto [frames, count] =
                audio_lengths(audio.samples.size(), audio.channels, config.frontend);
            media_tokens += static_cast<std::size_t>(count);
            if (media_tokens > budget || rendered.size() > text_bytes)
                throw std::invalid_argument("Qwen2-Audio audio exceeds the context");
            prompt.clips.push_back({audio, frames, count});
            rendered += "Audio " + std::to_string(prompt.clips.size()) +
                        ": <|audio_bos|><|AUDIO|><|audio_eos|>\n";
        }
        rendered += "<|im_end|>\n";
    }
    if (prompt.clips.empty())
        throw std::invalid_argument("Qwen2-Audio requires at least one audio clip");
    rendered += "<|im_start|>assistant\n";
    std::size_t next = 0;
    for (const auto id : tokenizer.encode(rendered, budget - media_tokens + prompt.clips.size())) {
        if (id < 0 || id >= config.vocab_size)
            throw std::invalid_argument("Qwen2-Audio prompt token is outside the vocabulary");
        if (id != config.audio_token_id) {
            if (prompt.ids.size() == budget)
                throw std::invalid_argument("Qwen2-Audio prompt fills the context");
            prompt.ids.push_back(id);
            continue;
        }
        if (next >= prompt.clips.size())
            throw std::logic_error("unexpected Qwen2-Audio token");
        const auto count = static_cast<std::size_t>(prompt.clips[next++].tokens);
        if (count > budget - prompt.ids.size())
            throw std::invalid_argument("Qwen2-Audio prompt fills the context");
        prompt.ids.insert(prompt.ids.end(), count, id);
    }
    if (next != prompt.clips.size())
        throw std::logic_error("Qwen2-Audio prompt lost an audio token");
    return prompt;
}

} // namespace trtmc::qwen2_audio
