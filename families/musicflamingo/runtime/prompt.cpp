/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/musicflamingo/runtime/prompt.h"

#include <algorithm>
#include <stdexcept>
#include <string_view>

namespace trtmc::musicflamingo {
namespace {

constexpr std::size_t kMaxWindows = 40;

const char* role_name(internal::MessageRole role) {
    switch (role) {
    case internal::MessageRole::System:
        return "system";
    case internal::MessageRole::User:
        return "user";
    case internal::MessageRole::Assistant:
        return "assistant";
    default:
        throw std::invalid_argument("Music Flamingo supports system, user, and assistant messages");
    }
}

std::size_t split_audio(Prompt& prompt, const internal::AudioView& audio,
                        const FrontendConfig& config, std::size_t token_budget) {
    const auto rate = static_cast<std::uint32_t>(config.sample_rate);
    if (audio.sample_rate.value_or(rate) != rate)
        throw std::invalid_argument("Music Flamingo requires 16,000 Hz PCM");
    if (audio.channels == 0 || audio.channels > 32 || audio.samples.empty() ||
        audio.samples.data() == nullptr || audio.samples.size() % audio.channels != 0)
        throw std::invalid_argument(
            "Music Flamingo requires whole PCM frames with 1 to 32 channels");

    const auto chunk_frames = static_cast<std::size_t>(config.chunk_samples);
    const auto frames = std::min(audio.samples.size() / audio.channels, chunk_frames * kMaxWindows);
    std::size_t token_count = 0;
    for (std::size_t offset = 0; offset < frames; offset += chunk_frames) {
        const auto count = std::min(chunk_frames, frames - offset) * audio.channels;
        // A short trailing window contributes no pooled feature rows.
        if (offset != 0 &&
            count / audio.channels <= 2 * static_cast<std::size_t>(config.hop_length))
            break;
        const auto [conv_frames, tokens] = audio_lengths(count, audio.channels, config);
        if (static_cast<std::size_t>(tokens) > token_budget - token_count)
            throw std::invalid_argument("Music Flamingo audio exceeds the context");
        token_count += static_cast<std::size_t>(tokens);
        const internal::AudioView window{{audio.samples.data() + offset * audio.channels, count},
                                         audio.sample_rate,
                                         audio.channels};
        prompt.clips.push_back({window, conv_frames, tokens});
    }
    return token_count;
}

void append_text(std::string& text, std::string_view addition, std::size_t budget) {
    if (text.size() > budget || addition.size() > budget - text.size())
        throw std::invalid_argument("Music Flamingo prompt is too long");
    text += addition;
}

void validate_text(std::string_view text) {
    for (const auto marker : {"<|", "<sound>", "<speech>", "<vila/sentinel>", "[BOS]", "[PAD]"}) {
        if (text.find(marker) != std::string_view::npos)
            throw std::invalid_argument("Music Flamingo text may not contain reserved markers");
    }
}

} // namespace

Prompt make_prompt(const internal::AudioTextToTextRequest& request, const RuntimeConfig& config,
                   const ITokenizer& tokenizer) {
    if (request.messages.empty())
        throw std::invalid_argument("Music Flamingo requires at least one message");
    const auto budget = static_cast<std::size_t>(config.capacity - 1);
    const auto text_bytes = budget * 32;
    Prompt prompt;
    std::string rendered;
    if (request.messages[0].role != internal::MessageRole::System) {
        append_text(rendered, "<|im_start|>system\n", text_bytes);
        append_text(rendered, config.system_message, text_bytes);
        append_text(rendered, "<|im_end|>\n", text_bytes);
    }
    std::size_t media_tokens = 0;

    for (const auto& message : request.messages) {
        append_text(rendered, "<|im_start|>", text_bytes);
        append_text(rendered, role_name(message.role), text_bytes);
        append_text(rendered, "\n", text_bytes);
        std::string text;
        bool has_audio = false;
        for (const auto& part : message.parts) {
            if (const auto* words = std::get_if<internal::TextPartView>(&part)) {
                append_text(text, words->text, text_bytes - rendered.size());
                continue;
            }
            if (!prompt.clips.empty())
                throw std::invalid_argument(
                    "Music Flamingo accepts one audio recording per request");
            media_tokens =
                split_audio(prompt, std::get<internal::AudioView>(part), config.frontend, budget);
            has_audio = true;
        }
        validate_text(text);
        if (has_audio)
            append_text(rendered, "<|sound_bos|><sound><|sound_eos|>", text_bytes);
        append_text(rendered, text, text_bytes);
        append_text(rendered, "<|im_end|>\n", text_bytes);
    }
    if (prompt.clips.empty())
        throw std::invalid_argument("Music Flamingo requires one audio recording");
    append_text(rendered, "<|im_start|>assistant\n", text_bytes);
    bool found_audio = false;
    for (const auto id : tokenizer.encode(rendered, budget - media_tokens + 1)) {
        if (id < 0 || id >= config.vocab_size)
            throw std::invalid_argument("Music Flamingo prompt token is outside the vocabulary");
        const auto count = id == config.audio_token_id ? media_tokens : 1;
        if (count > budget - prompt.ids.size())
            throw std::invalid_argument("Music Flamingo prompt fills the context");
        if (id == config.audio_token_id) {
            if (found_audio)
                throw std::logic_error("unexpected Music Flamingo audio token");
            found_audio = true;
        }
        prompt.ids.insert(prompt.ids.end(), count, id);
    }
    if (!found_audio)
        throw std::logic_error("Music Flamingo prompt lost the audio token");
    return prompt;
}

} // namespace trtmc::musicflamingo
