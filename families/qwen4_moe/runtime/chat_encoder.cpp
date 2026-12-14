/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "chat_encoder.h"

#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace trtmc::qwen4_moe {
namespace {

std::string strip_ascii_ws(std::string_view s) {
    std::size_t first = 0;
    while (first < s.size() && (s[first] == ' ' || s[first] == '\t' || s[first] == '\n' ||
                                s[first] == '\r' || s[first] == '\v' || s[first] == '\f')) {
        ++first;
    }
    std::size_t last = s.size();
    while (last > first && (s[last - 1] == ' ' || s[last - 1] == '\t' || s[last - 1] == '\n' ||
                            s[last - 1] == '\r' || s[last - 1] == '\v' || s[last - 1] == '\f')) {
        --last;
    }
    return std::string(s.substr(first, last - first));
}

std::string lstrip_ascii_ws(std::string_view s) {
    std::size_t first = 0;
    while (first < s.size() && (s[first] == ' ' || s[first] == '\t' || s[first] == '\n' ||
                                s[first] == '\r' || s[first] == '\v' || s[first] == '\f')) {
        ++first;
    }
    return std::string(s.substr(first));
}

std::string rstrip_ascii_ws(std::string_view s) {
    std::size_t last = s.size();
    while (last > 0 && (s[last - 1] == ' ' || s[last - 1] == '\t' || s[last - 1] == '\n' ||
                        s[last - 1] == '\r' || s[last - 1] == '\v' || s[last - 1] == '\f')) {
        --last;
    }
    return std::string(s.substr(0, last));
}

void append_checked(std::vector<std::int32_t>& dst, const std::vector<std::int32_t>& src,
                    std::size_t budget) {
    if (budget > 0 && src.size() > budget - dst.size())
        throw std::invalid_argument("Qwen4-MoE formatted prompt exceeds input token budget");
    dst.insert(dst.end(), src.begin(), src.end());
}

void push_checked(std::vector<std::int32_t>& dst, std::int32_t token_id, std::size_t budget) {
    if (budget > 0 && dst.size() >= budget)
        throw std::invalid_argument("Qwen4-MoE formatted prompt exceeds input token budget");
    dst.push_back(token_id);
}

void append_media_tokens(const Tokenizer& tokenizer, const SpecialTokenIds& ids,
                         const MediaSpan& media, std::vector<std::int32_t>& out,
                         std::size_t budget) {
    if (media.groups.empty())
        throw std::invalid_argument("Qwen4-MoE media part must contain at least one visual group");
    if (!media.is_video) {
        if (media.groups.size() != 1 || media.groups[0].token_count <= 0)
            throw std::invalid_argument("Qwen4-MoE image part must contain one non-empty group");
        const auto count = static_cast<std::size_t>(media.groups[0].token_count);
        if (budget > 0 && count + 2 > budget - out.size())
            throw std::invalid_argument("Qwen4-MoE image placeholders exceed input token budget");
        push_checked(out, ids.vision_start, budget);
        out.insert(out.end(), count, ids.image_pad);
        push_checked(out, ids.vision_end, budget);
        return;
    }
    // Mirrors Qwen4VLProcessor.replace_video_token inside outer <|vision_start|>...<|vision_end|>.
    push_checked(out, ids.vision_start, budget);
    for (const auto& grp : media.groups) {
        if (grp.token_count <= 0 || !std::isfinite(grp.timestamp))
            throw std::invalid_argument("Qwen4-MoE video group has invalid count or timestamp");
        std::ostringstream ts;
        ts.imbue(std::locale::classic());
        ts << '<' << std::fixed << std::setprecision(1) << grp.timestamp << " seconds>";
        append_checked(out, tokenizer.encode_ordinary(ts.str()), budget);
        const auto count = static_cast<std::size_t>(grp.token_count);
        if (budget > 0 && count + 2 > budget - out.size())
            throw std::invalid_argument("Qwen4-MoE video placeholders exceed input token budget");
        push_checked(out, ids.vision_start, budget);
        out.insert(out.end(), count, ids.video_pad);
        push_checked(out, ids.vision_end, budget);
    }
    push_checked(out, ids.vision_end, budget);
}

} // namespace

std::string normalize_reasoning_effort(std::optional<bool> enable_thinking,
                                       std::optional<std::string_view> reasoning_effort) {
    if (reasoning_effort.has_value()) {
        const auto e = *reasoning_effort;
        if (e != "off" && e != "low" && e != "high" && e != "xhigh")
            throw std::invalid_argument("Unsupported Qwen4-MoE reasoning_effort: " +
                                        std::string(e));
    }
    if (!enable_thinking.has_value()) {
        // Match Qwen4ChatEncoder reference default: omitted thinking controls select "high".
        return reasoning_effort.has_value() ? std::string(*reasoning_effort) : std::string("high");
    }
    if (*enable_thinking) {
        if (reasoning_effort.has_value() && *reasoning_effort == "off")
            throw std::invalid_argument("Conflicting Qwen4-MoE thinking controls: "
                                        "enable_thinking=true and reasoning_effort=off");
        return reasoning_effort.has_value() ? std::string(*reasoning_effort) : std::string("high");
    }
    if (reasoning_effort.has_value() && *reasoning_effort != "off")
        throw std::invalid_argument(
            "Conflicting Qwen4-MoE thinking controls: enable_thinking=false and reasoning_effort!="
            "off");
    return "off";
}

std::vector<std::int32_t>
encode_chat_messages(const Tokenizer& tokenizer, const SpecialTokenIds& ids,
                     const std::vector<ChatMessage>& messages, std::string_view reasoning_effort,
                     bool add_generation_prompt, std::size_t token_budget) {
    if (messages.empty())
        throw std::invalid_argument("Qwen4-MoE chat encoding requires at least one message");
    if (reasoning_effort != "off" && reasoning_effort != "low" && reasoning_effort != "high" &&
        reasoning_effort != "xhigh")
        throw std::invalid_argument("Invalid Qwen4-MoE reasoning_effort");

    std::vector<std::int32_t> out;
    const auto emit_sp = [&](std::string_view text) {
        append_checked(out, tokenizer.encode_with_special(text), token_budget);
    };
    const auto emit_data = [&](std::string_view text) {
        if (!text.empty())
            append_checked(out, tokenizer.encode_ordinary(text), token_budget);
    };

    // Qwen4ChatEncoder prepends a system turn stating the active reasoning effort.
    push_checked(out, ids.im_start, token_budget);
    emit_sp("system\n");
    emit_data("Reasoning effort is set to " + std::string(reasoning_effort) + ".");
    push_checked(out, ids.im_end, token_budget);
    emit_sp("\n");

    for (const auto& msg : messages) {
        if (msg.role == ChatRole::System) {
            push_checked(out, ids.im_start, token_budget);
            emit_sp("system\n");
            for (const auto& part : msg.parts) {
                if (part.is_media)
                    append_media_tokens(tokenizer, ids, part.media, out, token_budget);
                else
                    emit_data(part.text);
            }
            push_checked(out, ids.im_end, token_budget);
            emit_sp("\n");
        } else if (msg.role == ChatRole::User) {
            push_checked(out, ids.im_start, token_budget);
            emit_sp("user\n");
            for (const auto& part : msg.parts) {
                if (part.is_media)
                    append_media_tokens(tokenizer, ids, part.media, out, token_budget);
                else
                    emit_data(part.text);
            }
            push_checked(out, ids.im_end, token_budget);
            emit_sp("\n");
        } else if (msg.role == ChatRole::Assistant) {
            push_checked(out, ids.im_start, token_budget);
            emit_sp("assistant\n");
            push_checked(out, ids.think_start, token_budget);
            emit_data(strip_ascii_ws(msg.reasoning));
            push_checked(out, ids.think_end, token_budget);

            // Outer data-text whitespace normalization matching encoding_qwen4.py.
            std::vector<ChatPart> parts = msg.parts;
            for (auto& part : parts) {
                if (part.is_media)
                    break;
                if (part.text.empty())
                    continue;
                part.text = lstrip_ascii_ws(part.text);
                if (!part.text.empty())
                    break;
            }
            for (auto it = parts.rbegin(); it != parts.rend(); ++it) {
                if (it->is_media)
                    break;
                if (it->text.empty())
                    continue;
                it->text = rstrip_ascii_ws(it->text);
                if (!it->text.empty())
                    break;
            }
            for (const auto& part : parts) {
                if (part.is_media)
                    append_media_tokens(tokenizer, ids, part.media, out, token_budget);
                else
                    emit_data(part.text);
            }
            push_checked(out, ids.im_end, token_budget);
            emit_sp("\n");
        }
    }

    if (add_generation_prompt) {
        push_checked(out, ids.im_start, token_budget);
        emit_sp("assistant\n");
        push_checked(out, ids.think_start, token_budget);
        if (reasoning_effort == "off")
            push_checked(out, ids.think_end, token_budget);
    }
    return out;
}

} // namespace trtmc::qwen4_moe
