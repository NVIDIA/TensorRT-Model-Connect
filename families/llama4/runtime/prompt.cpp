/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llama4/runtime/prompt.h"

#include <cctype>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace trtmc::llama4 {
namespace {

void push_id(std::vector<std::int32_t>& out, std::int32_t id, std::size_t budget) {
    if (out.size() >= budget)
        throw std::invalid_argument("Llama 4 prompt exceeds the built sequence capacity");
    out.push_back(id);
}

std::string_view trim_ascii_whitespace(std::string_view sv) {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front())))
        sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back())))
        sv.remove_suffix(1);
    return sv;
}

std::size_t image_token_cost(const ImageTilingPlan& plan, std::int32_t tokens_per_tile) {
    // <|image_start|> + optional tiled patches & separators + <|image|> + global patches +
    // <|image_end|>
    std::size_t cost = 3U + static_cast<std::size_t>(tokens_per_tile);
    const std::size_t local = static_cast<std::size_t>(plan.ratio_h) * plan.ratio_w;
    if (local > 1U) {
        cost += local * static_cast<std::size_t>(tokens_per_tile);
        cost += static_cast<std::size_t>(plan.ratio_h) * static_cast<std::size_t>(plan.ratio_w - 1);
        cost += static_cast<std::size_t>(plan.ratio_h);
    }
    return cost;
}

constexpr std::size_t kMaxRequestTileBytes = 256ULL << 20;

ProcessedImage prepare_image_view(const internal::ImageView& image, const PreprocessConfig& cfg,
                                  std::int32_t tokens_per_tile, std::size_t remaining_budget,
                                  std::size_t& total_tile_bytes) {
    constexpr std::size_t kFloatSize = sizeof(float);
    if (!image.data || image.format != internal::ImageFormat::Float32 || image.channels != 3 ||
        image.height == 0 || image.width == 0 ||
        image.height > std::numeric_limits<std::size_t>::max() / image.width / 3 / kFloatSize)
        throw std::invalid_argument("Llama 4 requires a contiguous Float32 RGB image");
    const std::size_t count = static_cast<std::size_t>(image.height) * image.width * 3;
    if (count * kFloatSize != image.byte_size)
        throw std::invalid_argument("Invalid Llama 4 Float32 RGB image byte_size");
    const auto plan = plan_image_tiling(image.height, image.width, cfg);
    if (image_token_cost(plan, tokens_per_tile) > remaining_budget)
        throw std::invalid_argument("Llama 4 image tokens exceed the built sequence capacity");
    const std::size_t tile_bytes = static_cast<std::size_t>(plan.num_tiles) * 3U *
                                   static_cast<std::size_t>(cfg.tile_size) *
                                   static_cast<std::size_t>(cfg.tile_size) * sizeof(std::uint16_t);
    if (tile_bytes > kMaxRequestTileBytes || total_tile_bytes > kMaxRequestTileBytes - tile_bytes)
        throw std::invalid_argument("Llama 4 request image tiles exceed host memory budget");
    total_tile_bytes += tile_bytes;
    return preprocess_image(static_cast<const float*>(image.data), count, image.height, image.width,
                            cfg);
}

void append_header_open(std::vector<std::int32_t>& out, const Tokenizer& tokenizer,
                        const PromptSpecialIds& ids, std::string_view role_name,
                        std::size_t budget) {
    push_id(out, ids.header_start, budget);
    tokenizer.encode_ordinary(role_name, out, budget);
    push_id(out, ids.header_end, budget);
}

void append_header(std::vector<std::int32_t>& out, const Tokenizer& tokenizer,
                   const PromptSpecialIds& ids, std::string_view role_name, std::size_t budget) {
    append_header_open(out, tokenizer, ids, role_name, budget);
    tokenizer.encode_ordinary("\n\n", out, budget);
}

void append_image_tokens(std::vector<std::int32_t>& out, const PromptSpecialIds& ids, int ratio_h,
                         int ratio_w, std::size_t budget) {
    push_id(out, ids.boi, budget);
    if (ratio_h * ratio_w > 1) {
        for (int yy = 0; yy < ratio_h; ++yy) {
            for (int xx = 0; xx < ratio_w; ++xx) {
                for (int p = 0; p < ids.tokens_per_tile; ++p)
                    push_id(out, ids.patch, budget);
                if (xx < ratio_w - 1)
                    push_id(out, ids.tile_x_sep, budget);
            }
            push_id(out, ids.tile_y_sep, budget);
        }
    }
    push_id(out, ids.image_placeholder, budget);
    for (int p = 0; p < ids.tokens_per_tile; ++p)
        push_id(out, ids.patch, budget);
    push_id(out, ids.eoi, budget);
}

void check_text_byte_bound(std::size_t current_bytes, std::size_t added_bytes,
                           std::size_t remaining_tokens, std::size_t max_token_bytes) {
    if (remaining_tokens == 0)
        throw std::invalid_argument("Llama 4 text input exceeds token budget");
    const std::size_t cap =
        remaining_tokens > std::numeric_limits<std::size_t>::max() / max_token_bytes
            ? std::numeric_limits<std::size_t>::max()
            : remaining_tokens * max_token_bytes;
    if (added_bytes > cap || current_bytes > cap - added_bytes)
        throw std::invalid_argument("Llama 4 text input exceeds token budget");
}

void flush_text(std::string& buffer, const Tokenizer& tokenizer, std::vector<std::int32_t>& out,
                std::size_t budget) {
    if (buffer.empty())
        return;
    tokenizer.encode_ordinary(buffer, out, budget);
    buffer.clear();
}

} // namespace

EncodedPrompt encode_images_text_prompt(const internal::ImagesTextToTextRequest& request,
                                        const Tokenizer& tokenizer, const PromptSpecialIds& ids,
                                        const PreprocessConfig& preprocess_cfg,
                                        std::size_t max_prompt_tokens) {
    if (!request.tools.empty())
        throw std::invalid_argument("Llama 4 images_text_to_text does not accept tools");
    if (request.messages.empty())
        throw std::invalid_argument("Llama 4 requires at least one message");

    EncodedPrompt result;
    push_id(result.token_ids, ids.bos, max_prompt_tokens);

    std::size_t start_idx = 0;
    std::size_t total_tile_bytes = 0;
    const std::size_t max_tok_bytes = tokenizer.max_token_bytes();
    const std::size_t overlap = tokenizer.max_added_token_bytes();
    auto append_checked_text = [&](std::string& dst, std::string_view src,
                                   std::size_t remaining_tokens, const char* err_msg) {
        check_text_byte_bound(dst.size(), src.size(), remaining_tokens, max_tok_bytes);
        if (tokenizer.contains_added_token(src))
            throw std::invalid_argument(err_msg);
        const std::size_t prev_len = dst.size();
        dst.append(src);
        if (overlap > 1 && prev_len > 0 && !src.empty()) {
            const std::size_t win_start = prev_len > (overlap - 1) ? prev_len - (overlap - 1) : 0U;
            const std::size_t win_end = std::min(dst.size(), prev_len + overlap - 1);
            if (tokenizer.contains_added_token(
                    std::string_view(dst.data() + win_start, win_end - win_start)))
                throw std::invalid_argument(err_msg);
        }
    };
    if (request.messages[0].role == internal::MessageRole::System) {
        const auto& sys = request.messages[0];
        append_header_open(result.token_ids, tokenizer, ids, "system", max_prompt_tokens);
        const std::size_t remaining = max_prompt_tokens > result.token_ids.size()
                                          ? max_prompt_tokens - result.token_ids.size()
                                          : 0U;
        std::string sys_text;
        for (const auto& part : sys.parts) {
            const auto* text = std::get_if<internal::TextPartView>(&part);
            if (!text)
                throw std::invalid_argument("Llama 4 system message accepts only text parts");
            append_checked_text(sys_text, text->text, remaining,
                                "Llama 4 system message contains a reserved special token");
        }
        const auto trimmed = trim_ascii_whitespace(sys_text);
        std::string sys_body("\n\n");
        sys_body.append(trimmed);
        tokenizer.encode_ordinary(sys_body, result.token_ids, max_prompt_tokens);
        push_id(result.token_ids, ids.eot, max_prompt_tokens);
        start_idx = 1;
    }

    if (start_idx >= request.messages.size())
        throw std::invalid_argument("Llama 4 requires a user message after the system message");
    if (request.messages[request.messages.size() - 1].role != internal::MessageRole::User)
        throw std::invalid_argument("Llama 4 conversation must end with a user message");

    for (std::size_t i = start_idx; i < request.messages.size(); ++i) {
        const auto& msg = request.messages[i];
        std::string_view role_name;
        if (msg.role == internal::MessageRole::User) {
            role_name = "user";
        } else if (msg.role == internal::MessageRole::Assistant) {
            role_name = "assistant";
        } else {
            throw std::invalid_argument("Llama 4 supports only System, User, and Assistant roles");
        }
        if (msg.parts.empty())
            throw std::invalid_argument("Llama 4 message must contain at least one part");

        append_header_open(result.token_ids, tokenizer, ids, role_name, max_prompt_tokens);
        std::string pending_text("\n\n");
        for (const auto& part : msg.parts) {
            if (const auto* text = std::get_if<internal::TextPartView>(&part)) {
                const std::size_t remaining = max_prompt_tokens > result.token_ids.size()
                                                  ? max_prompt_tokens - result.token_ids.size()
                                                  : 0U;
                append_checked_text(pending_text, text->text, remaining,
                                    "Llama 4 text input contains a reserved special token");
                continue;
            }
            if (const auto* image = std::get_if<internal::ImageView>(&part)) {
                if (msg.role != internal::MessageRole::User)
                    throw std::invalid_argument("Llama 4 images are allowed only in user messages");
                flush_text(pending_text, tokenizer, result.token_ids, max_prompt_tokens);
                const std::size_t remaining = max_prompt_tokens > result.token_ids.size()
                                                  ? max_prompt_tokens - result.token_ids.size()
                                                  : 0U;
                auto processed = prepare_image_view(*image, preprocess_cfg, ids.tokens_per_tile,
                                                    remaining, total_tile_bytes);
                append_image_tokens(result.token_ids, ids, processed.ratio_h, processed.ratio_w,
                                    max_prompt_tokens);
                result.total_tiles += static_cast<std::size_t>(processed.num_tiles);
                result.images.push_back(std::move(processed));
                continue;
            }
            throw std::invalid_argument("Llama 4 supports only text and image message parts");
        }
        flush_text(pending_text, tokenizer, result.token_ids, max_prompt_tokens);
        push_id(result.token_ids, ids.eot, max_prompt_tokens);
    }

    append_header(result.token_ids, tokenizer, ids, "assistant", max_prompt_tokens);
    return result;
}

} // namespace trtmc::llama4
