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

bool is_unicode_whitespace(char32_t cp) {
    if (cp <= 0x20U)
        return cp == 0x09U || cp == 0x0AU || cp == 0x0BU || cp == 0x0CU || cp == 0x0DU ||
               cp == 0x1CU || cp == 0x1DU || cp == 0x1EU || cp == 0x1FU || cp == 0x20U;
    return cp == 0x0085U || cp == 0x00A0U || cp == 0x1680U || (cp >= 0x2000U && cp <= 0x200AU) ||
           cp == 0x2028U || cp == 0x2029U || cp == 0x202FU || cp == 0x205FU || cp == 0x3000U;
}

bool decode_utf8_at(std::string_view sv, std::size_t pos, char32_t& cp, std::size_t& len) {
    const unsigned char b0 = static_cast<unsigned char>(sv[pos]);
    if (b0 < 0x80U) {
        cp = b0;
        len = 1;
        return true;
    }
    if ((b0 & 0xE0U) == 0xC0U && pos + 2 <= sv.size()) {
        const unsigned char b1 = static_cast<unsigned char>(sv[pos + 1]);
        if ((b1 & 0xC0U) != 0x80U)
            return false;
        cp = (static_cast<char32_t>(b0 & 0x1FU) << 6) | static_cast<char32_t>(b1 & 0x3FU);
        len = 2;
        return cp >= 0x80U;
    }
    if ((b0 & 0xF0U) == 0xE0U && pos + 3 <= sv.size()) {
        const unsigned char b1 = static_cast<unsigned char>(sv[pos + 1]);
        const unsigned char b2 = static_cast<unsigned char>(sv[pos + 2]);
        if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U)
            return false;
        cp = (static_cast<char32_t>(b0 & 0x0FU) << 12) | (static_cast<char32_t>(b1 & 0x3FU) << 6) |
             static_cast<char32_t>(b2 & 0x3FU);
        len = 3;
        return cp >= 0x800U && (cp < 0xD800U || cp > 0xDFFFU);
    }
    if ((b0 & 0xF8U) == 0xF0U && pos + 4 <= sv.size()) {
        const unsigned char b1 = static_cast<unsigned char>(sv[pos + 1]);
        const unsigned char b2 = static_cast<unsigned char>(sv[pos + 2]);
        const unsigned char b3 = static_cast<unsigned char>(sv[pos + 3]);
        if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U || (b3 & 0xC0U) != 0x80U)
            return false;
        cp = (static_cast<char32_t>(b0 & 0x07U) << 18) | (static_cast<char32_t>(b1 & 0x3FU) << 12) |
             (static_cast<char32_t>(b2 & 0x3FU) << 6) | static_cast<char32_t>(b3 & 0x3FU);
        len = 4;
        return cp >= 0x10000U && cp <= 0x10FFFFU;
    }
    return false;
}

std::string_view trim_unicode_whitespace(std::string_view sv) {
    while (!sv.empty()) {
        char32_t cp = 0;
        std::size_t len = 0;
        if (!decode_utf8_at(sv, 0, cp, len) || !is_unicode_whitespace(cp))
            break;
        sv.remove_prefix(len);
    }
    while (!sv.empty()) {
        std::size_t start = sv.size() - 1;
        while (start > 0 && (static_cast<unsigned char>(sv[start]) & 0xC0U) == 0x80U)
            --start;
        char32_t cp = 0;
        std::size_t len = 0;
        if (!decode_utf8_at(sv, start, cp, len) || start + len != sv.size() ||
            !is_unicode_whitespace(cp))
            break;
        sv.remove_suffix(len);
    }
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
        if (sys.parts.size() != 1)
            throw std::invalid_argument(
                "Llama 4 system message must contain exactly one text part");
        const auto* text = std::get_if<internal::TextPartView>(&sys.parts[0]);
        if (!text)
            throw std::invalid_argument("Llama 4 system message accepts only a text part");
        constexpr std::size_t kMaxRawSystemBytes = 16ULL << 20;
        if (text->text.size() > kMaxRawSystemBytes)
            throw std::invalid_argument("Llama 4 system message exceeds raw input limit");
        append_header_open(result.token_ids, tokenizer, ids, "system", max_prompt_tokens);
        const std::size_t remaining = max_prompt_tokens > result.token_ids.size()
                                          ? max_prompt_tokens - result.token_ids.size()
                                          : 0U;
        const auto trimmed = trim_unicode_whitespace(text->text);
        check_text_byte_bound(2U, trimmed.size(), remaining, max_tok_bytes);
        std::string sys_body("\n\n");
        sys_body.append(trimmed);
        if (tokenizer.contains_added_token(sys_body))
            throw std::invalid_argument("Llama 4 system message contains a reserved special token");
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
