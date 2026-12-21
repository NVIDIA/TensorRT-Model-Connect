/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/aria/runtime/prompt.h"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

namespace trtmc::aria {
namespace {

constexpr std::string_view kImageToken = "<|img|>";
constexpr std::string_view kFimPrefix = "<fim_prefix>";
constexpr std::string_view kFimSuffix = "<fim_suffix>";

std::string_view role_name(internal::MessageRole role) {
    switch (role) {
    case internal::MessageRole::System:
        return "system";
    case internal::MessageRole::User:
        return "user";
    case internal::MessageRole::Assistant:
        return "assistant";
    default:
        throw std::invalid_argument("Aria supports only system, user, and assistant roles");
    }
}

} // namespace

Span<const internal::ConfigField> request_config_fields() {
    static const std::vector<internal::ConfigField> fields{
        {"max_new_tokens", internal::ConfigKind::I64, std::nullopt,
         "Generated token budget; defaults to up to 128 within decoder capacity"},
        {"temperature", internal::ConfigKind::F64, 1.0, "Sampling temperature"},
        {"top_k", internal::ConfigKind::I64, int64_t{1},
         "Top-k sampling; 1 selects greedy unless top_p < 1.0"},
        {"top_p", internal::ConfigKind::F64, 1.0, "Nucleus sampling"},
        {"seed", internal::ConfigKind::I64, int64_t{-1}, "Sampling seed; -1 leaves unspecified"},
    };
    return {fields.data(), fields.size()};
}

std::vector<uint8_t> image_to_rgb8(const internal::ImageView& image) {
    if (image.data == nullptr || image.height == 0 || image.width == 0 || image.channels != 3)
        throw std::invalid_argument("Aria requires non-empty 3-channel RGB images");
    constexpr auto kMaxSide = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
    if (image.height > kMaxSide || image.width > kMaxSide)
        throw std::invalid_argument("Aria image dimensions exceed INT32_MAX");
    const uint64_t count = static_cast<uint64_t>(image.height) * image.width * 3U;
    const bool is_u8 = image.format == internal::ImageFormat::UInt8;
    const bool is_f32 = image.format == internal::ImageFormat::Float32;
    if (!is_u8 && !is_f32)
        throw std::invalid_argument("Aria accepts UInt8 or Float32 RGB images");
    const uint64_t elem_size = is_u8 ? 1U : sizeof(float);
    if (count > std::numeric_limits<std::size_t>::max() / elem_size ||
        image.byte_size != count * elem_size)
        throw std::invalid_argument("Aria image byte_size disagrees with image shape");

    std::vector<uint8_t> out(static_cast<std::size_t>(count));
    if (is_u8) {
        std::memcpy(out.data(), image.data, out.size());
        return out;
    }
    const auto* src = static_cast<const float*>(image.data);
    for (std::size_t i = 0; i < out.size(); ++i) {
        if (!std::isfinite(src[i]) || src[i] < 0.0F || src[i] > 1.0F)
            throw std::invalid_argument("Aria Float32 image pixels must be finite and in [0, 1]");
        out[i] = static_cast<uint8_t>(std::lround(src[i] * 255.0F));
    }
    return out;
}

PreparedRequest prepare_request(const internal::ImagesTextToTextRequest& request,
                                internal::ConfigView supplied, const RequestContext& context) {
    if (!request.tools.empty())
        throw std::invalid_argument("Aria does not support tool definitions");
    const auto schema = request_config_fields();
    internal::validate_config(schema, supplied);
    const auto requested = internal::config_get<int64_t>(supplied, schema, "max_new_tokens");
    if (requested && (*requested <= 0 || *requested > context.capacity))
        throw std::invalid_argument("Aria max_new_tokens must be in [1, capacity]");

    // Validate sampling options before decoding or preprocessing any images.
    Sampler sampler(SamplingConfig{
        *internal::config_get<double>(supplied, schema, "temperature"),
        *internal::config_get<int64_t>(supplied, schema, "top_k"),
        *internal::config_get<double>(supplied, schema, "top_p"),
        *internal::config_get<int64_t>(supplied, schema, "seed"),
    });

    if (request.messages.empty())
        throw std::invalid_argument("Aria requires at least one message");

    std::string expanded_image;
    expanded_image.reserve(kFimPrefix.size() +
                           static_cast<std::size_t>(context.processor.tokens_per_image) *
                               kImageToken.size() +
                           kFimSuffix.size());
    expanded_image.append(kFimPrefix);
    for (int32_t i = 0; i < context.processor.tokens_per_image; ++i)
        expanded_image.append(kImageToken);
    expanded_image.append(kFimSuffix);

    std::string formatted;
    std::vector<const internal::ImageView*> pending_images;
    const auto tokens_per_image = static_cast<std::size_t>(context.processor.tokens_per_image);
    const auto max_prompt_tokens = static_cast<std::size_t>(std::max(0, context.capacity));
    const std::size_t max_piece = std::max<std::size_t>(1U, context.tokenizer.max_token_bytes());
    const std::size_t max_formatted_bytes =
        max_prompt_tokens <= std::numeric_limits<std::size_t>::max() / max_piece
            ? max_prompt_tokens * max_piece
            : std::numeric_limits<std::size_t>::max();
    auto append_bounded = [&](std::string_view chunk) {
        if (chunk.size() > max_formatted_bytes ||
            formatted.size() > max_formatted_bytes - chunk.size())
            throw std::invalid_argument("Aria prompt text exceeds decoder capacity");
        formatted.append(chunk);
    };

    for (const auto& message : request.messages) {
        const std::string_view role = role_name(message.role);
        append_bounded("<|im_start|>");
        append_bounded(role);
        append_bounded("\n");
        for (const auto& part : message.parts) {
            std::visit(
                [&](const auto& value) {
                    using T = std::decay_t<decltype(value)>;
                    if constexpr (std::is_same_v<T, internal::TextPartView>) {
                        if (value.text.find(kImageToken) != std::string_view::npos)
                            throw std::invalid_argument(
                                "Aria text parts must not contain reserved <|img|> placeholder");
                        append_bounded(value.text);
                    } else if constexpr (std::is_same_v<T, internal::ImageView>) {
                        if (message.role != internal::MessageRole::User)
                            throw std::invalid_argument(
                                "Aria accepts image parts in user messages only");
                        if (tokens_per_image == 0 ||
                            pending_images.size() >= max_prompt_tokens / tokens_per_image)
                            throw std::invalid_argument(
                                "Aria image tokens exceed the decoder capacity");
                        pending_images.push_back(&value);
                        append_bounded(expanded_image);
                    } else {
                        throw std::invalid_argument(
                            "Aria does not support reasoning or tool message parts");
                    }
                },
                part);
        }
        append_bounded("<|im_end|>\n");
    }
    append_bounded("<|im_start|>assistant\n");

    // Tokenize and verify prompt + generation budget before copying or resizing any images.
    auto input_ids =
        context.tokenizer.encode(formatted, static_cast<std::size_t>(context.capacity));
    std::size_t img_token_count = 0;
    for (const int32_t id : input_ids) {
        if (id < 0 || id >= context.vocab_size)
            throw std::invalid_argument(
                "Aria prompt encoded a token ID outside the decoder embedding table");
        if (id == context.image_token_id)
            ++img_token_count;
    }
    const std::size_t expected_img_tokens = pending_images.size() * tokens_per_image;
    if (img_token_count != expected_img_tokens)
        throw std::logic_error("Aria image token count disagrees with preprocessed image count");

    const int64_t max_new =
        generation_budget(requested, context.capacity, static_cast<int64_t>(input_ids.size()));

    std::vector<PreprocessedImage> images;
    images.reserve(pending_images.size());
    for (const auto* image_ptr : pending_images) {
        const auto rgb = image_to_rgb8(*image_ptr);
        images.push_back(preprocess_image(rgb.data(), static_cast<int32_t>(image_ptr->height),
                                          static_cast<int32_t>(image_ptr->width),
                                          context.processor));
    }
    return {std::move(sampler), std::move(images), std::move(input_ids), max_new};
}

} // namespace trtmc::aria
