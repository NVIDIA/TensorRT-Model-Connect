/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "prompt.h"

#include <cmath>
#include <stdexcept>
#include <string_view>

namespace trtmc::qianfan_ocr {
namespace {

constexpr std::string_view kImageToken = "<IMG_CONTEXT>";
constexpr std::string_view kDefaultSystem =
    "<|im_start|>system\n你是Qianfan-VL，由百度智能云研发的多模态大语言模型。<|im_end|>\n";

} // namespace

RenderedPrompt render_prompt(const internal::ImagesTextToTextRequest& request,
                             const ImageConfig& config, std::size_t context) {
    using internal::MessageRole;
    if (!request.tools.empty() || request.messages.empty() ||
        request.messages[request.messages.size() - 1].role != MessageRole::User)
        throw std::invalid_argument("qianfan_ocr requires a final user message and no tools");
    if (request.messages.size() > context)
        throw std::invalid_argument("qianfan_ocr message framing exceeds the context budget");
    const auto byte_budget = 1024 * context;
    const auto append = [byte_budget](std::string& target, std::string_view value,
                                      std::size_t reserved = 0) {
        if (reserved > byte_budget || target.size() > byte_budget - reserved ||
            value.size() > byte_budget - reserved - target.size())
            throw std::invalid_argument("qianfan_ocr prompt exceeds the context budget");
        target += value;
    };
    RenderedPrompt prompt;
    if (request.messages[0].role != MessageRole::System)
        append(prompt.text, kDefaultSystem);
    std::size_t image_tokens = 0;
    for (const auto& message : request.messages) {
        switch (message.role) {
        case MessageRole::System:
            append(prompt.text, "<|im_start|>system\n");
            break;
        case MessageRole::User:
            append(prompt.text, "<|im_start|>user\n");
            break;
        case MessageRole::Assistant:
            append(prompt.text, "<|im_start|>assistant\n");
            break;
        default:
            throw std::invalid_argument("qianfan_ocr accepts system, user and assistant roles");
        }
        std::string content;
        for (const auto& part : message.parts) {
            if (const auto* text = std::get_if<internal::TextPartView>(&part)) {
                if (text->text.find(kImageToken) != std::string_view::npos ||
                    text->text.find("<image>") != std::string_view::npos)
                    throw std::invalid_argument(
                        "qianfan_ocr image markup must come from image parts");
                append(content, text->text, prompt.text.size());
                continue;
            }
            const auto* image = std::get_if<internal::ImageView>(&part);
            if (image == nullptr || message.role != MessageRole::User)
                throw std::invalid_argument("qianfan_ocr accepts text and user image parts");
            if (image->height > 32768 || image->width > 32768)
                throw std::invalid_argument("qianfan_ocr image dimensions are too large");
            const auto grid =
                tile_grid(static_cast<int>(image->height), static_cast<int>(image->width), config);
            const auto count = static_cast<std::size_t>(grid.tiles()) * config.tokens_per_tile;
            image_tokens += count;
            if (image_tokens > context)
                throw std::invalid_argument("qianfan_ocr image tiles exceed the context budget");
            append(content, "<img>", prompt.text.size());
            for (std::size_t i = 0; i < count; ++i)
                append(content, kImageToken, prompt.text.size());
            append(content, "</img>\n", prompt.text.size());
            prompt.images.push_back({*image, grid});
        }
        if (message.role == MessageRole::Assistant) {
            const auto end = content.rfind("</think>");
            if (end != std::string::npos)
                content.erase(0, end + std::string_view("</think>").size());
            const auto first = content.find_first_not_of('\n');
            if (end != std::string::npos)
                content.erase(0, first);
        }
        append(prompt.text, content);
        append(prompt.text, "<|im_end|>\n");
    }
    if (prompt.images.empty())
        throw std::invalid_argument("qianfan_ocr requires at least one image");
    append(prompt.text, "<|im_start|>assistant\n");
    return prompt;
}

void text_rotary(std::size_t start, std::size_t rows, int head_dim, float theta,
                 std::vector<float>& cos, std::vector<float>& sin) {
    const auto half = static_cast<std::size_t>(head_dim / 2);
    cos.resize(rows * half);
    sin.resize(rows * half);
    for (std::size_t j = 0; j < half; ++j) {
        const float inv = 1.0F / std::pow(theta, static_cast<float>(j) / static_cast<float>(half));
        for (std::size_t row = 0; row < rows; ++row) {
            const float angle = static_cast<float>(start + row) * inv;
            cos[row * half + j] = std::cos(angle);
            sin[row * half + j] = std::sin(angle);
        }
    }
}

std::int32_t greedy_token(const std::vector<float>& logits, std::size_t tokenizer_size) {
    if (tokenizer_size == 0 || tokenizer_size > logits.size())
        throw std::runtime_error("qianfan_ocr logits do not cover the tokenizer vocabulary");
    std::size_t best = 0;
    for (std::size_t i = 0; i < tokenizer_size; ++i) {
        if (!std::isfinite(logits[i]))
            throw std::runtime_error("qianfan_ocr decoder produced a non-finite logit");
        if (logits[i] > logits[best])
            best = i;
    }
    return static_cast<std::int32_t>(best);
}

} // namespace trtmc::qianfan_ocr
