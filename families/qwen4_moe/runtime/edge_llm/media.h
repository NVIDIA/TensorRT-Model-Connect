/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/qwen4_moe/runtime/edge_llm/request.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"

#include <cstring>
#include <limits>
#include <type_traits>

namespace trtmc::qwen4_moe::edge_llm {
namespace api = trtmc::internal;
namespace edge = trt_edgellm::rt;
using EdgeDataType = decltype(edge::Tensor{}.getDataType());

inline edge::imageUtils::ImageData image_buffer(const api::ImageView& image) {
    if (!image.data || image.height == 0 || image.width == 0 || image.channels != 3 ||
        image.height > INT32_MAX || image.width > INT32_MAX ||
        (image.format != api::ImageFormat::UInt8 && image.format != api::ImageFormat::Float32))
        throw std::invalid_argument("Qwen4-MoE requires a nonempty host RGB8 or RGB float image");
    const auto pixels = static_cast<std::uint64_t>(image.height) * image.width;
    const std::size_t item_size = image.format == api::ImageFormat::UInt8 ? 1 : sizeof(float);
    if (pixels > std::numeric_limits<std::size_t>::max() / 3 / item_size ||
        image.byte_size != pixels * 3 * item_size)
        throw std::invalid_argument("Qwen4-MoE RGB storage does not match its dimensions");
    const auto count = static_cast<std::size_t>(pixels * 3);
    edge::Tensor tensor({1, image.height, image.width, 3}, edge::DeviceType::kCPU,
                        EdgeDataType::kUINT8);
    auto* out = tensor.dataPointer<std::uint8_t>();
    if (image.format == api::ImageFormat::UInt8) {
        std::memcpy(out, image.data, count);
    } else {
        const auto* bytes = static_cast<const unsigned char*>(image.data);
        for (std::size_t i = 0; i < count; ++i) {
            float value;
            std::memcpy(&value, bytes + i * sizeof(float), sizeof(float));
            if (!std::isfinite(value) || value < 0 || value > 1)
                throw std::invalid_argument("Qwen4-MoE RGB float pixels must be finite in [0,1]");
            out[i] = static_cast<std::uint8_t>(std::lround(value * 255));
        }
    }
    return edge::imageUtils::ImageData(std::move(tensor));
}

/// Pack ordered RGB frames without substituting independent images for a video.
inline edge::imageUtils::ImageData video_buffer(const api::VideoView& video) {
    const auto count = video.frames.size();
    if (count == 0 || count > INT32_MAX ||
        (!video.timestamps_seconds.empty() && video.timestamps_seconds.size() != count))
        throw std::invalid_argument("Qwen4-MoE video needs frames and matching timestamps");
    for (std::size_t i = 0; i < video.timestamps_seconds.size(); ++i)
        if (!std::isfinite(video.timestamps_seconds[i]) ||
            (i && video.timestamps_seconds[i] < video.timestamps_seconds[i - 1]))
            throw std::invalid_argument("Qwen4-MoE video timestamps must be finite and ordered");
    auto first = image_buffer(video.frames[0]);
    const auto stride = static_cast<std::size_t>(first.height) * first.width * 3;
    if (count > static_cast<std::size_t>(INT64_MAX) / stride)
        throw std::invalid_argument("Qwen4-MoE video dimensions overflow");
    edge::Tensor tensor({static_cast<int64_t>(count), first.height, first.width, 3},
                        edge::DeviceType::kCPU, EdgeDataType::kUINT8);
    auto* output = tensor.dataPointer<std::uint8_t>();
    std::memcpy(output, first.data(), stride);
    for (std::size_t i = 1; i < count; ++i) {
        if (video.frames[i].height != video.frames[0].height ||
            video.frames[i].width != video.frames[0].width)
            throw std::invalid_argument("Qwen4-MoE video frames must have matching dimensions");
        auto frame = image_buffer(video.frames[i]);
        std::memcpy(output + i * stride, frame.data(), stride);
    }
    edge::imageUtils::ImageData result(std::move(tensor));
    result.isVideo = true;
    // Unspecified timing follows the official frame-list default of one FPS.
    result.fps = 1.0;
    result.timestamps.assign(video.timestamps_seconds.begin(), video.timestamps_seconds.end());
    return result;
}

/// Preserve image, video and text order in the checkpoint provider messages.
template <class Request>
inline edge::LLMGenerationRequest media_request(const Request& input,
                                                const generation::RunOptions& opts) {
    if (!input.tools.empty() || input.messages.empty())
        throw std::invalid_argument("Qwen4-MoE needs messages and does not support tools");
    auto request = make_request(opts);
    auto& item = request.requests.front();
    for (const auto& source : input.messages) {
        edge::Message message;
        switch (source.role) {
        case api::MessageRole::Developer:
        case api::MessageRole::System:
            message.role = "system";
            break;
        case api::MessageRole::User:
            message.role = "user";
            break;
        case api::MessageRole::Assistant:
            message.role = "assistant";
            break;
        default:
            throw std::invalid_argument("Qwen4-MoE media accepts system, user and assistant roles");
        }
        message.contentIsArray = true;
        if (source.parts.empty())
            throw std::invalid_argument("Qwen4-MoE media message content cannot be empty");
        for (const auto& part : source.parts) {
            std::visit(
                [&](const auto& value) {
                    using T = std::decay_t<decltype(value)>;
                    if constexpr (std::is_same_v<T, api::TextPartView>) {
                        message.contents.push_back({"text", std::string(value.text)});
                    } else if constexpr (std::is_same_v<T, api::ReasoningPartView>) {
                        if (source.role != api::MessageRole::Assistant)
                            throw std::invalid_argument(
                                "Reasoning content requires an assistant message");
                        message.hasReasoningContent = true;
                        message.reasoningContent.append(value.text);
                    } else if constexpr (std::is_same_v<T, api::ImageView>) {
                        item.imageBuffers.push_back(image_buffer(value));
                        message.contents.push_back({"image", "<image>"});
                    } else if constexpr (std::is_same_v<T, api::VideoView>) {
                        item.imageBuffers.push_back(video_buffer(value));
                        message.contents.push_back(
                            {"video", "video[" + std::to_string(value.frames.size()) + " frames]"});
                    } else {
                        throw std::invalid_argument(
                            "Qwen4-MoE media does not map tool or reasoning parts");
                    }
                },
                part);
        }
        item.messages.push_back(std::move(message));
    }
    return request;
}
} // namespace trtmc::qwen4_moe::edge_llm
