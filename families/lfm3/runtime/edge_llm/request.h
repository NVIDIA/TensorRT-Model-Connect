/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/lfm3/runtime/edge_llm/contract.h"
#include "families/lfm3/runtime/task_config.h"
#include "trtmc/internal/text.h"

#include <tensorrt_edgellm/runtime/llmRuntimeUtils.h>

namespace trtmc::lfm3::edge_llm {

/// Map Model Connect text arguments to the pinned Edge API; rejects unmapped controls.
inline trt_edgellm::rt::LLMGenerationRequest make_request(const internal::TextSource& prefix,
                                                          const TextGenerationConfig& config,
                                                          int input_limit) {
    validate_generation(config);
    trt_edgellm::rt::LLMGenerationRequest request{};
    request.requests.resize(1);
    if (const auto* text = std::get_if<std::string_view>(&prefix)) {
        auto& message = request.requests.front().messages.emplace_back();
        message.role = "user";
        message.contents.push_back({"text", checked_text(*text)});
    } else {
        // The complete-network offload is qualified only for LFM3-1.7B's
        // 128000-token vocabulary. Empty messages select Edge's direct-ID path.
        request.preTokenizedInputIds.push_back(
            raw_prefix(std::get<Span<const std::int32_t>>(prefix), input_limit, 128000,
                       config.use_chat_template));
    }
    request.applyChatTemplate = config.use_chat_template;
    request.enableThinking = config.enable_thinking;
    request.temperature = config.temperature;
    request.topK = config.top_k;
    request.topP = config.top_p;
    request.requests.front().repetitionPenalty = config.repetition_penalty;
    if (config.seed >= 0)
        request.samplingSeed = static_cast<uint64_t>(config.seed);
    request.maxGenerateLength = config.max_new_tokens > 0 ? config.max_new_tokens : 128;
    return request;
}

} // namespace trtmc::lfm3::edge_llm
