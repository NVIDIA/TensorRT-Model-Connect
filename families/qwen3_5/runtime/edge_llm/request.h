/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/qwen3_5/runtime/edge_llm/contract.h"

#ifdef TRTMC_QWEN35_EDGE_012
#include <tensorrt_edgellm/runtime/llmRuntimeUtils.h>
#else
#include <edgellm/cpp/runtime/llmRuntimeUtils.h>
#endif

namespace trtmc::qwen3_5::edge_llm {

/// Map Model Connect text arguments to the pinned Edge API; rejects unmapped controls.
inline trt_edgellm::rt::LLMGenerationRequest make_request(const std::string& prompt,
                                                          const TextGenerationConfig& config,
                                                          int default_length,
                                                          bool has_image = false) {
    validate_generation(config);
    trt_edgellm::rt::LLMGenerationRequest request{};
    request.requests.resize(1);
#ifdef TRTMC_QWEN35_EDGE_0121
    request.requests.front().repetitionPenalty = config.repetition_penalty;
#endif
    auto& message = request.requests.front().messages.emplace_back();
    message.role = "user";
    if (has_image)
        message.contents = {{"image", ""}, {"text", prompt}};
    else
        message.contents = {{"text", prompt}};
    request.applyChatTemplate = has_image || config.use_chat_template;
    request.enableThinking = config.enable_thinking;
    request.temperature = config.temperature;
    request.topK = config.top_k;
    request.topP = config.top_p;
    request.maxGenerateLength = config.max_new_tokens > 0 ? config.max_new_tokens : default_length;
    return request;
}

} // namespace trtmc::qwen3_5::edge_llm
