/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/qwen4_moe/runtime/edge_llm/contract.h"
#include "families/qwen4_moe/runtime/generation_options.h"

#include <tensorrt_edgellm/runtime/llmRuntimeUtils.h>
#include <tensorrt_edgellm/runtime/streaming.h>

namespace trtmc::qwen4_moe::edge_llm {
inline trt_edgellm::rt::LLMGenerationRequest make_request(const generation::RunOptions& opts) {
    trt_edgellm::rt::LLMGenerationRequest r{};
    r.requests.resize(1);
    r.applyChatTemplate = opts.use_chat_template;
    r.reasoningEffort = opts.reasoning_effort;
    r.enableThinking = opts.reasoning_effort != "off";
    r.maxGenerateLength = opts.max_new_tokens.value_or(128);
    const bool greedy = Sampler(opts.sampling).greedy();
    r.temperature = greedy ? 0.0F : static_cast<float>(opts.sampling.temperature);
    r.topK = greedy ? 1 : opts.sampling.top_k;
    r.topP = greedy ? 1.0F : static_cast<float>(opts.sampling.top_p);
    if (!greedy && (r.topK > trt_edgellm::kMaxSamplingTopK ||
                    !trt_edgellm::shouldUseNonGreedySampling(r.temperature, r.topK, r.topP)))
        throw std::invalid_argument(
            "Edge cannot preserve the requested Qwen4 sampling distribution");
    r.samplingSeed = opts.sampling.seed < 0 ? 42ULL : static_cast<uint64_t>(opts.sampling.seed);
    return r;
}
} // namespace trtmc::qwen4_moe::edge_llm
