/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/qwen3_8_flash_next/runtime/edge_llm/contract.h"

#include <nlohmann/json.hpp>
#ifdef TRTMC_FLASH_NEXT_EDGE_0121
#include <tensorrt_edgellm/runtime/decoding/dflashDecodeUtils.h>
#endif
#include <tensorrt_edgellm/runtime/llmRuntimeUtils.h>
#include <tensorrt_edgellm/runtime/streaming.h>

namespace trtmc::qwen3_8_flash_next::edge_llm {

/// Keep the response budget tied to the Edge decoder selected for this request.
class DecoderBudget {
  public:
    explicit DecoderBudget(const nlohmann::json& marker)
        : speculative_(generation_capacity(marker)) {
#ifdef TRTMC_FLASH_NEXT_EDGE_0121
        target_ = marker.at("max_sequence_length").get<int>() - 1;
        mtp_ = marker.at("execution_variant") == "mtp";
#endif
    }

    int select(trt_edgellm::rt::LLMGenerationRequest& request) const {
#ifdef TRTMC_FLASH_NEXT_EDGE_0121
        // Chain MTP verifies greedily. DFlash2 chain supports dense top-p and
        // bounded top-k sampling. Use the target decoder outside that support.
        if (target_ != speculative_ &&
            trt_edgellm::shouldUseNonGreedySampling(request.temperature, request.topK,
                                                    request.topP) &&
            (mtp_ || request.topK > trt_edgellm::rt::dflash_utils::kDFlash2MaxSamplingSupport)) {
            request.disableSpecDecode = true;
            return target_;
        }
#else
        (void)request;
#endif
        return speculative_;
    }

  private:
    int speculative_;
#ifdef TRTMC_FLASH_NEXT_EDGE_0121
    int target_;
    bool mtp_;
#endif
};

/// Validate complete responses before exposing any partial output, even early EOS.
inline void validate_response(const trt_edgellm::rt::LLMGenerationResponse& response,
                              int input_limit, int capacity, std::int64_t requested_budget) {
    if (response.outputIds.size() != 1 || response.outputTexts.size() != 1 ||
        response.inputTokenCounts.size() != 1 || response.finishReasons.size() != 1 ||
        response.outputIds.front().empty() || requested_budget <= 0 ||
        response.outputIds.front().size() > static_cast<std::uint64_t>(requested_budget))
        throw std::runtime_error("Flash-Next Edge returned an invalid generation response");
    validate_capacity(response.inputTokenCounts.front(), input_limit, capacity, requested_budget);
    const auto reason = response.finishReasons.front();
    if (reason != trt_edgellm::rt::FinishReason::kEndId &&
        reason != trt_edgellm::rt::FinishReason::kLength)
        throw std::runtime_error("Flash-Next Edge generation did not complete successfully");
    if (reason == trt_edgellm::rt::FinishReason::kLength &&
        response.outputIds.front().size() != static_cast<std::uint64_t>(requested_budget))
        throw std::runtime_error("Flash-Next Edge clipped the original generation budget");
}

/// Map public raw/chat/thinking controls without imposing family-specific hidden defaults.
inline trt_edgellm::rt::LLMGenerationRequest
make_request(const std::string& prompt, const TextGenerationConfig& config, bool has_image) {
    validate_generation(config);
    trt_edgellm::rt::LLMGenerationRequest request{};
    request.requests.resize(1);
#ifdef TRTMC_FLASH_NEXT_EDGE_0121
    request.requests.front().repetitionPenalty = config.repetition_penalty;
#endif
    auto& messages = request.requests.front().messages;
    if (has_image && !config.use_chat_template)
        throw std::invalid_argument("Flash-Next image input requires its provider chat template");
    if (has_image) {
        messages.push_back({"user", {{"image", "<image>"}, {"text", prompt}}});
    } else {
        messages.push_back({"user", {{"text", prompt}}});
    }
    if (!config.system_prompt.empty()) {
        if (!config.use_chat_template)
            throw std::invalid_argument(
                "Flash-Next system prompts need the provider chat template");
        messages.insert(messages.begin(), {"system", {{"text", config.system_prompt}}});
    }
    if (config.seed >= 0)
        request.samplingSeed = static_cast<std::uint64_t>(config.seed);
    request.applyChatTemplate = config.use_chat_template;
    request.enableThinking = config.enable_thinking;
    const bool nucleus = config.top_p < 1.0F - 1e-6F;
    const bool greedy = config.temperature < 1e-6F || (config.top_k == 1 && !nucleus);
    request.temperature = greedy ? 0.0F : config.temperature;
    request.topK = greedy ? 1 : (config.top_k == 1 && nucleus ? 0 : config.top_k);
    request.topP = greedy ? 1.0F : config.top_p;
    if (!greedy &&
        !trt_edgellm::shouldUseNonGreedySampling(request.temperature, request.topK, request.topP))
        throw std::invalid_argument("Flash-Next Edge cannot preserve this sampling distribution: "
                                    "the SDK would decode greedily");
    // Match the public generation default for legacy callers.
    request.maxGenerateLength = config.max_new_tokens > 0 ? config.max_new_tokens : 128;
    return request;
}

} // namespace trtmc::qwen3_8_flash_next::edge_llm
