/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/qwen4_moe/runtime/edge_llm/contract.h"
#include "families/qwen4_moe/runtime/generation_options.h"

#include <tensorrt_edgellm/runtime/decoding/dflashDecodeUtils.h>
#include <tensorrt_edgellm/runtime/llmRuntimeUtils.h>
#include <tensorrt_edgellm/runtime/streaming.h>

namespace trtmc::qwen4_moe::edge_llm {
// Choose the Edge decoder and its KV budget together, before submitting any
// text, token-ID, or media request. Never turn a sampled request into greedy MTP.
class RequestBudget {
  public:
    explicit RequestBudget(const nlohmann::json& marker)
        : capacity_(marker.at("max_sequence_length").get<int>()), reserve_(decode_reserve(marker)),
          input_(usable_prompt_limit(marker)),
          greedy_only_(
              marker.at("execution_variant") == "mtp" ||
              (marker.at("execution_variant") == "dflash" && marker.value("draft_top_k", 1) > 1)) {}

    int select(trt_edgellm::rt::LLMGenerationRequest& request) const {
        const bool sampled = trt_edgellm::shouldUseNonGreedySampling(request.temperature,
                                                                     request.topK, request.topP);
        // A DFlash2 chain supports dense top-p and bounded sparse verification;
        // its released registry falls back to the vanilla target for larger top-k.
        if (sampled && reserve_ > 1 &&
            (greedy_only_ ||
             request.topK > trt_edgellm::rt::dflash_utils::kDFlash2MaxSamplingSupport))
            request.disableSpecDecode = true;
        return capacity_ - (request.disableSpecDecode ? 1 : reserve_);
    }

    int for_prompt(int prompt, int generation_capacity, const generation::RunOptions& opts) const {
        if (prompt < 1 || prompt > input_ || prompt >= generation_capacity)
            throw std::invalid_argument("Qwen4 prompt exceeds Edge generation capacity");
        const int remaining = generation_capacity - prompt;
        const int budget = opts.max_new_tokens.value_or(std::min(128, remaining));
        if (budget > remaining)
            throw std::invalid_argument(
                "Qwen4 prompt and requested generation exceed Edge capacity");
        return budget;
    }

    int input_limit() const { return input_; }

  private:
    int capacity_, reserve_, input_;
    bool greedy_only_;
};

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
