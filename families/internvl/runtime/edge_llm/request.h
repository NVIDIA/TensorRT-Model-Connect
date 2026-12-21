/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/internvl/runtime/edge_llm/contract.h"
#include "families/internvl/runtime/task_inputs.h"

#ifdef TRTMC_INTERNVL_EDGE_012
#include <tensorrt_edgellm/common/inputLimits.h>
#include <tensorrt_edgellm/runtime/llmRuntimeUtils.h>
#include <tensorrt_edgellm/runtime/streaming.h>
#else
#include <edgellm/cpp/common/inputLimits.h>
#include <edgellm/cpp/runtime/llmRuntimeUtils.h>
#include <edgellm/cpp/runtime/streaming.h>
#endif
#include <nlohmann/json.hpp>

namespace trtmc::internvl::edge_llm {

// Raw text is passed directly to the released tokenizer. A templated request
// instead carries the question as one message content item.
inline void validate_borrowed_text(std::string_view value, bool image) {
    const auto limit = image ? trt_edgellm::limits::security::kMaxMessageContentSizeBytes
                             : trt_edgellm::limits::tokenizer::kMaxInputTextSizeBytes;
    if (value.size() > limit)
        throw internal::ConfigError("InternVL Edge text exceeds the SDK input size");
    if (!value.empty() && !value.data())
        throw std::invalid_argument("InternVL Edge text has no storage");
}
// Edge replaces one image placeholder with the visual rows and two delimiter tokens.
inline bool image_profile_fits(int formatted, int visual, int input_limit, int capacity) {
    const auto minimum = int64_t{formatted} + visual + 1;
    return formatted > 0 && visual > 0 && minimum <= input_limit &&
           minimum + kDecodeHeadroom < capacity;
}

inline bool input_too_long(std::string_view message) {
    return message.find("EDGELLM_INPUT_TOO_LONG:") == 0;
}

/// ByteLevel postprocessing only changes offsets; reject unqualified token-ID framing.
inline void validate_raw_tokenizer(const nlohmann::json& tokenizer,
                                   const nlohmann::json& config = nlohmann::json::object()) {
    if (config.value("add_bos_token", false) || config.value("add_eos_token", false))
        throw std::invalid_argument("Unsupported InternVL Edge raw BOS/EOS tokenizer flags");
    if (!tokenizer.contains("post_processor") || !tokenizer.at("post_processor").is_object() ||
        tokenizer.at("post_processor").value("type", "") != "ByteLevel")
        throw std::invalid_argument("Unsupported InternVL Edge raw tokenizer postprocessor");
}

/// Validate complete responses before exposing any partial output, even early EOS.
inline void validate_response(const trt_edgellm::rt::LLMGenerationResponse& response,
                              int input_limit, int capacity, std::int64_t requested_budget) {
    if (response.outputIds.size() != 1 || response.outputTexts.size() != 1 ||
        response.inputTokenCounts.size() != 1 || response.finishReasons.size() != 1 ||
        response.outputIds.front().empty() || requested_budget <= 0 ||
        response.outputIds.front().size() > static_cast<std::uint64_t>(requested_budget))
        throw std::runtime_error("InternVL Edge returned an invalid generation response");
    validate_capacity(response.inputTokenCounts.front(), input_limit, capacity, requested_budget);
    const auto reason = response.finishReasons.front();
    if (reason != trt_edgellm::rt::FinishReason::kEndId &&
        reason != trt_edgellm::rt::FinishReason::kLength)
        throw std::runtime_error("InternVL Edge generation did not complete successfully");
    if (reason == trt_edgellm::rt::FinishReason::kLength &&
        response.outputIds.front().size() != static_cast<std::uint64_t>(requested_budget))
        throw std::runtime_error("InternVL Edge clipped the original generation budget");
}

/// Preserve native raw-no-image and fixed-system image mode, independent of ignored chat flags.
inline trt_edgellm::rt::LLMGenerationRequest
make_request(const std::string& prompt, const TextGenerationConfig& config, bool has_image) {
    validate_generation(config);
    if (has_image && (prompt.find("<IMG_CONTEXT>") != std::string::npos ||
                      prompt.find("<video>") != std::string::npos))
        throw internal::ConfigError("InternVL question contains a reserved media placeholder");
    trt_edgellm::rt::LLMGenerationRequest request{};
    request.requests.resize(1);
    auto& messages = request.requests.front().messages;
    if (has_image) {
        auto& system = messages.emplace_back();
        system.role = "system";
        system.contents.push_back({"text", "You are a helpful assistant."});
    }
    auto& user = messages.emplace_back();
    user.role = "user";
    if (has_image)
        user.contents.push_back({"image", ""});
    user.contents.push_back({"text", prompt});
    request.applyChatTemplate = has_image;
    request.enableThinking = false;
    request.temperature = config.temperature;
    request.topK = config.top_k;
    request.topP = config.top_p;
    // Native accessor returns context, but explicit nonpositive request is the sentinel128.
    request.maxGenerateLength = config.max_new_tokens > 0 ? config.max_new_tokens : 128;
    return request;
}

inline trt_edgellm::rt::LLMGenerationRequest make_token_request(Span<const int32_t> ids,
                                                                const TextGenerationConfig& config,
                                                                int input_limit, int capacity,
                                                                int vocabulary) {
    auto request = make_request("", config, false);
    auto row = token_prefix(ids, input_limit, vocabulary);
    validate_capacity(static_cast<int>(row.size()), input_limit, capacity,
                      request.maxGenerateLength);
    request.preTokenizedInputIds.emplace_back(std::move(row));
    return request;
}

} // namespace trtmc::internvl::edge_llm
