/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/hunyuan/runtime/edge_llm/contract.h"
#include "families/hunyuan/runtime/task_config.h"

#ifdef TRTMC_HUNYUAN_EDGE_012
#include <tensorrt_edgellm/runtime/llmRuntimeUtils.h>
#else
#include <edgellm/cpp/runtime/llmRuntimeUtils.h>
#endif
#include <nlohmann/json.hpp>

namespace trtmc::hunyuan::edge_llm {

/// Hunyuan fast tokenizers do not insert BOS/EOS through a postprocessor.
inline std::string raw_prompt_prefix(const nlohmann::json&, const nlohmann::json& tokenizer) {
    const auto& processor = tokenizer.at("post_processor");
    if (!processor.is_null() && processor.value("type", "") != "ByteLevel")
        throw std::invalid_argument("Unsupported Hunyuan Edge tokenizer postprocessor");
    return {};
}

inline trt_edgellm::rt::LLMGenerationRequest make_task_request(const internal::TextSource& source,
                                                               const TextGenerationConfig& config,
                                                               int default_length,
                                                               const std::string& raw_prefix,
                                                               int input_limit, int vocabulary) {
    validate_generation(config);
    trt_edgellm::rt::LLMGenerationRequest request{};
    request.requests.resize(1);
    if (const auto* text = std::get_if<std::string_view>(&source)) {
        if (text->size() > kMaxRawPrefixBytes)
            throw std::invalid_argument("Hunyuan raw prefix exceeds 256 KiB");
        if (!text->empty() && !text->data())
            throw std::invalid_argument("Hunyuan Edge text storage is missing");
        auto& message = request.requests.front().messages.emplace_back();
        message.role = "user";
        message.contents.push_back({"text", config.use_chat_template
                                                ? std::string(*text)
                                                : raw_prefix + std::string(*text)});
    } else {
        const auto ids = std::get<Span<const int32_t>>(source);
        if (ids.empty())
            throw std::invalid_argument("Hunyuan Edge requires a nonempty pretokenized prompt");
        request.preTokenizedInputIds.emplace_back(
            token_prefix(ids, input_limit, vocabulary, config.use_chat_template));
    }
    request.applyChatTemplate = config.use_chat_template;
    request.enableThinking = config.enable_thinking;
    request.temperature = config.temperature;
    request.topK = config.top_k;
    request.topP = config.top_p;
    request.maxGenerateLength = config.max_new_tokens > 0 ? config.max_new_tokens : default_length;
    return request;
}
inline trt_edgellm::rt::LLMGenerationRequest make_request(const std::string& prompt,
                                                          const TextGenerationConfig& config,
                                                          int default_length,
                                                          const std::string& raw_prefix = {}) {
    return make_task_request(std::string_view{prompt}, config, default_length, raw_prefix, 0, 0);
}
} // namespace trtmc::hunyuan::edge_llm
