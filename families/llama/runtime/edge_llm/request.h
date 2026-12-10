/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/llama/runtime/chat_templates.h"
#include "families/llama/runtime/edge_llm/contract.h"
#include "families/llama/runtime/task_config.h"

#ifdef TRTMC_LLAMA_EDGE_012
#include <tensorrt_edgellm/common/inputLimits.h>
#include <tensorrt_edgellm/runtime/llmRuntimeUtils.h>
#else
#include <edgellm/cpp/common/inputLimits.h>
#include <edgellm/cpp/runtime/llmRuntimeUtils.h>
#endif
#include <nlohmann/json.hpp>

namespace trtmc::llama::edge_llm {

/// Preserve the documented fast-tokenizer single-sequence BOS template, not a guessed default.
inline std::string raw_prompt_prefix(const nlohmann::json& config,
                                     const nlohmann::json& tokenizer) {
    const auto& root = tokenizer.at("post_processor");
    const auto processors =
        root.at("type") == "Sequence" ? root.at("processors") : nlohmann::json::array({root});
    const nlohmann::json* templ = nullptr;
    for (const auto& processor : processors) {
        if (processor.at("type") == "ByteLevel")
            continue; // Post-encoding offset trimming does not change token IDs.
        if (processor.at("type") != "TemplateProcessing" || templ != nullptr)
            throw std::invalid_argument("Unsupported Llama Edge tokenizer postprocessor");
        templ = &processor;
    }
    if (!templ)
        throw std::invalid_argument("Llama Edge requires the documented BOS tokenizer template");
    const auto& single = templ->at("single");
    const auto& bos = config.at("bos_token");
    const std::string token =
        bos.is_string() ? bos.get<std::string>() : bos.at("content").get<std::string>();
    if (token.empty() || single.size() != 2 || single.at(0).at("SpecialToken").at("id") != token ||
        single.at(1).at("Sequence").at("id") != "A")
        throw std::invalid_argument("Unsupported Llama Edge raw tokenizer template");
    return token;
}

/// Map Model Connect text arguments to the pinned Edge API; rejects unmapped controls.
inline trt_edgellm::rt::LLMGenerationRequest
make_generation_request(const internal::TextSource& source, const TextGenerationConfig& config,
                        int default_length, const std::string& raw_prefix, int input_limit,
                        int vocabulary) {
    validate_generation(config);
    trt_edgellm::rt::LLMGenerationRequest request{};
    request.requests.resize(1);
    if (const auto* text = std::get_if<std::string_view>(&source)) {
        if (!text->empty() && !text->data())
            throw std::invalid_argument("Llama Edge text storage is missing");
        auto& message = request.requests.front().messages.emplace_back();
        message.role = "user";
        message.contents.push_back({"text", config.use_chat_template
                                                ? std::string(*text)
                                                : raw_prefix + std::string(*text)});
    } else {
        const auto ids = std::get<Span<const int32_t>>(source);
        if (ids.empty())
            throw std::invalid_argument("Llama Edge requires a nonempty pretokenized prompt");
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
inline trt_edgellm::rt::LLMGenerationRequest
make_task_request(const internal::TextSource& source, const TextGenerationConfig& config,
                  int default_length, const std::string& raw_prefix, int input_limit,
                  int vocabulary, std::string_view format = {}) {
    if (const auto* text = std::get_if<std::string_view>(&source)) {
        if (!text->empty() && !text->data())
            throw std::invalid_argument("Llama Edge text storage is missing");
        const auto content = llama_user_content(*text, format, config.use_chat_template);
        const std::size_t prefix_bytes = config.use_chat_template ? 0 : raw_prefix.size();
        constexpr auto limit = trt_edgellm::limits::tokenizer::kMaxInputTextSizeBytes;
        if (prefix_bytes > limit || content.size() > limit - prefix_bytes)
            throw internal::ConfigError("Llama Edge text exceeds the SDK tokenizer limit");
        return make_generation_request(content, config, default_length, raw_prefix, input_limit,
                                       vocabulary);
    }
    return make_generation_request(source, config, default_length, raw_prefix, input_limit,
                                   vocabulary);
}
inline trt_edgellm::rt::LLMGenerationRequest make_request(const std::string& prompt,
                                                          const TextGenerationConfig& config,
                                                          int default_length,
                                                          const std::string& raw_prefix = {}) {
    return make_generation_request(std::string_view{prompt}, config, default_length, raw_prefix, 0,
                                   0);
}
} // namespace trtmc::llama::edge_llm
