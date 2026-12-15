/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/rag/runtime/pipeline.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>
namespace trtmc::rag {
namespace {
const std::array<internal::ConfigField, 1> fields{
    {{"max_new_tokens", internal::ConfigKind::I64, int64_t{16},
      "Greedy generated token limit, including special tokens; 1 through 32"}}};
std::vector<float> output(const TensorMap& values, const char* key, size_t count) {
    auto found = values.find(key);
    if (found == values.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.numel() != count)
        throw std::runtime_error("rag invalid component output");
    auto* begin = static_cast<const float*>(found->second.data);
    std::vector<float> result(begin, begin + count);
    for (float value : result)
        if (!std::isfinite(value))
            throw std::runtime_error("rag nonfinite component output");
    return result;
}
} // namespace
std::string format_context(const RuntimeConfig& config, std::string_view question,
                           std::string_view context) {
    if (question.empty() || context.empty())
        throw std::invalid_argument("rag requires a question and caller-provided context");
    std::string source = config.prefix + config.title_sep + std::string(context) + config.doc_sep +
                         std::string(question);
    for (unsigned char c : source)
        if (c > 127)
            throw std::invalid_argument("rag currently accepts ASCII questions and contexts");
    // Match str.replace("  ", " ") once, rather than collapsing arbitrary runs.
    std::string formatted;
    for (size_t i = 0; i < source.size();) {
        if (source[i] == ' ' && i + 1 < source.size() && source[i + 1] == ' ') {
            formatted += ' ';
            i += 2;
        } else
            formatted += source[i++];
    }
    return formatted;
}
Pipeline::Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
                   std::unique_ptr<ITokenizer> tokenizer, RuntimeConfig config)
    : encoder_(std::move(encoder)), decoder_(std::move(decoder)), tokenizer_(std::move(tokenizer)),
      config_(std::move(config)) {
    if (!encoder_ || !decoder_ || !encoder_->ok() || !decoder_->ok() || !tokenizer_ ||
        config_.source_length != 300 || config_.hidden_size != 1024 || config_.vocab_size != 50265)
        throw std::invalid_argument(
            "rag requires the published BART-large source and decoder components");
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {
        internal::bind<internal::IContextQuestionAnswering>(*this, {fields.data(), fields.size()})};
}
internal::TextResult Pipeline::run(const internal::ContextQuestionAnsweringRequest& request,
                                   internal::ConfigView config) {
    internal::validate_config({fields.data(), fields.size()}, config);
    int64_t limit = 16;
    for (const auto& entry : config)
        if (entry.name == "max_new_tokens")
            limit = internal::config_value_as<int64_t>(entry.value);
    if (limit < 1 || limit > 32)
        throw internal::ConfigError("rag max_new_tokens must be in [1,32]");
    auto ids = tokenizer_->encode(format_context(config_, request.question, request.context));
    if (ids.size() > 300) {
        ids.resize(300);
        ids.back() = config_.eos_token_id;
    }
    ids.resize(300, config_.pad_token_id);
    // RagSequenceForGeneration.generate explicitly supplies no attention mask
    // to its BART generator. Its encoder and cross attention therefore retain
    // all 300 padded positions. The separate reranking mask cannot change the
    // single candidate in this one-document, one-beam profile.
    std::vector<int32_t> mask(300, 1);
    const auto started = std::chrono::steady_clock::now();
    auto hidden =
        output(encoder_->forward({{"input_ids", {ids.data(), {1, 300}, DType::kInt32}},
                                  {"attention_mask", {mask.data(), {1, 300}, DType::kInt32}}}),
               "encoder_hidden", 300 * 1024);
    const auto encoded = std::chrono::steady_clock::now();
    std::vector<int32_t> decoder_ids{config_.decoder_start_token_id}, generated;
    for (int64_t step = 0; step < limit; ++step) {
        auto logits = output(
            decoder_->forward({{"decoder_ids",
                                {decoder_ids.data(),
                                 {1, static_cast<int64_t>(decoder_ids.size())},
                                 DType::kInt32}},
                               {"encoder_hidden", {hidden.data(), {1, 300, 1024}, DType::kFloat32}},
                               {"attention_mask", {mask.data(), {1, 300}, DType::kInt32}}}),
            "logits", config_.vocab_size);
        int32_t next =
            static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        if (step == 0 && config_.forced_bos_token_id >= 0)
            next = config_.forced_bos_token_id;
        if (step + 1 == limit && config_.forced_eos_token_id >= 0)
            next = config_.forced_eos_token_id;
        generated.push_back(next);
        if (next == config_.eos_token_id)
            break;
        decoder_ids.push_back(next);
    }
    const auto finished = std::chrono::steady_clock::now();
    return {tokenizer_->decode(generated), generated,
            std::chrono::duration<double, std::milli>(encoded - started).count(),
            std::chrono::duration<double, std::milli>(finished - encoded).count()};
}
} // namespace trtmc::rag
