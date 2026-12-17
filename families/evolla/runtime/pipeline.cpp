/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/evolla/runtime/pipeline.h"

#include "families/evolla/runtime/protein_tokenizer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace trtmc::evolla {
namespace {
const std::array<internal::ConfigField, 1> fields{
    {{"max_new_tokens", internal::ConfigKind::I64, int64_t{128},
      "Greedy output limit, 1 through 128"}}};
std::vector<float> output(const TensorMap& values, const char* name, size_t count) {
    const auto found = values.find(name);
    if (found == values.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.numel() != count)
        throw std::runtime_error("evolla invalid component output");
    const auto* data = static_cast<const float*>(found->second.data);
    std::vector<float> result(data, data + count);
    for (float value : result)
        if (!std::isfinite(value))
            throw std::runtime_error("evolla nonfinite component output");
    return result;
}
} // namespace
Pipeline::Pipeline(std::unique_ptr<ITrtModule> protein, std::unique_ptr<ITrtModule> language,
                   std::unique_ptr<ITokenizer> tokenizer, RuntimeConfig config)
    : protein_(std::move(protein)), language_(std::move(language)),
      tokenizer_(std::move(tokenizer)), config_(std::move(config)),
      special_ids_(config_.special_token_ids.begin(), config_.special_token_ids.end()) {
    if (!protein_ || !language_ || !protein_->ok() || !language_->ok() || !tokenizer_ ||
        config_.protein_tokens != 256 || config_.protein_features != 64 ||
        config_.feature_width != 4096 || config_.vocab_size != 128256 ||
        config_.max_sequence_length != 512 || config_.max_initial_tokens != 384 ||
        config_.eos_token_id != 128009 || config_.protein_vocabulary.size() != 446 ||
        config_.control_strings.empty())
        throw std::invalid_argument("evolla requires its complete fixed protein-language profile");
    if (config_.protein_vocabulary[0] != "<cls>" || config_.protein_vocabulary[1] != "<pad>" ||
        config_.protein_vocabulary[2] != "<eos>" || config_.protein_vocabulary[3] != "<unk>" ||
        config_.protein_vocabulary[4] != "<mask>" ||
        std::unordered_set<std::string>(config_.protein_vocabulary.begin(),
                                        config_.protein_vocabulary.end())
                .size() != 446 ||
        special_ids_.find(config_.eos_token_id) == special_ids_.end())
        throw std::invalid_argument("evolla tokenizer metadata is inconsistent");
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IProteinTextToText>(*this, {fields.data(), fields.size()})};
}
internal::TextResult Pipeline::run(const internal::ProteinTextToTextRequest& request,
                                   internal::ConfigView config) {
    internal::validate_config({fields.data(), fields.size()}, config);
    int64_t limit = 128;
    for (const auto& item : config)
        if (item.name == "max_new_tokens")
            limit = internal::config_value_as<int64_t>(item.value);
    if (limit < 1 || limit > 128)
        throw internal::ConfigError("evolla max_new_tokens must be between 1 and 128");
    for (unsigned char c : request.prompt)
        if (c > 127)
            throw std::invalid_argument("evolla currently accepts ASCII questions");
    for (const auto& control : config_.control_strings)
        if (!control.empty() && request.prompt.find(control) != std::string_view::npos)
            throw std::invalid_argument("evolla questions cannot contain tokenizer control tokens");
    auto protein = encode_protein(request.protein, config_.protein_vocabulary);
    constexpr std::string_view whitespace = " \t\n\r\f\v";
    auto prompt = request.prompt;
    const auto first = prompt.find_first_not_of(whitespace);
    prompt = first == std::string_view::npos
                 ? std::string_view{}
                 : prompt.substr(first, prompt.find_last_not_of(whitespace) - first + 1);
    // ByteLevel symbols never represent more source bytes than their
    // serialized vocabulary length. Preserve the exact count after BPE.
    if (!prompt.empty() && (prompt.size() - 1) / tokenizer_->max_token_bytes() >=
                               static_cast<size_t>(config_.max_initial_tokens))
        throw std::invalid_argument("evolla initial question exceeds 384 tokens");
    auto ids =
        tokenizer_->encode(config_.prompt_prefix + std::string(prompt) + config_.prompt_suffix);
    if (ids.empty() || ids.size() > 384)
        throw std::invalid_argument("evolla initial question exceeds 384 tokens");
    for (auto id : ids)
        if (id < 0 || id >= config_.vocab_size)
            throw std::invalid_argument("evolla invalid input token");
    auto features =
        output(protein_->forward(
                   {{"protein_input_ids", {protein.ids.data(), {1, 256}, DType::kInt32}},
                    {"protein_attention_mask", {protein.mask.data(), {1, 256}, DType::kInt32}}}),
               "protein_features", 64 * 4096);
    internal::TextResult result;
    for (int64_t i = 0; i < limit; ++i) {
        const auto logits = output(
            language_->forward(
                {{"input_ids", {ids.data(), {1, static_cast<int64_t>(ids.size())}, DType::kInt32}},
                 {"protein_features", {features.data(), {1, 64, 4096}, DType::kFloat32}}}),
            "logits", 128256);
        const auto token =
            static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        result.token_ids.push_back(token);
        if (token == config_.eos_token_id)
            break;
        ids.push_back(token);
    }
    std::vector<int32_t> visible;
    for (auto token : result.token_ids)
        if (special_ids_.find(token) == special_ids_.end())
            visible.push_back(token);
    result.text = tokenizer_->decode(visible);
    return result;
}
} // namespace trtmc::evolla
