/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mistral4/runtime/pipeline.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace trtmc::mistral4 {
namespace {
const std::array<internal::ConfigField, 1> fields{
    {{"max_new_tokens", internal::ConfigKind::I64, int64_t{16},
      "Greedy output limit, 1 through 16"}}};
size_t count(const Weight& weight) {
    if (weight.shape.empty())
        throw std::invalid_argument("mistral4 empty weight geometry");
    size_t result = 1;
    for (auto dim : weight.shape) {
        if (dim < 1 || static_cast<uint64_t>(dim) > std::numeric_limits<size_t>::max() / result)
            throw std::invalid_argument("mistral4 invalid weight geometry");
        result *= static_cast<size_t>(dim);
    }
    return result;
}
} // namespace
Pipeline::Pipeline(BundleReader reader, std::unique_ptr<ITrtModule> embedding,
                   std::unique_ptr<ITrtModule> layer, std::unique_ptr<ITrtModule> head,
                   std::unique_ptr<ITokenizer> tokenizer, RuntimeConfig config,
                   std::vector<float> cos, std::vector<float> sin)
    : reader_(std::move(reader)), embedding_(std::move(embedding)), layer_(std::move(layer)),
      head_(std::move(head)), tokenizer_(std::move(tokenizer)), config_(std::move(config)),
      cos_(std::move(cos)), sin_(std::move(sin)),
      special_ids_(config_.special_token_ids.begin(), config_.special_token_ids.end()) {
    if (!embedding_ || !layer_ || !head_ || !embedding_->ok() || !layer_->ok() || !head_->ok() ||
        !tokenizer_ || config_.layers != 36 || config_.hidden_size != 4096 ||
        config_.vocab_size != 131072 || config_.max_sequence_length != 64 ||
        config_.max_initial_tokens != 48 || config_.eos_token_id != 2 ||
        config_.embedding.size() != 1 || config_.head.size() != 2 || config_.layer.size() != 36 ||
        config_.prefix_ids.empty() || config_.suffix_ids.empty() ||
        config_.control_strings.empty() || cos_.size() != 64 * 64 || sin_.size() != 64 * 64)
        throw std::invalid_argument("mistral4 requires its complete published profile");
    for (const auto& weights : config_.layer)
        if (weights.size() != 15)
            throw std::invalid_argument("mistral4 incomplete layer weights");
    auto validate = [&](const std::vector<Weight>& weights) {
        for (size_t i = 0; i < weights.size(); ++i) {
            const auto& weight = weights[i];
            const auto* section = reader_.find_section(weight.section);
            const size_t elements = count(weight);
            if (weight.input != "w" + std::to_string(i) ||
                elements > std::numeric_limits<size_t>::max() / 2 || !section ||
                section->length != elements * 2)
                throw std::invalid_argument("mistral4 missing or malformed BF16 weight section");
        }
    };
    validate(config_.embedding);
    validate(config_.head);
    for (const auto& weights : config_.layer)
        validate(weights);
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IConditionalTextGeneration>(*this,
                                                                 {fields.data(), fields.size()})};
}
std::vector<float> Pipeline::forward(ITrtModule& engine, const std::vector<Weight>& weights,
                                     TensorMap inputs, const char* name, size_t elements) {
    std::vector<std::vector<float>> buffers;
    buffers.reserve(weights.size());
    for (const auto& weight : weights) {
        auto found_weight = weights_.find(weight.section);
        if (found_weight == weights_.end())
            found_weight =
                weights_.emplace(weight.section, reader_.read_section(weight.section)).first;
        const auto& raw = found_weight->second;
        buffers.emplace_back(count(weight));
        auto& buffer = buffers.back();
        uint32_t invalid = 0;
        for (size_t i = 0; i < buffer.size(); ++i) {
            uint32_t value =
                (static_cast<uint32_t>(static_cast<unsigned char>(raw[2 * i])) |
                 (static_cast<uint32_t>(static_cast<unsigned char>(raw[2 * i + 1])) << 8));
            invalid |= static_cast<uint32_t>((value & 0x7f80) == 0x7f80);
            value <<= 16;
            std::memcpy(&buffer[i], &value, sizeof(value));
        }
        if (invalid)
            throw std::runtime_error("mistral4 nonfinite weight");
        inputs.emplace(weight.input, Tensor{buffer.data(), weight.shape, DType::kFloat32});
    }
    const auto outputs = engine.forward(inputs);
    const auto found = outputs.find(name);
    if (found == outputs.end() || found->second.dtype != DType::kFloat32 || !found->second.data ||
        found->second.numel() != elements)
        throw std::runtime_error("mistral4 invalid engine output");
    const auto* data = static_cast<const float*>(found->second.data);
    std::vector<float> result(data, data + elements);
    for (float value : result)
        if (!std::isfinite(value))
            throw std::runtime_error("mistral4 nonfinite engine output");
    return result;
}
internal::TextResult Pipeline::run(const internal::ConditionalTextGenerationRequest& request,
                                   internal::ConfigView config) {
    internal::validate_config({fields.data(), fields.size()}, config);
    int64_t limit = 16;
    for (const auto& field : config)
        if (field.name == "max_new_tokens")
            limit = internal::config_value_as<int64_t>(field.value);
    if (limit < 1 || limit > 16)
        throw internal::ConfigError("mistral4 max_new_tokens must be 1 through 16");
    std::vector<int32_t> source;
    if (const auto* text = std::get_if<std::string_view>(&request.source)) {
        for (unsigned char c : *text)
            if (c > 127 || (c < 32 && c != '\n' && c != '\r' && c != '\t'))
                throw std::invalid_argument("mistral4 requires ASCII instruction text");
        for (const auto& control : config_.control_strings)
            if (!control.empty() && text->find(control) != std::string_view::npos)
                throw std::invalid_argument("mistral4 instruction contains a control token");
        source = tokenizer_->encode(std::string(*text));
    } else {
        const auto ids = std::get<Span<const int32_t>>(request.source);
        source.assign(ids.begin(), ids.end());
    }
    if (source.empty())
        throw std::invalid_argument("mistral4 requires a nonempty instruction");
    for (int32_t token : source)
        if (token < 0 || token >= config_.vocab_size || special_ids_.count(token))
            throw std::invalid_argument("mistral4 invalid instruction token");
    auto ids = config_.prefix_ids;
    ids.insert(ids.end(), source.begin(), source.end());
    ids.insert(ids.end(), config_.suffix_ids.begin(), config_.suffix_ids.end());
    if (ids.size() > 48)
        throw std::invalid_argument("mistral4 formatted instruction exceeds 48 tokens");
    internal::TextResult result;
    for (int64_t generated = 0; generated < limit; ++generated) {
        const auto length = static_cast<int64_t>(ids.size());
        auto hidden = forward(*embedding_, config_.embedding,
                              {{"input_ids", {ids.data(), {1, length}, DType::kInt32}}}, "hidden",
                              ids.size() * 4096);
        for (const auto& weights : config_.layer) {
            hidden = forward(*layer_, weights,
                             {{"hidden", {hidden.data(), {1, length, 4096}, DType::kFloat32}},
                              {"cos", {cos_.data(), {1, length, 64}, DType::kFloat32}},
                              {"sin", {sin_.data(), {1, length, 64}, DType::kFloat32}}},
                             "next_hidden", ids.size() * 4096);
        }
        const auto logits = forward(
            *head_, config_.head, {{"hidden", {hidden.data(), {1, length, 4096}, DType::kFloat32}}},
            "logits", 131072);
        const int32_t token =
            static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        result.token_ids.push_back(token);
        if (token == config_.eos_token_id)
            break;
        ids.push_back(token);
    }
    std::vector<int32_t> visible;
    for (int32_t token : result.token_ids)
        if (!special_ids_.count(token))
            visible.push_back(token);
    result.text = tokenizer_->decode(visible);
    return result;
}
} // namespace trtmc::mistral4
