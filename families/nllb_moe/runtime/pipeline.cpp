/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/nllb_moe/runtime/pipeline.h"

#include <limits>
#include <stdexcept>
#include <utility>

namespace trtmc::nllb_moe {
namespace {

constexpr float kMasked = std::numeric_limits<float>::lowest();

struct Sequence {
    std::vector<int32_t> ids;
    std::vector<int32_t> positions;
    std::vector<int32_t> valid;
    std::vector<float> key_mask;
};

Sequence prepare(internal::LanguageTokenSequence input, const RuntimeConfig& config) {
    if (input.token_ids.empty() || input.token_ids.data() == nullptr ||
        input.token_ids.size() > static_cast<std::size_t>(config.max_sequence_length))
        throw std::invalid_argument("NLLB-MoE token count is outside the built profile");
    if (!input.attention_mask.empty() && (input.attention_mask.data() == nullptr ||
                                          input.attention_mask.size() != input.token_ids.size()))
        throw std::invalid_argument("NLLB-MoE mask must align with its token sequence");

    Sequence output;
    output.ids.assign(input.token_ids.begin(), input.token_ids.end());
    output.positions.reserve(output.ids.size());
    output.valid.reserve(output.ids.size());
    output.key_mask.reserve(output.ids.size());
    auto position = config.pad_id;
    for (std::size_t index = 0; index < output.ids.size(); ++index) {
        const auto id = output.ids[index];
        const auto valid = input.attention_mask.empty() ? 1 : input.attention_mask[index];
        if (id < 0 || id >= config.vocab_size || valid > 1)
            throw std::invalid_argument("NLLB-MoE invalid token ID or attention mask value");
        output.positions.push_back(id == config.pad_id ? config.pad_id : ++position);
        output.valid.push_back(valid);
        output.key_mask.push_back(valid ? 0.0F : kMasked);
    }
    return output;
}

Tensor execute_stack(std::vector<Stage>& stages, Sequence& input, Tensor mask, int32_t width,
                     TensorMap extra) {
    const auto length = static_cast<int64_t>(input.ids.size());
    const std::vector<int64_t> expected{1, length, width};
    Tensor hidden;
    for (auto& stage : stages) {
        auto inputs = extra;
        inputs.emplace("attention_mask", mask);
        if (hidden.data) {
            inputs.emplace("hidden", hidden);
        } else {
            inputs.emplace("token_ids", Tensor{input.ids.data(), {1, length}, DType::kInt32});
            inputs.emplace("position_ids",
                           Tensor{input.positions.data(), {1, length}, DType::kInt32});
        }
        if (stage.needs_router_mask)
            inputs.emplace("valid", Tensor{input.valid.data(), {1, length, 1}, DType::kInt32});
        const auto outputs = stage.engine->forward(inputs);
        const auto found = outputs.find("hidden_output");
        if (found == outputs.end() || found->second.data == nullptr ||
            found->second.dtype != DType::kFloat32 || found->second.shape != expected)
            throw std::runtime_error("NLLB-MoE stage returned invalid hidden states");
        hidden = found->second;
    }
    return hidden;
}

internal::FloatMatrix copy_hidden(const Tensor& value) {
    const auto* begin = static_cast<const float*>(value.data);
    internal::FloatMatrix result;
    result.rows = static_cast<uint64_t>(value.shape[1]);
    result.columns = static_cast<uint64_t>(value.shape[2]);
    result.values.assign(begin, begin + value.numel());
    return result;
}

} // namespace

Pipeline::Pipeline(RuntimeConfig config, std::vector<Stage> encoder, std::vector<Stage> decoder)
    : config_(config), encoder_(std::move(encoder)), decoder_(std::move(decoder)) {
    if (config_.width <= 0 || config_.vocab_size <= 0 || config_.pad_id < 0 ||
        config_.pad_id >= config_.vocab_size || config_.max_sequence_length <= 0 ||
        config_.max_sequence_length > std::numeric_limits<int32_t>::max() - config_.pad_id ||
        encoder_.empty() || decoder_.empty())
        throw std::invalid_argument("NLLB-MoE invalid runtime dimensions or empty stages");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextEncoderDecoderHiddenStates>(*this)};
}

internal::EncoderDecoderStatesResult
Pipeline::run(const internal::TextEncoderDecoderHiddenStatesRequest& request,
              internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("NLLB-MoE has no runtime configuration");
    auto source = prepare(request.source, config_);
    auto decoder = prepare(request.decoder, config_);
    const auto source_length = static_cast<int64_t>(source.ids.size());
    const auto target_length = static_cast<int64_t>(decoder.ids.size());
    Tensor encoder_mask{source.key_mask.data(), {1, 1, 1, source_length}, DType::kFloat32};
    std::vector<float> causal_mask(decoder.ids.size() * decoder.ids.size(), kMasked);
    for (std::size_t i = 0; i < decoder.ids.size(); ++i) {
        for (std::size_t j = 0; j <= i; ++j)
            causal_mask[i * decoder.ids.size() + j] = decoder.key_mask[j];
    }
    Tensor decoder_mask{causal_mask.data(), {1, 1, target_length, target_length}, DType::kFloat32};

    const std::scoped_lock lock(execution_mutex_);
    auto encoder_hidden = execute_stack(encoder_, source, encoder_mask, config_.width, {});
    auto decoder_hidden =
        execute_stack(decoder_, decoder, decoder_mask, config_.width,
                      {{"encoder_hidden", encoder_hidden}, {"cross_mask", encoder_mask}});
    return {copy_hidden(encoder_hidden), copy_hidden(decoder_hidden)};
}

} // namespace trtmc::nllb_moe
