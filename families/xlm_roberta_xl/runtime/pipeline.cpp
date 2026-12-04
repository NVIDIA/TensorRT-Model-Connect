/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/xlm_roberta_xl/runtime/pipeline.h"

#include "trtmc/internal/config.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::xlm_roberta_xl {
namespace {
Tensor tensor(void* data, std::int32_t length, DType dtype) {
    Tensor result;
    result.data = data;
    result.shape = {length};
    result.dtype = dtype;
    return result;
}
} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITokenizer> tokenizer,
                   Config config)
    : encoder_(std::move(encoder)), tokenizer_(std::move(tokenizer)), config_(config) {
    if (!encoder_ || !encoder_->ok() || !tokenizer_ || config_.vocab_size <= 0 ||
        config_.hidden_size <= 0 || config_.max_sequence_length < 2 || config_.pad_token_id < 0 ||
        config_.pad_token_id >= config_.vocab_size)
        throw std::invalid_argument("xlm_roberta_xl invalid encoder configuration");
}

EmbeddingResult Pipeline::encode(const std::string& text) {
    constexpr std::size_t kMaximumTextBytes = 16384;
    if (text.size() > kMaximumTextBytes)
        throw internal::ConfigError("xlm_roberta_xl text exceeds the tokenizer byte budget");
    auto ids = tokenizer_->encode(text);
    const auto length = config_.max_sequence_length;
    if (ids.empty() || ids.size() > static_cast<std::size_t>(length))
        throw internal::ConfigError("xlm_roberta_xl text exceeds the bundle capacity");
    if (std::any_of(ids.begin(), ids.end(),
                    [this](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("xlm_roberta_xl tokenizer emitted invalid IDs");
    std::vector<float> mask(length, 0.0F);
    std::fill_n(mask.begin(), ids.size(), 1.0F);
    ids.resize(length, config_.pad_token_id);
    std::vector<std::int32_t> positions(length, config_.pad_token_id);
    auto current = config_.pad_token_id;
    for (std::int32_t i = 0; i < length; ++i)
        if (ids[i] != config_.pad_token_id)
            positions[i] = ++current;
    const auto outputs = encoder_->forward({
        {"input_ids", tensor(ids.data(), length, DType::kInt32)},
        {"position_ids", tensor(positions.data(), length, DType::kInt32)},
        {"attention_mask", tensor(mask.data(), length, DType::kFloat32)},
    });
    const auto found = outputs.find("hidden_states");
    if (found == outputs.end() || found->second.dtype != DType::kFloat32 || !found->second.data ||
        found->second.shape != std::vector<std::int64_t>{length, config_.hidden_size})
        throw std::runtime_error("xlm_roberta_xl invalid encoder hidden states");
    const auto* values = static_cast<const float*>(found->second.data);
    EmbeddingResult result;
    // The text-encoding contract returns the final CLS representation.
    result.dim = config_.hidden_size;
    result.data.assign(values, values + result.dim);
    if (!std::all_of(result.data.begin(), result.data.end(),
                     [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("xlm_roberta_xl nonfinite encoder result");
    return result;
}

} // namespace trtmc::xlm_roberta_xl
