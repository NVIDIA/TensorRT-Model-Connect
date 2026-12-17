/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/roberta_prelayernorm/runtime/pipeline.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace trtmc::roberta_prelayernorm {

Pipeline::Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITokenizer> tokenizer,
                   RuntimeConfig config)
    : encoder_(std::move(encoder)), tokenizer_(std::move(tokenizer)), config_(config) {
    if (!encoder_ || !encoder_->ok() || !tokenizer_)
        throw std::runtime_error("roberta_prelayernorm requires an engine and tokenizer");
    if (config.sequence_length < 2 || config.vocab_size <= 0 || config.vocabulary_id.empty())
        throw std::invalid_argument("invalid roberta_prelayernorm runtime geometry");
    for (const auto id :
         {config.pad_token_id, config.bos_token_id, config.eos_token_id, config.mask_token_id})
        if (id < 0 || id >= config.vocab_size)
            throw std::invalid_argument("roberta_prelayernorm special token is out of range");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IMaskedTextToTokenScores>(*this)};
}

internal::VocabularyScoresResult
Pipeline::run(const internal::MaskedTextToTokenScoresRequest& request,
              internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("roberta_prelayernorm has no runtime options");
    std::vector<std::int32_t> ids;
    if (const auto* supplied = std::get_if<Span<const std::int32_t>>(&request.text)) {
        ids.assign(supplied->begin(), supplied->end());
    } else {
        ids = tokenizer_->encode(std::string(std::get<std::string_view>(request.text)));
        ids.insert(ids.begin(), config_.bos_token_id);
        ids.push_back(config_.eos_token_id);
    }
    if (ids.empty() || ids.size() > static_cast<std::size_t>(config_.sequence_length))
        throw std::invalid_argument(
            "roberta_prelayernorm input exceeds the sequence profile or is empty");
    for (const auto id : ids)
        if (id < 0 || id >= config_.vocab_size || id == config_.pad_token_id)
            throw std::invalid_argument("roberta_prelayernorm requires valid, unpadded token IDs");
    std::vector<std::size_t> selected;
    for (std::size_t index = 0; index < ids.size(); ++index)
        if (ids[index] == config_.mask_token_id)
            selected.push_back(index);
    if (selected.empty())
        throw std::invalid_argument("roberta_prelayernorm input must contain a mask token");

    auto padded = ids;
    padded.resize(static_cast<std::size_t>(config_.sequence_length), config_.pad_token_id);
    std::vector<std::int32_t> mask(padded.size(), 0);
    std::fill_n(mask.begin(), ids.size(), 1);
    Tensor input_ids;
    input_ids.data = padded.data();
    input_ids.shape = {config_.sequence_length};
    input_ids.dtype = DType::kInt32;
    Tensor attention_mask;
    attention_mask.data = mask.data();
    attention_mask.shape = {config_.sequence_length};
    attention_mask.dtype = DType::kInt32;
    const auto outputs =
        encoder_->forward({{"input_ids", input_ids}, {"attention_mask", attention_mask}});
    const auto found = outputs.find("logits");
    const auto expected = static_cast<std::size_t>(config_.sequence_length) * config_.vocab_size;
    if (found == outputs.end() || found->second.dtype != DType::kFloat32 ||
        found->second.data == nullptr || found->second.numel() != expected)
        throw std::runtime_error("roberta_prelayernorm engine returned invalid logits");
    const auto* values = static_cast<const float*>(found->second.data);
    internal::VocabularyScoresResult result;
    result.vocabulary_id = config_.vocabulary_id;
    result.logits.rows = selected.size();
    result.logits.columns = static_cast<std::uint64_t>(config_.vocab_size);
    for (const auto index : selected) {
        const auto* row = values + index * config_.vocab_size;
        result.logits.values.insert(result.logits.values.end(), row, row + config_.vocab_size);
        internal::FeatureToken position;
        position.token_id = ids[index];
        position.token_index = index;
        // Byte ranges are not exposed by this family-owned BPE implementation.
        position.has_byte_offsets = false;
        result.positions.push_back(position);
    }
    return result;
}

} // namespace trtmc::roberta_prelayernorm
