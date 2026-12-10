/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/roc_bert/runtime/tokenizer.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace trtmc::roc_bert {

struct RuntimeSettings {
    std::string primary_task;
    std::string vocabulary_id;
    std::int32_t hidden_size{0};
    std::int32_t vocab_size{0};
    std::int32_t shape_vocab_size{0};
    std::int32_t pronunciation_vocab_size{0};
    std::int32_t max_sequence_length{0};
    std::int32_t pad_token_id{0};
    std::int32_t unk_token_id{0};
    std::int32_t cls_token_id{0};
    std::int32_t sep_token_id{0};
    std::int32_t mask_token_id{0};
    std::int32_t shape_unk_id{0};
    std::int32_t pronunciation_unk_id{0};
};

class RoCBertPipeline final : public internal::IModel,
                              public internal::IMaskedTextToTokenScores,
                              public internal::ITextToPooledFeatures,
                              public internal::ITextToTokenFeatures {
  public:
    RoCBertPipeline(std::unique_ptr<ITrtModule> engine,
                    std::shared_ptr<const RoCBertTokenizer> tokenizer, RuntimeSettings settings);

    const char* task() const noexcept override { return settings_.primary_task.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override;

    internal::VocabularyScoresResult run(const internal::MaskedTextToTokenScoresRequest& request,
                                         internal::ConfigView config) override;
    internal::PooledFeaturesResult run(const internal::TextToPooledFeaturesRequest& request,
                                       internal::ConfigView config) override;
    internal::TokenFeaturesResult run(const internal::TextToTokenFeaturesRequest& request,
                                      internal::ConfigView config) override;

  private:
    EncodedTriplet resolve_inputs(const internal::TextSource& source, bool& framed_from_text) const;
    TensorMap execute_locked(EncodedTriplet& triplet);
    std::vector<float> forward_masked_rows(EncodedTriplet& triplet,
                                           const std::vector<std::size_t>& selected_rows);
    std::vector<float> forward_pooled(EncodedTriplet& triplet);
    std::vector<float> forward_tokens(EncodedTriplet& triplet);

    // Destroy engine_ before retained upload buffers if sync() ever failed after an enqueue error.
    EncodedTriplet failed_triplet_;
    std::int32_t active_has_aux_{0};
    std::unique_ptr<ITrtModule> engine_;
    std::shared_ptr<const RoCBertTokenizer> tokenizer_;
    RuntimeSettings settings_;
    std::size_t hidden_{0};
    std::size_t vocab_{0};
    bool failed_{false};
    std::mutex mutex_;
};

} // namespace trtmc::roc_bert
