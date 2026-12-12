/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/roberta_prelayernorm/runtime/tokenizer.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

namespace trtmc::roberta_prelayernorm {

struct RuntimeConfig {
    std::int32_t sequence_length{0};
    std::int32_t vocab_size{0};
    std::int32_t pad_token_id{1};
    std::int32_t bos_token_id{0};
    std::int32_t eos_token_id{2};
    std::int32_t mask_token_id{50264};
    std::string vocabulary_id;
};

class Pipeline final : public internal::IModel, public internal::IMaskedTextToTokenScores {
  public:
    Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITokenizer> tokenizer,
             RuntimeConfig config);
    const char* task() const noexcept override { return "masked_text_to_token_scores"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::VocabularyScoresResult run(const internal::MaskedTextToTokenScoresRequest& request,
                                         internal::ConfigView config) override;

  private:
    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    RuntimeConfig config_;
};

} // namespace trtmc::roberta_prelayernorm
