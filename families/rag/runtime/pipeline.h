/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "families/rag/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
namespace trtmc::rag {
struct RuntimeConfig {
    int source_length{}, hidden_size{}, vocab_size{}, decoder_start_token_id{}, eos_token_id{},
        pad_token_id{};
    int forced_bos_token_id{-1}, forced_eos_token_id{-1};
    std::string prefix, title_sep, doc_sep;
};
std::string format_context(const RuntimeConfig&, std::string_view question,
                           std::string_view context);
class Pipeline final : public internal::IModel, public internal::IContextQuestionAnswering {
  public:
    Pipeline(std::unique_ptr<ITrtModule>, std::unique_ptr<ITrtModule>, std::unique_ptr<ITokenizer>,
             RuntimeConfig);
    const char* task() const noexcept override { return "context_question_answering"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::TextResult run(const internal::ContextQuestionAnsweringRequest&,
                             internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> encoder_, decoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    RuntimeConfig config_;
};
} // namespace trtmc::rag
