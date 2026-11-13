/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "families/evolla/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/trt_module.h"

#include <unordered_set>

namespace trtmc::evolla {
struct RuntimeConfig {
    int protein_tokens{}, protein_features{}, feature_width{}, vocab_size{}, max_sequence_length{},
        max_initial_tokens{}, eos_token_id{};
    std::vector<std::string> protein_vocabulary, control_strings;
    std::vector<int32_t> special_token_ids;
    std::string prompt_prefix, prompt_suffix;
};
class Pipeline final : public internal::IModel, public internal::IProteinTextToText {
  public:
    Pipeline(std::unique_ptr<ITrtModule>, std::unique_ptr<ITrtModule>, std::unique_ptr<ITokenizer>,
             RuntimeConfig);
    const char* task() const noexcept override { return "protein_text_to_text"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::TextResult run(const internal::ProteinTextToTextRequest&,
                             internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> protein_, language_;
    std::unique_ptr<ITokenizer> tokenizer_;
    RuntimeConfig config_;
    std::unordered_set<int32_t> special_ids_;
};
} // namespace trtmc::evolla
