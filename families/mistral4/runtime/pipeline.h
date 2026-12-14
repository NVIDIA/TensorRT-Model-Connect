/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "families/mistral4/runtime/tokenizer.h"
#include "trtmc/bundle.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/trt_module.h"

#include <unordered_map>
#include <unordered_set>

namespace trtmc::mistral4 {
struct Weight {
    std::string input, section;
    std::vector<int64_t> shape;
};
struct RuntimeConfig {
    int layers{}, hidden_size{}, vocab_size{}, max_sequence_length{}, max_initial_tokens{},
        eos_token_id{};
    std::vector<int32_t> prefix_ids, suffix_ids, special_token_ids;
    std::vector<std::string> control_strings;
    std::vector<Weight> embedding, head;
    std::vector<std::vector<Weight>> layer;
};
class Pipeline final : public internal::IModel, public internal::IConditionalTextGeneration {
  public:
    Pipeline(BundleReader, std::unique_ptr<ITrtModule>, std::unique_ptr<ITrtModule>,
             std::unique_ptr<ITrtModule>, std::unique_ptr<ITokenizer>, RuntimeConfig,
             std::vector<float>, std::vector<float>);
    const char* task() const noexcept override { return "conditional_text_generation"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::TextResult run(const internal::ConditionalTextGenerationRequest&,
                             internal::ConfigView) override;

  private:
    std::vector<float> forward(ITrtModule&, const std::vector<Weight>&, TensorMap, const char*,
                               size_t);
    BundleReader reader_;
    std::unique_ptr<ITrtModule> embedding_, layer_, head_;
    std::unique_ptr<ITokenizer> tokenizer_;
    RuntimeConfig config_;
    std::vector<float> cos_, sin_;
    std::unordered_map<std::string, std::vector<char>> weights_;
    std::unordered_set<int32_t> special_ids_;
};
} // namespace trtmc::mistral4
