/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/llada2_moe/runtime/bpe.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <mutex>
namespace trtmc::llada2_moe {
using Modules = std::vector<std::unique_ptr<ITrtModule>>;
class Pipeline final : public ITextGeneration,
                       public internal::IModel,
                       public internal::ITextContinuation {
  public:
    Pipeline(Modules, BpeTokenizer, std::string primary = "text_generation");
    const char* task() const noexcept override { return primary_.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::TextContinuationRequest&, internal::ConfigView) override;
    std::int32_t default_max_new_tokens() const override { return 128; }
    TextResult generate(const std::string&, const TextGenerationConfig& = {}) override;

  private:
    struct Prediction {
        std::vector<std::int32_t> tokens;
        std::vector<float> confidence;
    };
    Prediction predict(std::vector<std::int32_t>&);
    std::vector<int32_t> encode_prompt(std::string_view, const TextGenerationConfig&) const;
    TextResult continue_ids(std::vector<int32_t> ids, const TextGenerationConfig& config);
    std::mutex mutex_;
    std::string primary_;
    Modules modules_;
    BpeTokenizer tokenizer_;
};
std::string chat(const std::string&, const std::string&);
} // namespace trtmc::llada2_moe
