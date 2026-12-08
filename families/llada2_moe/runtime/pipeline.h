/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/llada2_moe/runtime/bpe.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"
namespace trtmc::llada2_moe {
using Modules = std::vector<std::unique_ptr<ITrtModule>>;
class Pipeline final : public ITextGeneration {
  public:
    Pipeline(Modules, BpeTokenizer);
    std::int32_t default_max_new_tokens() const override { return 128; }
    TextResult generate(const std::string&, const TextGenerationConfig& = {}) override;

  private:
    struct Prediction {
        std::vector<std::int32_t> tokens;
        std::vector<float> confidence;
    };
    Prediction predict(std::vector<std::int32_t>&);
    Modules modules_;
    BpeTokenizer tokenizer_;
};
std::string chat(const std::string&, const std::string&);
} // namespace trtmc::llada2_moe
