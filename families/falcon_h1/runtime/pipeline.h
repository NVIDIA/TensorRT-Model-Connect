/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/falcon_h1/runtime/tokenizer.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

namespace trtmc::falcon_h1 {

struct StateSpec {
    std::string input;
    std::string output;
    std::vector<std::int64_t> shape;
};

struct Config {
    std::int32_t vocab_size{0};
    std::int32_t max_sequence_length{0};
    std::int32_t bos_token_id{1};
    std::vector<std::int32_t> eos_token_ids;
    std::vector<StateSpec> states;
};

class Pipeline final : public ITextGeneration, public ITextGenerationDefaults {
  public:
    Pipeline(std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
             Config config);
    TextResult generate(const std::string& prompt, const TextGenerationConfig& config) override;
    std::int32_t default_max_new_tokens() const override { return 16; }

  private:
    std::unique_ptr<ITrtModule> decoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    Config config_;
};

} // namespace trtmc::falcon_h1
