/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/exaone4/runtime/tokenizer.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

namespace trtmc::exaone4 {

struct Config {
    std::int32_t vocab_size{0}, hidden_size{0}, num_layers{0}, kv_width{0}, max_sequence_length{0};
    std::int32_t bos_token_id{1}, eos_token_id{2};
};

struct Block {
    std::int32_t first{0}, last{0};
    std::unique_ptr<ITrtModule> module;
};

class Pipeline final : public ITextGeneration, public ITextGenerationDefaults {
  public:
    Pipeline(std::unique_ptr<ITrtModule> embedding, std::vector<Block> blocks,
             std::unique_ptr<ITrtModule> head, std::unique_ptr<ITokenizer> tokenizer,
             Config config);
    TextResult generate(const std::string& prompt, const TextGenerationConfig& request) override;
    std::int32_t default_max_new_tokens() const override { return 16; }

  private:
    std::unique_ptr<ITrtModule> embedding_;
    std::vector<Block> blocks_;
    std::unique_ptr<ITrtModule> head_;
    std::unique_ptr<ITokenizer> tokenizer_;
    Config config_;
};

} // namespace trtmc::exaone4
