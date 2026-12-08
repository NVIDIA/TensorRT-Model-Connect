/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/falcon_mamba/runtime/tokenizer.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <algorithm>
#include <mutex>

namespace trtmc::falcon_mamba {

struct Config {
    std::int32_t vocab_size{0};
    std::int32_t num_layers{0};
    std::int32_t intermediate_size{0};
    std::int32_t state_size{0};
    std::int32_t conv_kernel{0};
    std::int32_t max_sequence_length{0};
    std::int32_t bos_token_id{0};
    std::int32_t eos_token_id{-1};
};

class Pipeline final : public ITextGeneration {
  public:
    Pipeline(std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
             Config config);
    TextResult generate(const std::string& prompt, const TextGenerationConfig& config) override;
    std::int32_t default_max_new_tokens() const override {
        return std::min<std::int32_t>(16, config_.max_sequence_length - 1);
    }

  private:
    std::mutex generation_mutex_;
    std::unique_ptr<ITrtModule> decoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    Config config_;
};

} // namespace trtmc::falcon_mamba
