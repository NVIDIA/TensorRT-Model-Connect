/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/biogpt/runtime/tokenizer.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <mutex>

namespace trtmc::biogpt {

struct Config {
    std::int32_t vocab_size{0};
    std::int32_t num_layers{0};
    std::int32_t kv_width{0};
    std::int32_t max_sequence_length{0};
    std::int32_t bos_token_id{1};
    std::int32_t eos_token_id{2};
};

class Pipeline final : public ITextGeneration {
  public:
    Pipeline(std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
             Config config);
    ~Pipeline() override;
    TextResult generate(const std::string& prompt, const TextGenerationConfig& config) override;
    std::int32_t default_max_new_tokens() const override { return 16; }

  private:
    std::mutex execution_;
    std::unique_ptr<ITrtModule> decoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    Config config_;
    void* host_io_{};
    bool stream_failed_{};
};

} // namespace trtmc::biogpt
