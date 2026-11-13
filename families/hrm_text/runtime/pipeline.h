/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/hrm_text/runtime/tokenizer.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

namespace trtmc::hrm_text {

struct Config {
    std::int32_t vocab_size{0};
    std::int32_t max_sequence_length{0};
    std::int32_t pad_token_id{5};
    std::int32_t bos_token_id{6};
    std::int32_t eos_token_id{11};
};

class Pipeline final : public ITextGeneration {
  public:
    Pipeline(std::unique_ptr<ITrtModule> model, std::unique_ptr<ITokenizer> tokenizer, Config config);
    TextResult generate(const std::string& prompt, const TextGenerationConfig& config) override;
    std::int32_t default_max_new_tokens() const override { return 16; }

  private:
    std::unique_ptr<ITrtModule> model_;
    std::unique_ptr<ITokenizer> tokenizer_;
    Config config_;
};

} // namespace trtmc::hrm_text
