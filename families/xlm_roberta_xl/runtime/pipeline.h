/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/xlm_roberta_xl/runtime/tokenizer.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

namespace trtmc::xlm_roberta_xl {

struct Config {
    std::int32_t vocab_size{0};
    std::int32_t hidden_size{0};
    std::int32_t max_sequence_length{0};
    std::int32_t pad_token_id{1};
};

class Pipeline final : public IEncoding {
  public:
    Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITokenizer> tokenizer,
             Config config);
    EmbeddingResult encode(const std::string& text) override;

  private:
    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    Config config_;
};

} // namespace trtmc::xlm_roberta_xl
