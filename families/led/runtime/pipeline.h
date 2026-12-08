/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/led/runtime/tokenizer.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <memory>

namespace trtmc::led {

struct Config {
    std::int32_t hidden_size{0};
    std::int32_t vocab_size{0};
    std::int32_t decoder_layers{0};
    std::int32_t max_source_length{0};
    std::int32_t max_decode_length{0};
    std::int32_t decoder_start_token_id{0};
    std::int32_t eos_token_id{1};
    std::int32_t pad_token_id{0};
};

class Pipeline final : public ITextGeneration, public ITextGenerationDefaults {
  public:
    Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
             std::unique_ptr<ITokenizer> tokenizer, Config config);
    TextResult generate(const std::string& prompt, const TextGenerationConfig& config) override;
    std::int32_t default_max_new_tokens() const override;

  private:
    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<ITrtModule> decoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    Config config_;
};

} // namespace trtmc::led
