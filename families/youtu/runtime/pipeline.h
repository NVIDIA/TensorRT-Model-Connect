/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/youtu/runtime/tokenizer.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <mutex>

namespace trtmc::youtu {

struct Config {
    std::int32_t vocab_size{0};
    std::int32_t num_layers{0};
    std::int32_t key_width{0};
    std::int32_t value_width{0};
    std::int32_t max_sequence_length{0};
    std::int32_t bos_token_id{1};
    std::int32_t eos_token_id{2};
    // KV-cache element type of the engine: kFloat16 (fp16 bundles) or kFloat32.
    DType cache_dtype{DType::kFloat32};
};

class Pipeline final : public ITextGeneration, public ITextGenerationDefaults {
  public:
    Pipeline(std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
             Config config);
    TextResult generate(const std::string& prompt, const TextGenerationConfig& config) override;
    std::int32_t default_max_new_tokens() const override { return 16; }

  private:
    std::mutex generation_mutex_;
    std::unique_ptr<ITrtModule> decoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    Config config_;
};

} // namespace trtmc::youtu
