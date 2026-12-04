/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/deplot/runtime/image_preprocess.h"
#include "families/deplot/runtime/tokenizer.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <mutex>

namespace trtmc::deplot {

struct Config {
    PreprocessConfig preprocessing;
    std::string fixed_prompt;
    std::int32_t decoder_capacity{0}, num_layers{0}, kv_width{0}, vocab_size{0};
    std::int32_t decoder_start_token_id{0}, eos_token_id{1};
};

class Pipeline final : public IVisionLanguageGeneration, public IVisionLanguageGenerationDefaults {
  public:
    Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
             std::unique_ptr<ITokenizer> tokenizer, Config config);
    using IVisionLanguageGeneration::generate;
    TextResult generate(const std::string& prompt, const float* pixels, std::int32_t height,
                        std::int32_t width, const TextGenerationConfig& request) override;

  private:
    std::int32_t default_vision_max_new_tokens() const noexcept override;
    std::unique_ptr<ITrtModule> encoder_, decoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    Config config_;
    std::mutex mutex_;
};

} // namespace trtmc::deplot
