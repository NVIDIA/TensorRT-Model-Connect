/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/instructblip/runtime/image_preprocess.h"
#include "families/instructblip/runtime/tokenizer.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

namespace trtmc::instructblip {

struct Config {
    InstructBlipPreprocessConfig preprocessing;
    std::int32_t source_capacity{0}, qformer_capacity{0}, decoder_capacity{0};
    std::int32_t num_queries{0}, num_layers{0}, kv_width{0}, vocab_size{0};
    std::int32_t decoder_start_token_id{0}, eos_token_id{1}, pad_token_id{0};
};

class Pipeline final : public IVisionLanguageGeneration {
  public:
    Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
             std::unique_ptr<ITokenizer> text, std::unique_ptr<ITokenizer> instruction, Config config);
    TextResult generate(const std::string& prompt, const float* image_pixels,
        std::int32_t image_height, std::int32_t image_width,
        const TextGenerationConfig& request = {}) override;

  private:
    std::unique_ptr<ITrtModule> encoder_, decoder_;
    std::unique_ptr<ITokenizer> text_, instruction_;
    Config config_;
};

} // namespace trtmc::instructblip
