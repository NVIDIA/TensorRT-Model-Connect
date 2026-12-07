/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/anima/runtime/bpe.h"
#include "families/anima/runtime/t5.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"
namespace trtmc::anima {
using Modules = std::array<std::unique_ptr<ITrtModule>, 5>;
using Schedules = std::map<int, std::vector<std::array<float, 2>>>;
class Pipeline final : public IImageGeneration {
  public:
    Pipeline(Modules, BpeTokenizer, T5Tokenizer, Schedules);
    ImageResult generate_image(const std::string&, const ImageGenerationConfig& = {}) override;

  private:
    struct Tokens {
        std::vector<std::int32_t> qwen, t5;
    };
    Tokens tokenize(const std::string&) const;
    std::vector<float> condition(const Tokens&);
    Modules modules_;
    BpeTokenizer qwen_;
    T5Tokenizer t5_;
    Schedules schedules_;
};
} // namespace trtmc::anima
