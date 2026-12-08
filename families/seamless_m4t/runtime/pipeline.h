/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/seamless_m4t/runtime/tokenizer.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"
namespace trtmc::seamless_m4t {
struct Config {
    std::vector<std::int32_t> source_ids, target_ids;
};
class Pipeline final : public ITextGeneration {
  public:
    Pipeline(std::unique_ptr<ITrtModule>, std::unique_ptr<ITrtModule>, Tokenizer, Config);
    std::int32_t default_max_new_tokens() const override { return 128; }
    TextResult generate(const std::string&, const TextGenerationConfig& = {}) override;

  private:
    std::unique_ptr<ITrtModule> encoder_, decoder_;
    Tokenizer tokenizer_;
    Config config_;
};
} // namespace trtmc::seamless_m4t
