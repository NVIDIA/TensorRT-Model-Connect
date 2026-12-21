/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/hunyuan_moe/runtime/bpe.h"
#include "trtmc/bundle.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/task.h"
namespace trtmc::hunyuan_moe {
class Pipeline final : public ITextGeneration, public ITextGenerationDefaults {
  public:
    Pipeline(BundleReader, IBackend&, BpeTokenizer);
    std::int32_t default_max_new_tokens() const override { return 8; }
    using ITextGeneration::generate;
    TextResult generate(const std::string&, const TextGenerationConfig&) override;

  private:
    std::int32_t predict(std::vector<std::int32_t>&);
    std::unique_ptr<ITrtModule> load(const std::string&);
    BundleReader reader_;
    IBackend& backend_;
    BpeTokenizer tokenizer_;
};
std::string chat(const std::string&, const std::string&);
} // namespace trtmc::hunyuan_moe
