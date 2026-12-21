/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/mimo_v2_flash/runtime/bpe.h"
#include "trtmc/bundle.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/task.h"
namespace trtmc::mimo_v2_flash {
class Pipeline final : public ITextGeneration, public ITextGenerationDefaults {
  public:
    Pipeline(BundleReader, IBackend&, BpeTokenizer, nlohmann::json);
    std::int32_t default_max_new_tokens() const override { return 8; }
    using ITextGeneration::generate;
    TextResult generate(const std::string&, const TextGenerationConfig&) override;

  private:
    std::int32_t predict(std::vector<std::int32_t>&);
    std::unique_ptr<ITrtModule> load(const std::string&);
    BundleReader reader_;
    IBackend& backend_;
    BpeTokenizer tokenizer_;
    nlohmann::json parameters_;
    void parameter_inputs(const std::string&, TensorMap&, std::vector<std::vector<float>>&);
};
std::string chat(const std::string&, const std::string&, bool);
} // namespace trtmc::mimo_v2_flash
