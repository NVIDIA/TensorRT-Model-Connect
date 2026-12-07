/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/glm4v_moe/runtime/tokenizer.h"
#include "trtmc/bundle.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/task.h"
namespace trtmc::glm4v_moe {
class Pipeline final : public IVisionLanguageGeneration {
  public:
    Pipeline(BundleReader, IBackend&, Tokenizer);
    TextResult generate(const std::string&, const float*, std::int32_t, std::int32_t,
                        const TextGenerationConfig& = {}) override;

  private:
    std::unique_ptr<ITrtModule> load(const std::string&);
    std::int32_t predict(std::vector<std::int32_t>&, std::vector<std::uint16_t>&);
    BundleReader reader_;
    IBackend& backend_;
    Tokenizer tokenizer_;
};
} // namespace trtmc::glm4v_moe
