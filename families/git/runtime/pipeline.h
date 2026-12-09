/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/git/runtime/image_preprocess.h"
#include "families/git/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

namespace trtmc::git {

struct Config {
    GitPreprocessConfig preprocess;
    std::int32_t hidden_size{0};
    std::int32_t num_layers{0};
    std::int32_t visual_tokens{0};
    std::int32_t max_sequence_length{0};
    std::int32_t vocab_size{0};
    std::int32_t bos_token_id{101};
    std::int32_t eos_token_id{102};
};

class Pipeline final : public internal::IModel, public internal::IImagesTextToText {
  public:
    Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> prefill,
             std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
             Config config);
    const char* task() const noexcept override { return internal::IImagesTextToText::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::ImagesTextToTextRequest&, internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> vision_, prefill_, decoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    Config config_;
};

} // namespace trtmc::git
