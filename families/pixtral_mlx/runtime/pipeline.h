/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "families/pixtral_mlx/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

namespace trtmc::pixtral_mlx {
struct RuntimeConfig {
    int height{}, width{}, image_tokens{}, hidden_size{}, vocab_size{}, max_sequence_length{};
    std::string prompt_prefix, prompt_suffix;
    std::vector<std::vector<float>> normalization;
    std::vector<std::string> control_strings;
};
class Pipeline final : public internal::IModel, public internal::IImagesTextToText {
  public:
    Pipeline(std::unique_ptr<ITrtModule>, std::unique_ptr<ITrtModule>, std::unique_ptr<ITokenizer>,
             RuntimeConfig);
    const char* task() const noexcept override { return "images_text_to_text"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::ImagesTextToTextRequest&, internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> vision_, language_;
    std::unique_ptr<ITokenizer> tokenizer_;
    RuntimeConfig config_;
};
} // namespace trtmc::pixtral_mlx
