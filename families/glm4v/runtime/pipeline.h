/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/glm4v/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"
namespace trtmc::glm4v {
struct Config {
    int capacity{256}, latent_queries{64}, hidden_size{4096}, vocab_size{151552};
    std::string primary_task{"images_text_to_text"};
};
class Pipeline final : public IVisionLanguageGeneration,
                       public IVisionLanguageInputShape,
                       public internal::IModel,
                       public internal::IImagesTextToText {
  public:
    Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> text,
             Tokenizer tokenizer, Config config);
    const char* task() const noexcept override { return config_.primary_task.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::ImagesTextToTextRequest&, internal::ConfigView) override;
    TextResult generate(const std::string&, const float*, std::int32_t, std::int32_t,
                        const TextGenerationConfig& = {}) override;
    std::pair<std::int32_t, std::int32_t> vision_input_shape() const noexcept override;

  private:
    std::unique_ptr<ITrtModule> vision_, text_;
    Tokenizer tokenizer_;
    Config config_;
};
} // namespace trtmc::glm4v
