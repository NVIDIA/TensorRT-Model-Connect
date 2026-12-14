/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/idefics2/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <mutex>
namespace trtmc::idefics2 {
struct Config {
    int capacity{512}, latent_queries{64}, hidden_size{4096}, vocab_size{32003};
};
class Pipeline final : public IVisionLanguageGeneration,
                       public internal::IModel,
                       public internal::IImagesTextToText {
  public:
    Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> text,
             Tokenizer tokenizer, Config config, std::string primary);
    const char* task() const noexcept override { return primary_.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::ImagesTextToTextRequest&, internal::ConfigView) override;
    TextResult generate(const std::string&, const float*, std::int32_t, std::int32_t,
                        const TextGenerationConfig& = {}) override;

  private:
    std::mutex generation_mutex_;
    std::unique_ptr<ITrtModule> vision_, text_;
    Tokenizer tokenizer_;
    Config config_;
    std::string primary_;
};
} // namespace trtmc::idefics2
